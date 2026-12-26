/* MiniMind2 Blob Web Worker
 * Runs with src/tokenizer.js and src/engine.js prepended in the same Blob script.
 * Handles chunked Base64 decoding directly into a pre-allocated ArrayBuffer,
 * progress reporting, KV-cache prefill, and interruptible streaming generation.
 */
(function (workerScope) {
  'use strict';

  // Build ASCII Base64 lookup table once (no atob() intermediate strings).
  var B64_LUT = new Int8Array(128);
  B64_LUT.fill(-1);
  var B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (var bi = 0; bi < B64_CHARS.length; bi++) {
    B64_LUT[B64_CHARS.charCodeAt(bi)] = bi;
  }

  // HTML-safe Base122 illegal 7-bit bytes (must match scripts/build_html.py).
  var BASE122_ILLEGAL = [0x00, 0x0a, 0x0d, 0x26, 0x3c, 0x5c];

  function calcBase122DecodedLength(str) {
    var len = str.length;
    var count7 = 0;
    for (var i = 0; i < len; i++) {
      var cp = str.charCodeAt(i);
      if (cp < 0x80 || (cp >>> 8) === 7) {
        count7 += 1;
      } else {
        count7 += 2;
      }
    }
    return Math.floor((count7 * 7) / 8);
  }

  function decodeBase122ChunkInto(str, dst, offset) {
    var len = str.length;
    var out = offset;
    var buf = 0;
    var bits = 0;
    for (var i = 0; i < len; i++) {
      var cp = str.charCodeAt(i);
      if (cp < 0x80) {
        buf = (buf << 7) | cp;
        bits += 7;
        if (bits >= 8) {
          bits -= 8;
          if (out < dst.length) dst[out++] = (buf >>> bits) & 0xff;
        }
      } else {
        var tag = cp >>> 8;
        var val = cp & 0x7f;
        if (tag === 7) {
          if (val >= BASE122_ILLEGAL.length) {
            throw new Error('Invalid Base122 tail escape index: ' + val);
          }
          buf = (buf << 7) | BASE122_ILLEGAL[val];
          bits += 7;
          if (bits >= 8) {
            bits -= 8;
            if (out < dst.length) dst[out++] = (buf >>> bits) & 0xff;
          }
        } else {
          var idx = tag - 1;
          if (idx < 0 || idx >= BASE122_ILLEGAL.length) {
            throw new Error('Invalid Base122 escape tag: ' + tag);
          }
          buf = (buf << 7) | BASE122_ILLEGAL[idx];
          bits += 7;
          if (bits >= 8) {
            bits -= 8;
            if (out < dst.length) dst[out++] = (buf >>> bits) & 0xff;
          }
          buf = (buf << 7) | val;
          bits += 7;
          if (bits >= 8) {
            bits -= 8;
            if (out < dst.length) dst[out++] = (buf >>> bits) & 0xff;
          }
        }
      }
    }
    return out;
  }

  var state = {
    weightBytes: null,
    writePos: 0,
    totalBytes: 0,
    encoding: 'raw',
    gzipStream: null,
    gzipWriter: null,
    gzipReadDone: null,
    tokenizerJson: null,
    maxContextLen: 2048,
    tokenizer: null,
    engine: null,
    generating: false,
    stopRequested: false,
    activeTimer: null,
    activeRequestId: 0
  };

  function calcBase64DecodedLength(b64Str) {
    var len = b64Str.length;
    var valid = 0;
    var pads = 0;
    for (var i = 0; i < len; i++) {
      var code = b64Str.charCodeAt(i);
      if (code === 61) {
        pads++;
      } else if (code < 128 && B64_LUT[code] >= 0) {
        valid++;
      }
    }
    return Math.floor(((valid + pads) * 3) / 4) - pads;
  }

  function postProgress() {
    var pct = state.totalBytes > 0
      ? Math.min(100, Math.round((state.writePos / state.totalBytes) * 100))
      : 100;
    workerScope.postMessage({
      type: 'progress',
      loaded: state.writePos,
      total: state.totalBytes,
      percent: pct
    });
  }

  function decodeBase64ChunkInto(b64Str, dst, offset) {
    var len = b64Str.length;
    var out = offset;
    var buf = 0;
    var bits = 0;
    for (var i = 0; i < len; i++) {
      var code = b64Str.charCodeAt(i);
      if (code === 61) break; // '=' padding
      if (code >= 128) continue;
      var val = B64_LUT[code];
      if (val < 0) continue; // skip whitespace/newlines if any
      buf = (buf << 6) | val;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        if (out < dst.length) {
          dst[out++] = (buf >>> bits) & 0xff;
        }
      }
    }
    return out;
  }

  function clearActiveTimer() {
    if (state.activeTimer !== null) {
      clearTimeout(state.activeTimer);
      state.activeTimer = null;
    }
  }

  function scheduleNext(fn) {
    state.activeTimer = setTimeout(function () {
      state.activeTimer = null;
      fn();
    }, 0);
  }

  function postError(message, requestId) {
    workerScope.postMessage({
      type: 'error',
      requestId: requestId || 0,
      message: String(message)
    });
  }

  function handleGenerate(msg) {
    if (!state.engine || !state.tokenizer) {
      postError('模型尚未初始化完成', msg.requestId);
      return;
    }
    if (state.generating) {
      state.stopRequested = true;
      clearActiveTimer();
    }

    var reqId = msg.requestId;
    var engine = state.engine;
    var tokenizer = state.tokenizer;
    var params = msg.params || {};
    var temperature = params.temperature !== undefined ? Number(params.temperature) : 0.7;
    var topP = params.topP !== undefined ? Number(params.topP) : 0.9;
    var repetitionPenalty = params.repetitionPenalty !== undefined ? Number(params.repetitionPenalty) : 1.1;
    var maxTokens = Math.max(
      1,
      Math.min(Math.max(1, engine.maxContextLen - 16), parseInt(params.maxTokens, 10) || 256)
    );

    state.generating = true;
    state.stopRequested = false;
    state.activeRequestId = reqId;

    var promptTokens;
    try {
      promptTokens = engine.buildTruncatedPromptTokens(
        tokenizer,
        msg.systemPrompt || '',
        Array.isArray(msg.messages) ? msg.messages : [],
        maxTokens
      );
    } catch (err) {
      state.generating = false;
      postError('构造提示词失败: ' + err.message, reqId);
      return;
    }

    var prefixLen = engine.computeCommonPrefix(promptTokens);
    var executedTokens = promptTokens.slice(0, prefixLen);
    var seenTokens = promptTokens.slice();
    var streamDecoder = tokenizer.createStreamDecoder({ skipSpecialTokens: true });

    var prefillPos = prefixLen;
    var prefillTotal = promptTokens.length;
    var prefillStart = performance.now();
    var prefillMs = 0;
    var genStart = 0;
    var genCount = 0;
    var curLogits = null;

    function finish(stopped) {
      var tailText = streamDecoder.flush();
      engine.cachedTokens = executedTokens;
      state.generating = false;
      clearActiveTimer();
      var genElapsed = genStart > 0 ? Math.max(1e-3, (performance.now() - genStart) / 1000) : 0;
      var tps = genCount > 0 && genElapsed > 0 ? genCount / genElapsed : 0;
      workerScope.postMessage({
        type: 'done',
        requestId: reqId,
        text: tailText,
        stopped: !!stopped,
        stats: {
          genTokens: genCount,
          promptTokens: prefillTotal,
          reusedTokens: prefixLen,
          contextLen: executedTokens.length,
          maxContextLen: engine.maxContextLen,
          tokensPerSec: tps,
          prefillMs: prefillMs
        }
      });
    }

    function stepDecode() {
      if (state.activeRequestId !== reqId) return;
      if (state.stopRequested) {
        finish(true);
        return;
      }
      if (genCount >= maxTokens || executedTokens.length >= engine.maxContextLen) {
        finish(false);
        return;
      }

      var nextToken;
      try {
        nextToken = engine.sampleToken(curLogits, {
          temperature: temperature,
          topP: topP,
          repetitionPenalty: repetitionPenalty,
          seenTokens: seenTokens
        });
      } catch (err) {
        state.generating = false;
        postError('采样失败: ' + err.message, reqId);
        return;
      }

      if (nextToken === engine.eosTokenId || nextToken === engine.padTokenId) {
        finish(false);
        return;
      }

      genCount += 1;
      seenTokens.push(nextToken);
      var piece = streamDecoder.push(nextToken);
      var elapsed = Math.max(1e-3, (performance.now() - genStart) / 1000);
      var tps = genCount / elapsed;

      workerScope.postMessage({
        type: 'token',
        requestId: reqId,
        text: piece,
        tokenId: nextToken,
        stats: {
          genTokens: genCount,
          promptTokens: prefillTotal,
          reusedTokens: prefixLen,
          contextLen: executedTokens.length + 1,
          maxContextLen: engine.maxContextLen,
          tokensPerSec: tps,
          prefillMs: prefillMs
        }
      });

      if (genCount >= maxTokens || executedTokens.length >= engine.maxContextLen) {
        finish(false);
        return;
      }

      try {
        var pos = executedTokens.length;
        curLogits = engine.forwardToken(nextToken, pos, true);
        executedTokens.push(nextToken);
      } catch (err) {
        state.generating = false;
        postError('推理失败: ' + err.message, reqId);
        return;
      }

      // Yield to event loop after every token so stop messages interrupt immediately.
      scheduleNext(stepDecode);
    }

    function stepPrefill() {
      if (state.activeRequestId !== reqId) return;
      if (state.stopRequested) {
        finish(true);
        return;
      }

      var tickStart = performance.now();
      try {
        while (prefillPos < prefillTotal) {
          var isLast = prefillPos === prefillTotal - 1;
          curLogits = engine.forwardToken(promptTokens[prefillPos], prefillPos, isLast);
          executedTokens.push(promptTokens[prefillPos]);
          prefillPos += 1;
          if (performance.now() - tickStart >= 80) {
            break;
          }
        }
      } catch (err) {
        state.generating = false;
        postError('Prefill 失败: ' + err.message, reqId);
        return;
      }

      workerScope.postMessage({
        type: 'prefill',
        requestId: reqId,
        done: prefillPos,
        total: prefillTotal,
        reused: prefixLen,
        maxContextLen: engine.maxContextLen
      });

      if (prefillPos < prefillTotal) {
        scheduleNext(stepPrefill);
      } else {
        prefillMs = performance.now() - prefillStart;
        genStart = performance.now();
        scheduleNext(stepDecode);
      }
    }

    stepPrefill();
  }

  function isGzipEncoding(enc) {
    return enc === 'gzip' || enc === 'gzip+base122';
  }

  function isBase122Encoding(enc) {
    return enc === 'base122' || enc === 'gzip+base122';
  }

  if (workerScope && typeof workerScope.postMessage === 'function') {
  workerScope.onmessage = function (ev) {
    var msg = ev.data;
    if (!msg || !msg.type) return;

    Promise.resolve()
      .then(function () {
        if (msg.type === 'init_start') {
          state.totalBytes = msg.totalBytes | 0;
          state.weightBytes = new Uint8Array(state.totalBytes);
          state.writePos = 0;
          state.encoding = msg.encoding || 'raw';
          state.tokenizerJson = msg.tokenizerJson;
          state.maxContextLen = msg.maxContextLen || 2048;

          if (isGzipEncoding(state.encoding)) {
            if (typeof DecompressionStream === 'undefined') {
              throw new Error('当前浏览器不支持原生 DecompressionStream("gzip")');
            }
            var ds = new DecompressionStream('gzip');
            state.gzipStream = ds;
            state.gzipWriter = ds.writable.getWriter();
            var reader = ds.readable.getReader();
            state.gzipReadDone = (function pump() {
              return reader.read().then(function (res) {
                if (res.done) return;
                var val = res.value;
                if (state.writePos + val.byteLength > state.weightBytes.length) {
                  throw new Error('gzip 解压输出超过预期权重字节数');
                }
                state.weightBytes.set(val, state.writePos);
                state.writePos += val.byteLength;
                postProgress();
                return pump();
              });
            })();
          } else {
            state.gzipStream = null;
            state.gzipWriter = null;
            state.gzipReadDone = null;
          }

          workerScope.postMessage({ type: 'init_ack' });
        } else if (msg.type === 'init_chunk') {
          var chunk = msg.chunk;
          msg.chunk = null;
          var useB122 = isBase122Encoding(state.encoding);
          if (isGzipEncoding(state.encoding)) {
            var decLen = useB122 ? calcBase122DecodedLength(chunk) : calcBase64DecodedLength(chunk);
            var tmp = new Uint8Array(decLen);
            var wrote = useB122
              ? decodeBase122ChunkInto(chunk, tmp, 0)
              : decodeBase64ChunkInto(chunk, tmp, 0);
            chunk = null;
            var payload = wrote === tmp.length ? tmp : tmp.subarray(0, wrote);
            return state.gzipWriter.write(payload).then(function () {
              workerScope.postMessage({ type: 'chunk_ack' });
            });
          }
          state.writePos = useB122
            ? decodeBase122ChunkInto(chunk, state.weightBytes, state.writePos)
            : decodeBase64ChunkInto(chunk, state.weightBytes, state.writePos);
          chunk = null;
          postProgress();
          workerScope.postMessage({ type: 'chunk_ack' });
        } else if (msg.type === 'init_done') {
          var finalize = function () {
            if (state.writePos !== state.totalBytes) {
              throw new Error(
                '权重解码长度不匹配: expected ' + state.totalBytes + ', got ' + state.writePos
              );
            }
            var t0 = performance.now();
            state.tokenizer = new workerScope.MiniMindTokenizer(state.tokenizerJson);
            state.engine = new workerScope.MiniMindEngine(state.weightBytes.buffer, {
              maxContextLen: state.maxContextLen
            });
            var initMs = performance.now() - t0;
            state.tokenizerJson = null;
            state.weightBytes = null;
            var meta = state.engine.getMeta();
            meta.initMs = initMs;
            workerScope.postMessage({ type: 'ready', meta: meta });
          };

          if (isGzipEncoding(state.encoding) && state.gzipWriter) {
            return state.gzipWriter
              .close()
              .then(function () { return state.gzipReadDone; })
              .then(function () {
                state.gzipStream = null;
                state.gzipWriter = null;
                state.gzipReadDone = null;
                finalize();
              });
          }
          finalize();
        } else if (msg.type === 'generate') {
          handleGenerate(msg);
        } else if (msg.type === 'stop') {
          state.stopRequested = true;
        } else if (msg.type === 'reset') {
          state.stopRequested = true;
          clearActiveTimer();
          state.generating = false;
          if (state.engine) {
            state.engine.resetCache();
          }
          workerScope.postMessage({ type: 'reset_done' });
        }
      })
      .catch(function (err) {
        postError(err && err.message ? err.message : String(err), msg.requestId);
      });
  };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      BASE122_ILLEGAL: BASE122_ILLEGAL,
      calcBase122DecodedLength: calcBase122DecodedLength,
      decodeBase122ChunkInto: decodeBase122ChunkInto,
      calcBase64DecodedLength: calcBase64DecodedLength,
      decodeBase64ChunkInto: decodeBase64ChunkInto
    };
  }
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this));
