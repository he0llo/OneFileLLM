/* MiniMind2 Blob Web Worker
 * Runs with src/wasm_simd.js, src/tokenizer.js, src/engine.js, and src/trainer.js
 * prepended in the same Blob script.
 * Handles zero-copy WASM SIMD128 memory setup, chunked Base64/Base122 decoding,
 * optional gzip decompression/recompression, interruptible streaming inference,
 * interruptible tiered QLoRA fine-tuning, and .mm2lora / HTML weight export.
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
  var BASE122_ILLEGAL_LUT = new Int8Array(128);
  BASE122_ILLEGAL_LUT.fill(-1);
  for (var ili = 0; ili < BASE122_ILLEGAL.length; ili++) {
    BASE122_ILLEGAL_LUT[BASE122_ILLEGAL[ili]] = ili;
  }

  function encodeBase122(bytes) {
    var n = bytes.byteLength || bytes.length;
    if (n === 0) return '';
    var src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    var num7 = Math.floor((8 * n + 6) / 7);
    var flat = new Uint8Array(num7);
    var bitBuf = 0;
    var bitCount = 0;
    var fi = 0;
    for (var i = 0; i < n; i++) {
      bitBuf = (bitBuf << 8) | src[i];
      bitCount += 8;
      while (bitCount >= 7) {
        bitCount -= 7;
        flat[fi++] = (bitBuf >>> bitCount) & 0x7f;
      }
    }
    if (bitCount > 0 && fi < num7) {
      flat[fi++] = (bitBuf << (7 - bitCount)) & 0x7f;
    }

    var parts = [];
    var chunk = '';
    var k = 0;
    while (k < num7) {
      var v = flat[k];
      var escIdx = BASE122_ILLEGAL_LUT[v];
      if (escIdx < 0) {
        chunk += String.fromCharCode(v);
        k += 1;
      } else if (k + 1 < num7) {
        chunk += String.fromCharCode(((escIdx + 1) << 8) | flat[k + 1]);
        k += 2;
      } else {
        chunk += String.fromCharCode((7 << 8) | escIdx);
        k += 1;
      }
      if (chunk.length >= 16384) {
        parts.push(chunk);
        chunk = '';
      }
    }
    if (chunk.length > 0) parts.push(chunk);
    return parts.join('');
  }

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
    wasmMemory: null,
    wasmWeightOffset: 0,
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
    activeRequestId: 0,
    training: false,
    trainStopRequested: false,
    trainTimer: null,
    activeTrainer: null,
    currentLora: null,
    currentRagEntries: []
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
      if (val < 0) continue;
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

  function clearTrainTimer() {
    if (state.trainTimer !== null) {
      clearTimeout(state.trainTimer);
      state.trainTimer = null;
    }
  }

  function scheduleNext(fn) {
    state.activeTimer = setTimeout(function () {
      state.activeTimer = null;
      fn();
    }, 0);
  }

  function scheduleTrainNext(fn) {
    state.trainTimer = setTimeout(function () {
      state.trainTimer = null;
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

  function getLoraSummary(adapter) {
    if (!adapter) return null;
    return {
      modelSig: adapter.modelSig,
      mode: adapter.mode,
      startLayer: adapter.startLayer,
      rank: adapter.rank,
      alpha: adapter.alpha,
      trainFfn: adapter.trainFfn,
      trainRouter: adapter.trainRouter,
      trainHead: adapter.trainHead,
      trainFinalNorm: adapter.trainFinalNorm,
      enabled: adapter.enabled,
      scaleMultiplier: adapter.scaleMultiplier,
      paramCount: adapter.paramCount(),
      stats: adapter.stats || null
    };
  }

  function handleGenerate(msg) {
    if (!state.engine || !state.tokenizer) {
      postError('模型尚未初始化完成', msg.requestId);
      return;
    }
    if (state.training) {
      postError('当前正在微调训练中，请先等待完成或点击停止', msg.requestId);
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

  function handleTrainStart(msg) {
    if (!state.engine || !state.tokenizer || !workerScope.MiniMindTrainer) {
      workerScope.postMessage({ type: 'train_error', message: '微调引擎尚未就绪' });
      return;
    }
    if (state.generating) {
      state.stopRequested = true;
      clearActiveTimer();
      state.generating = false;
    }
    if (state.training) {
      workerScope.postMessage({ type: 'train_error', message: '已有微调任务正在运行' });
      return;
    }

    var cfg = msg.config || {};
    var samples = Array.isArray(msg.samples) ? msg.samples : [];
    var ragEntries = Array.isArray(msg.ragEntries) ? msg.ragEntries : [];
    state.currentRagEntries = ragEntries;

    var trainer;
    try {
      trainer = new workerScope.MiniMindTrainer(state.engine, state.tokenizer, samples, {
        mode: cfg.mode || 'balanced',
        rank: cfg.rank || 8,
        epochs: cfg.epochs || 15,
        lr: cfg.lr !== undefined ? Number(cfg.lr) : undefined,
        maxSeqLen: cfg.maxSeqLen || 128,
        trainFfn: cfg.trainFfn !== undefined ? !!cfg.trainFfn : undefined,
        trainRouter: cfg.trainRouter !== undefined ? !!cfg.trainRouter : undefined,
        trainHead: cfg.trainHead !== undefined ? !!cfg.trainHead : true,
        anchorReplay: cfg.anchorReplay !== undefined ? !!cfg.anchorReplay : true,
        earlyStopLoss: cfg.earlyStopLoss !== undefined ? Number(cfg.earlyStopLoss) : 0.08,
        systemPrompt: msg.systemPrompt || ''
      });
    } catch (err) {
      workerScope.postMessage({ type: 'train_error', message: err.message });
      return;
    }

    state.training = true;
    state.trainStopRequested = false;
    state.activeTrainer = trainer;
    var startTime = performance.now();

    workerScope.postMessage({
      type: 'train_phase',
      phase: 'caching',
      message: '正在缓存冻结前缀特征 (' + trainer.allSamples.length + ' 条)...',
      totalSamples: trainer.allSamples.length,
      startLayer: trainer.adapter.startLayer,
      paramCount: trainer.adapter.paramCount(),
      totalSteps: trainer.totalSteps
    });

    function finishTraining(stopped) {
      clearTrainTimer();
      state.training = false;
      var adapter = trainer.adapter;
      var elapsedMs = performance.now() - startTime;
      var finalLoss = trainer.lossHistory.length > 0
        ? trainer.lossHistory[trainer.lossHistory.length - 1].loss
        : null;
      var initLoss = trainer.lossHistory.length > 0
        ? trainer.lossHistory[0].loss
        : null;
      adapter.stats = {
        steps: trainer.stepIdx,
        totalSteps: trainer.totalSteps,
        epochs: trainer.epochIdx || (trainer.lossHistory.length > 0 ? trainer.lossHistory[trainer.lossHistory.length - 1].epoch : 0),
        initLoss: initLoss,
        finalLoss: finalLoss,
        earlyStopped: trainer.earlyStopped,
        stopped: !!stopped,
        elapsedMs: elapsedMs,
        sampleCount: trainer.userSamples.length,
        trainedAt: Date.now()
      };
      trainer.releaseCaches();
      state.activeTrainer = null;
      state.currentLora = adapter;
      state.engine.setLoRA(adapter);

      var loraBuf = null;
      try {
        loraBuf = workerScope.MiniMindLoraIO.serializeMM2Lora(adapter, state.currentRagEntries);
      } catch (_) {}

      workerScope.postMessage({
        type: 'train_done',
        stopped: !!stopped,
        earlyStopped: trainer.earlyStopped,
        elapsedMs: elapsedMs,
        summary: getLoraSummary(adapter),
        loraBytes: loraBuf,
        lossHistory: trainer.lossHistory
      }, loraBuf ? [loraBuf] : []);
    }

    function stepTrain() {
      if (!state.training) return;
      if (state.trainStopRequested) {
        finishTraining(true);
        return;
      }
      var res;
      try {
        res = trainer.trainOneStep();
      } catch (err) {
        clearTrainTimer();
        state.training = false;
        trainer.releaseCaches();
        state.activeTrainer = null;
        workerScope.postMessage({ type: 'train_error', message: '训练失败: ' + err.message });
        return;
      }
      workerScope.postMessage({
        type: 'train_step',
        step: res.step,
        totalSteps: res.totalSteps,
        epoch: res.epoch,
        totalEpochs: res.totalEpochs,
        loss: res.loss,
        userLoss: res.userLoss,
        epochAvgLoss: res.epochAvgLoss,
        gradNorm: res.gradNorm,
        lr: res.lr,
        elapsedMs: performance.now() - startTime
      });
      if (res.done) {
        finishTraining(false);
        return;
      }
      scheduleTrainNext(stepTrain);
    }

    function stepCache() {
      if (!state.training) return;
      if (state.trainStopRequested) {
        clearTrainTimer();
        state.training = false;
        trainer.releaseCaches();
        state.activeTrainer = null;
        workerScope.postMessage({ type: 'train_cancelled' });
        return;
      }
      var prog;
      try {
        prog = trainer.prepareNextSample();
      } catch (err) {
        clearTrainTimer();
        state.training = false;
        trainer.releaseCaches();
        state.activeTrainer = null;
        workerScope.postMessage({ type: 'train_error', message: '特征缓存失败: ' + err.message });
        return;
      }
      workerScope.postMessage({
        type: 'train_progress',
        phase: 'caching',
        loaded: prog.loaded,
        total: prog.total,
        percent: Math.round((prog.loaded / Math.max(1, prog.total)) * 100),
        elapsedMs: performance.now() - startTime
      });
      if (prog.done) {
        workerScope.postMessage({
          type: 'train_phase',
          phase: 'training',
          message: '特征缓存完成，开始反向微调...',
          totalSteps: trainer.totalSteps
        });
        scheduleTrainNext(stepTrain);
      } else {
        scheduleTrainNext(stepCache);
      }
    }

    stepCache();
  }

  function handleExportWeights(msg) {
    if (!state.engine || !state.engine.rawWeightBytes) {
      workerScope.postMessage({ type: 'export_error', message: '模型权重尚未加载' });
      return;
    }
    var raw = state.engine.rawWeightBytes;
    var rawBytesLen = raw.byteLength;
    var rawChunkBytes = (msg && msg.rawChunkBytes) || 1572858; // divisible by 7
    if (rawChunkBytes % 7 !== 0) rawChunkBytes = 1572858;

    function emitEncodedBytes(bytes, encodingName) {
      var total = bytes.byteLength;
      var idx = 0;
      var totalChunks = Math.ceil(total / rawChunkBytes);
      function pumpChunk() {
        var start = idx * rawChunkBytes;
        if (start >= total) {
          workerScope.postMessage({
            type: 'export_done',
            encoding: encodingName,
            rawBytes: rawBytesLen,
            compressedBytes: total,
            chunkCount: idx
          });
          return;
        }
        var end = Math.min(total, start + rawChunkBytes);
        var b122 = encodeBase122(bytes.subarray(start, end));
        idx++;
        workerScope.postMessage({
          type: 'export_chunk',
          chunk: b122,
          index: idx,
          total: totalChunks,
          percent: Math.round((idx / Math.max(1, totalChunks)) * 100)
        });
        setTimeout(pumpChunk, 0);
      }
      pumpChunk();
    }

    var shouldGzip = (msg && msg.compress !== false) && typeof CompressionStream !== 'undefined';
    if (!shouldGzip) {
      emitEncodedBytes(raw, 'base122');
      return;
    }

    workerScope.postMessage({ type: 'export_phase', message: '正在压缩模型权重 (gzip)...' });
    var cs = new CompressionStream('gzip');
    var writer = cs.writable.getWriter();
    var reader = cs.readable.getReader();
    var compressedParts = [];
    var totalComp = 0;

    var readPromise = (function pumpRead() {
      return reader.read().then(function (r) {
        if (r.done) return;
        compressedParts.push(r.value);
        totalComp += r.value.byteLength;
        return pumpRead();
      });
    })();

    var writeOffset = 0;
    var writeSliceSize = 2 * 1024 * 1024;
    (function pumpWrite() {
      if (writeOffset >= rawBytesLen) {
        return writer.close().then(function () { return readPromise; }).then(function () {
          var joined = new Uint8Array(totalComp);
          var pos = 0;
          for (var i = 0; i < compressedParts.length; i++) {
            joined.set(compressedParts[i], pos);
            pos += compressedParts[i].byteLength;
            compressedParts[i] = null;
          }
          compressedParts = null;
          emitEncodedBytes(joined, 'gzip+base122');
        });
      }
      var end = Math.min(rawBytesLen, writeOffset + writeSliceSize);
      var slice = raw.subarray(writeOffset, end);
      writeOffset = end;
      return writer.write(slice).then(pumpWrite);
    })().catch(function (err) {
      workerScope.postMessage({ type: 'export_error', message: '压缩失败: ' + err.message });
    });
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
            state.writePos = 0;
            state.encoding = msg.encoding || 'raw';
            state.tokenizerJson = msg.tokenizerJson;
            state.maxContextLen = msg.maxContextLen || 2048;

            // Prefer zero-copy WebAssembly.Memory when SIMD128 is supported
            var memInfo = null;
            if (typeof workerScope.createWasmMemory === 'function') {
              memInfo = workerScope.createWasmMemory(state.totalBytes);
            }
            if (memInfo && memInfo.memory) {
              state.wasmMemory = memInfo.memory;
              state.wasmWeightOffset = memInfo.weightBaseOffset;
              state.weightBytes = new Uint8Array(
                memInfo.memory.buffer,
                memInfo.weightBaseOffset,
                state.totalBytes
              );
            } else {
              state.wasmMemory = null;
              state.wasmWeightOffset = 0;
              state.weightBytes = new Uint8Array(state.totalBytes);
            }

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
              var kernels = null;
              if (state.wasmMemory && typeof workerScope.instantiateWasmKernels === 'function') {
                kernels = workerScope.instantiateWasmKernels(state.wasmMemory);
              }
              state.engine = new workerScope.MiniMindEngine(
                state.wasmMemory ? state.wasmMemory.buffer : state.weightBytes.buffer,
                {
                  byteOffset: state.wasmMemory ? state.wasmWeightOffset : 0,
                  byteLength: state.totalBytes,
                  wasmMemory: kernels ? state.wasmMemory : null,
                  wasmKernels: kernels,
                  maxContextLen: state.maxContextLen
                }
              );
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
          } else if (msg.type === 'train_start') {
            handleTrainStart(msg);
          } else if (msg.type === 'train_stop') {
            state.trainStopRequested = true;
          } else if (msg.type === 'lora_set_config') {
            if (state.currentLora) {
              if (msg.enabled !== undefined) state.currentLora.enabled = !!msg.enabled;
              if (msg.scaleMultiplier !== undefined) state.currentLora.scaleMultiplier = Number(msg.scaleMultiplier);
              if (state.engine) state.engine.resetCache();
            }
            workerScope.postMessage({ type: 'lora_updated', summary: getLoraSummary(state.currentLora) });
          } else if (msg.type === 'lora_load') {
            if (!state.engine || !workerScope.MiniMindLoraIO) {
              throw new Error('引擎尚未就绪');
            }
            var loaded = workerScope.MiniMindLoraIO.deserializeMM2Lora(msg.buffer, state.engine);
            state.currentLora = loaded.adapter;
            state.currentLora.enabled = msg.enabled !== false;
            if (msg.scaleMultiplier !== undefined) state.currentLora.scaleMultiplier = Number(msg.scaleMultiplier);
            state.currentRagEntries = loaded.ragEntries || [];
            state.engine.setLoRA(state.currentLora);
            workerScope.postMessage({
              type: 'lora_loaded',
              summary: getLoraSummary(state.currentLora),
              ragEntries: state.currentRagEntries,
              source: msg.source || 'manual'
            });
          } else if (msg.type === 'lora_clear') {
            state.currentLora = null;
            if (state.engine) state.engine.setLoRA(null);
            workerScope.postMessage({ type: 'lora_cleared' });
          } else if (msg.type === 'lora_export') {
            if (!state.currentLora || !workerScope.MiniMindLoraIO) {
              throw new Error('当前没有可导出的微调权重');
            }
            var ragList = Array.isArray(msg.ragEntries) ? msg.ragEntries : state.currentRagEntries;
            var outBuf = workerScope.MiniMindLoraIO.serializeMM2Lora(state.currentLora, ragList);
            workerScope.postMessage({
              type: 'lora_exported',
              buffer: outBuf,
              purpose: msg.purpose || 'download',
              summary: getLoraSummary(state.currentLora)
            }, [outBuf]);
          } else if (msg.type === 'export_weights_chunks') {
            handleExportWeights(msg);
          }
        })
        .catch(function (err) {
          if (msg.type === 'lora_load' || msg.type === 'lora_export') {
            workerScope.postMessage({ type: 'lora_error', message: err && err.message ? err.message : String(err) });
          } else {
            postError(err && err.message ? err.message : String(err), msg.requestId);
          }
        });
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      BASE122_ILLEGAL: BASE122_ILLEGAL,
      encodeBase122: encodeBase122,
      calcBase122DecodedLength: calcBase122DecodedLength,
      decodeBase122ChunkInto: decodeBase122ChunkInto,
      calcBase64DecodedLength: calcBase64DecodedLength,
      decodeBase64ChunkInto: decodeBase64ChunkInto
    };
  }
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this));
