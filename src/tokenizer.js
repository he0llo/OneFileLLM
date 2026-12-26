/* MiniMind2 Pure JS Byte-Level BPE Tokenizer + Streaming UTF-8 Decoder
 * Single source of truth for both Node.js alignment verification and browser Blob Worker.
 * No ESM import/export; UMD-style global + CommonJS export.
 */
(function (root) {
  'use strict';

  // Exact GPT-2 byte <-> printable Unicode bijection used by HF ByteLevel BPE.
  function buildByteUnicodeMaps() {
    var bs = [];
    var b;
    for (b = 33; b <= 126; b++) bs.push(b);
    for (b = 161; b <= 172; b++) bs.push(b);
    for (b = 174; b <= 255; b++) bs.push(b);
    var cs = bs.slice();
    var n = 0;
    for (b = 0; b < 256; b++) {
      if (bs.indexOf(b) === -1) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    var byteToChar = new Array(256);
    var charToByte = new Map();
    for (var i = 0; i < bs.length; i++) {
      var ch = String.fromCharCode(cs[i]);
      byteToChar[bs[i]] = ch;
      charToByte.set(ch, bs[i]);
    }
    return { byteToChar: byteToChar, charToByte: charToByte };
  }

  function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  // Matches HF ByteLevel(use_regex=true) GPT-2 pre-tokenizer regex.
  var GPT2_PRE_TOKENIZE_RE =
    /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  var BYTE_MAPS = buildByteUnicodeMaps();

  function MiniMindTokenizer(slimData) {
    if (!slimData || !Array.isArray(slimData.vocab)) {
      throw new Error('Invalid slim tokenizer data: missing vocab array');
    }

    this.idToToken = slimData.vocab;
    this.vocabSize = this.idToToken.length;
    this.tokenToId = new Map();
    for (var i = 0; i < this.idToToken.length; i++) {
      var tok = this.idToToken[i];
      if (tok !== '' && !this.tokenToId.has(tok)) {
        this.tokenToId.set(tok, i);
      }
    }

    this.mergeRanks = new Map();
    var merges = slimData.merges || [];
    for (var r = 0; r < merges.length; r++) {
      var m = merges[r];
      var key;
      if (Array.isArray(m)) {
        key = m[0] + ' ' + m[1];
      } else {
        key = String(m);
      }
      this.mergeRanks.set(key, r);
    }

    this.addedTokens = (slimData.added_tokens || []).slice().sort(function (a, b) {
      return b.content.length - a.content.length;
    });
    this.specialMap = new Map();
    this.specialIds = new Set();
    var escapedAdded = [];
    for (var j = 0; j < this.addedTokens.length; j++) {
      var at = this.addedTokens[j];
      this.specialMap.set(at.content, at.id);
      if (at.special) {
        this.specialIds.add(at.id);
      }
      if (at.content.length > 0) {
        escapedAdded.push(escapeRegExp(at.content));
      }
    }
    this.addedSplitRe = escapedAdded.length > 0
      ? new RegExp('(' + escapedAdded.join('|') + ')', 'g')
      : null;

    var st = slimData.special_tokens || {};
    this.bosId = st.bos_id != null ? st.bos_id : 1;
    this.eosId = st.eos_id != null ? st.eos_id : 2;
    this.padId = st.pad_id != null ? st.pad_id : 0;
    this.unkId = st.unk_id != null ? st.unk_id : 0;
    this.bosToken = st.bos_token || '<|im_start|>';
    this.eosToken = st.eos_token || '<|im_end|>';

    var pt = slimData.pre_tokenizer || {};
    this.addPrefixSpace = !!pt.add_prefix_space;
    this.useRegex = pt.use_regex !== false;

    this.textEncoder = new TextEncoder();
    this.bpeCache = new Map();
    this._bpeCacheMax = 4096;
  }

  MiniMindTokenizer.prototype._bpe = function (tokenStr) {
    var cached = this.bpeCache.get(tokenStr);
    if (cached !== undefined) return cached;

    var word = [];
    for (var i = 0; i < tokenStr.length; i++) {
      word.push(tokenStr.charAt(i));
    }
    if (word.length <= 1) {
      return word;
    }

    while (word.length > 1) {
      var bestRank = Infinity;
      var bestA = null;
      var bestB = null;
      for (var j = 0; j < word.length - 1; j++) {
        var pairKey = word[j] + ' ' + word[j + 1];
        var rank = this.mergeRanks.get(pairKey);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestA = word[j];
          bestB = word[j + 1];
        }
      }
      if (bestRank === Infinity) break;

      var nextWord = [];
      var k = 0;
      while (k < word.length) {
        if (k < word.length - 1 && word[k] === bestA && word[k + 1] === bestB) {
          nextWord.push(bestA + bestB);
          k += 2;
        } else {
          nextWord.push(word[k]);
          k += 1;
        }
      }
      word = nextWord;
    }

    if (this.bpeCache.size >= this._bpeCacheMax) {
      this.bpeCache.clear();
    }
    this.bpeCache.set(tokenStr, word);
    return word;
  };

  MiniMindTokenizer.prototype._encodePlainSegment = function (segment, outIds) {
    if (!segment) return;
    var text = segment;
    if (this.addPrefixSpace && text.charCodeAt(0) !== 32) {
      text = ' ' + text;
    }

    var chunks;
    if (this.useRegex) {
      chunks = text.match(GPT2_PRE_TOKENIZE_RE);
      if (!chunks) return;
    } else {
      chunks = [text];
    }

    var byteToChar = BYTE_MAPS.byteToChar;
    for (var i = 0; i < chunks.length; i++) {
      var bytes = this.textEncoder.encode(chunks[i]);
      var mapped = '';
      for (var b = 0; b < bytes.length; b++) {
        mapped += byteToChar[bytes[b]];
      }
      var pieces = this._bpe(mapped);
      for (var p = 0; p < pieces.length; p++) {
        var id = this.tokenToId.get(pieces[p]);
        outIds.push(id !== undefined ? id : this.unkId);
      }
    }
  };

  MiniMindTokenizer.prototype.encode = function (text, options) {
    var allowSpecial = !options || options.allowSpecial !== false;
    var out = [];
    if (!text) return out;

    if (allowSpecial && this.addedSplitRe) {
      var parts = text.split(this.addedSplitRe);
      for (var i = 0; i < parts.length; i++) {
        var part = parts[i];
        if (!part) continue;
        var specialId = this.specialMap.get(part);
        if (specialId !== undefined) {
          out.push(specialId);
        } else {
          this._encodePlainSegment(part, out);
        }
      }
    } else {
      this._encodePlainSegment(text, out);
    }
    return out;
  };

  MiniMindTokenizer.prototype.applyChatTemplate = function (messages, options) {
    var opts = options || {};
    var addGenerationPrompt = opts.addGenerationPrompt !== false;
    var defaultSystem =
      opts.defaultSystem !== undefined ? opts.defaultSystem : 'You are a helpful assistant';

    var s = '';
    var hasLeadingSystem =
      messages.length > 0 && messages[0].role === 'system';

    if (hasLeadingSystem) {
      s += '<|im_start|>system\n' + (messages[0].content || '') + '<|im_end|>\n';
    } else {
      s += '<|im_start|>system\n' + defaultSystem + '<|im_end|>\n';
    }

    for (var i = 0; i < messages.length; i++) {
      var msg = messages[i];
      var content = typeof msg.content === 'string' ? msg.content : '';
      if (msg.role === 'user' || (msg.role === 'system' && i > 0)) {
        s += '<|im_start|>' + msg.role + '\n' + content + '<|im_end|>\n';
      } else if (msg.role === 'assistant') {
        s += '<|im_start|>assistant\n' + content + '<|im_end|>\n';
      }
    }

    if (addGenerationPrompt) {
      s += '<|im_start|>assistant\n';
    }
    return s;
  };

  // Returns the safe prefix byte count ending on a complete UTF-8 character boundary.
  function utf8CompletePrefixLength(bytes) {
    var n = bytes.length;
    if (n === 0) return 0;

    // Walk backward across at most 3 trailing continuation bytes (10xxxxxx).
    var i = n - 1;
    var contCount = 0;
    while (i >= 0 && (bytes[i] & 0xc0) === 0x80 && contCount < 3) {
      i--;
      contCount++;
    }
    if (i < 0) {
      // Only continuation bytes; nothing valid to hold back safely beyond 3 bytes.
      return n;
    }

    var lead = bytes[i];
    var avail = n - i;
    if ((lead & 0x80) === 0) {
      return n; // ASCII
    }
    if ((lead & 0xe0) === 0xc0) {
      return avail < 2 ? i : n; // 2-byte UTF-8
    }
    if ((lead & 0xf0) === 0xe0) {
      return avail < 3 ? i : n; // 3-byte UTF-8 (CJK chars)
    }
    if ((lead & 0xf8) === 0xf0) {
      return avail < 4 ? i : n; // 4-byte UTF-8 (emoji)
    }
    return n; // Invalid lead byte; let TextDecoder handle it.
  }

  MiniMindTokenizer.prototype.createStreamDecoder = function (options) {
    var selfTok = this;
    var skipSpecial = !options || options.skipSpecialTokens !== false;
    var decoder = new TextDecoder('utf-8', { fatal: false });
    var charToByte = BYTE_MAPS.charToByte;
    var pending = [];

    return {
      push: function (tokenId) {
        if (tokenId < 0 || tokenId >= selfTok.vocabSize) return '';
        if (skipSpecial && selfTok.specialIds.has(tokenId)) {
          return '';
        }
        var tokStr = selfTok.idToToken[tokenId];
        if (!tokStr) return '';

        // Added/special tokens may contain raw literal characters outside byte-level map.
        if (!skipSpecial && selfTok.specialIds.has(tokenId)) {
          var prefix = '';
          if (pending.length > 0) {
            prefix = decoder.decode(Uint8Array.from(pending), { stream: false });
            pending = [];
          }
          return prefix + tokStr;
        }

        for (var i = 0; i < tokStr.length; i++) {
          var ch = tokStr.charAt(i);
          var bv = charToByte.get(ch);
          if (bv !== undefined) {
            pending.push(bv);
          } else {
            // Non-byte-level fallback: encode raw UTF-8 bytes
            var raw = selfTok.textEncoder.encode(ch);
            for (var r = 0; r < raw.length; r++) pending.push(raw[r]);
          }
        }

        var safeLen = utf8CompletePrefixLength(pending);
        if (safeLen === 0) return '';

        var slice = Uint8Array.from(pending.slice(0, safeLen));
        pending = pending.slice(safeLen);
        return decoder.decode(slice, { stream: true });
      },
      flush: function () {
        if (pending.length === 0) {
          return decoder.decode(new Uint8Array(0), { stream: false });
        }
        var tail = Uint8Array.from(pending);
        pending = [];
        return decoder.decode(tail, { stream: false });
      },
      reset: function () {
        pending = [];
        decoder = new TextDecoder('utf-8', { fatal: false });
      }
    };
  };

  MiniMindTokenizer.prototype.decode = function (ids, options) {
    var skipSpecial = !!(options && options.skipSpecialTokens);
    var dec = this.createStreamDecoder({ skipSpecialTokens: skipSpecial });
    var out = '';
    for (var i = 0; i < ids.length; i++) {
      out += dec.push(ids[i]);
    }
    out += dec.flush();
    return out;
  };

  if (root) {
    root.MiniMindTokenizer = MiniMindTokenizer;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { MiniMindTokenizer: MiniMindTokenizer };
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this));
