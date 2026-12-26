/* MiniMind2 Config-Driven Pure JS Llama Inference Engine
 * Supports both q8_0 and q4_0 SoA block quantization (default group_size=32, FP16 scales),
 * half-split RoPE (rotate_half), GQA + KV Cache prefix reuse, SwiGLU, sliding-window truncation,
 * and temperature / top_p / repetition_penalty sampling.
 * Zero hardcoded model dimensions: all geometry comes from the .mm2b header config.
 * No ESM import/export; UMD-style global + CommonJS export.
 */
(function (root) {
  'use strict';

  var FP16_TO_FP32 = null;

  function buildFp16Table() {
    if (FP16_TO_FP32) return FP16_TO_FP32;
    var table = new Float32Array(65536);
    var f32 = new Float32Array(1);
    var u32 = new Uint32Array(f32.buffer);

    for (var h = 0; h < 65536; h++) {
      var sign = (h & 0x8000) << 16;
      var exp = (h >> 10) & 0x1f;
      var frac = h & 0x03ff;

      if (exp === 0) {
        if (frac === 0) {
          u32[0] = sign;
        } else {
          // Subnormal binary16 -> normal binary32
          var e = -1;
          var m = frac;
          while ((m & 0x0400) === 0) {
            m <<= 1;
            e--;
          }
          m &= 0x03ff;
          var exp32 = (127 - 15 + 1 + e) << 23;
          u32[0] = sign | exp32 | (m << 13);
        }
      } else if (exp === 31) {
        u32[0] = sign | 0x7f800000 | (frac << 13);
      } else {
        u32[0] = sign | ((exp + 112) << 23) | (frac << 13);
      }
      table[h] = f32[0];
    }

    FP16_TO_FP32 = table;
    return table;
  }

  function parseMM2B(arrayBuffer) {
    if (!(arrayBuffer instanceof ArrayBuffer)) {
      throw new Error('parseMM2B expects an ArrayBuffer');
    }
    if (arrayBuffer.byteLength < 16) {
      throw new Error('Invalid .mm2b file: smaller than 16 bytes');
    }
    var view = new DataView(arrayBuffer);
    var magic =
      String.fromCharCode(view.getUint8(0)) +
      String.fromCharCode(view.getUint8(1)) +
      String.fromCharCode(view.getUint8(2)) +
      String.fromCharCode(view.getUint8(3));
    if (magic !== 'MM2B') {
      throw new Error('Invalid .mm2b magic: ' + magic);
    }
    var version = view.getUint32(4, true);
    if (version !== 1) {
      throw new Error('Unsupported .mm2b version: ' + version);
    }
    var headerLen = view.getUint32(8, true);
    var headerEnd = 16 + headerLen;
    if (headerEnd > arrayBuffer.byteLength) {
      throw new Error('Corrupt .mm2b header length: ' + headerLen);
    }

    var decoder = new TextDecoder('utf-8');
    var headerBytes = new Uint8Array(arrayBuffer, 16, headerLen);
    var header = JSON.parse(decoder.decode(headerBytes));
    var payloadStart = (headerEnd + 3) & ~3;

    var tensorMap = Object.create(null);
    var tensors = header.tensors || [];
    for (var i = 0; i < tensors.length; i++) {
      var t = tensors[i];
      if (t.dtype === 'f32') {
        var fRows = t.shape.length === 2 ? t.shape[0] : 1;
        var fCols = t.shape.length === 2 ? t.shape[1] : t.shape[0];
        tensorMap[t.name] = {
          name: t.name,
          dtype: 'f32',
          shape: t.shape,
          rows: fRows,
          cols: fCols,
          data: new Float32Array(arrayBuffer, payloadStart + t.offset, t.nbytes >>> 2)
        };
      } else if (t.dtype === 'f16') {
        var hRows = t.shape.length === 2 ? t.shape[0] : 1;
        var hCols = t.shape.length === 2 ? t.shape[1] : t.shape[0];
        tensorMap[t.name] = {
          name: t.name,
          dtype: 'f16',
          shape: t.shape,
          rows: hRows,
          cols: hCols,
          data: new Uint16Array(arrayBuffer, payloadStart + t.offset, t.nbytes >>> 1)
        };
      } else if (t.dtype === 'q8_0' || t.dtype === 'q4_0') {
        var rows = t.shape[0];
        var cols = t.shape[1];
        var groupSize = t.group_size || header.group_size || 32;
        var scales = new Uint16Array(arrayBuffer, payloadStart + t.scales_offset, t.scales_bytes >>> 1);
        var quants = t.dtype === 'q8_0'
          ? new Int8Array(arrayBuffer, payloadStart + t.data_offset, t.data_bytes)
          : new Uint8Array(arrayBuffer, payloadStart + t.data_offset, t.data_bytes);
        tensorMap[t.name] = {
          name: t.name,
          dtype: t.dtype,
          shape: t.shape,
          rows: rows,
          cols: cols,
          groupSize: groupSize,
          blocksPerRow: cols / groupSize,
          scales: scales,
          quants: quants
        };
      } else {
        throw new Error('Unsupported tensor dtype in .mm2b: ' + t.dtype + ' (' + t.name + ')');
      }
    }

    return {
      header: header,
      config: header.config,
      tensors: tensorMap
    };
  }

  function MiniMindEngine(arrayBuffer, options) {
    var opts = options || {};
    var parsed = parseMM2B(arrayBuffer);
    var cfg = parsed.config;
    var tensors = parsed.tensors;

    this.fp16 = buildFp16Table();
    this.header = parsed.header;
    this.modelName = parsed.header.model_name || 'MiniMind2';
    this.paramCount = parsed.header.param_count || 0;
    this.paramLabel = parsed.header.param_label || '';
    this.quantType = parsed.header.quant_type;
    this.config = cfg;

    // Fully config-driven dimensions (no hardcoded 26M constants).
    this.hiddenSize = cfg.hidden_size;
    this.numLayers = cfg.num_hidden_layers;
    this.numHeads = cfg.num_attention_heads;
    this.numKvHeads = cfg.num_key_value_heads;
    this.headDim = cfg.head_dim || (this.hiddenSize / this.numHeads);
    this.kvDim = this.numKvHeads * this.headDim;
    this.kvMul = this.numHeads / this.numKvHeads;
    this.intermediateSize = cfg.intermediate_size;
    this.vocabSize = cfg.vocab_size;
    this.rmsNormEps = cfg.rms_norm_eps;
    this.ropeTheta = cfg.rope_theta;
    this.maxPositionEmbeddings = cfg.max_position_embeddings;
    this.tieWordEmbeddings = !!cfg.tie_word_embeddings;
    this.bosTokenId = cfg.bos_token_id;
    this.eosTokenId = cfg.eos_token_id;
    this.padTokenId = cfg.pad_token_id != null ? cfg.pad_token_id : 0;

    if ((this.headDim & 1) !== 0) {
      throw new Error('head_dim must be even for RoPE, got ' + this.headDim);
    }
    if (!Number.isInteger(this.kvMul)) {
      throw new Error('num_attention_heads must be divisible by num_key_value_heads');
    }

    var requestedCtx = opts.maxContextLen || 2048;
    this.maxContextLen = Math.min(requestedCtx, this.maxPositionEmbeddings);

    // Bind tensor views.
    this.embedTokens = tensors['model.embed_tokens.weight'];
    if (!this.embedTokens) {
      throw new Error('Missing model.embed_tokens.weight');
    }
    this.finalNorm = tensors['model.norm.weight'];
    if (!this.finalNorm) {
      throw new Error('Missing model.norm.weight');
    }
    this.lmHead = tensors['lm_head.weight'] || this.embedTokens;

    // MoE configuration (zero hardcoded constants; Dense path remains untouched when false).
    this.useMoe = !!(cfg.use_moe && cfg.n_routed_experts > 0);
    this.nRoutedExperts = this.useMoe ? cfg.n_routed_experts : 0;
    this.nSharedExperts = this.useMoe ? (cfg.n_shared_experts || 0) : 0;
    this.numExpertsPerTok = this.useMoe ? (cfg.num_experts_per_tok || 1) : 0;
    this.normTopkProb = this.useMoe ? (cfg.norm_topk_prob !== false) : false;
    this.scoringFunc = this.useMoe ? (cfg.scoring_func || 'softmax') : 'softmax';
    this.moeIntermediateSize = this.useMoe ? (cfg.moe_intermediate_size || this.intermediateSize) : this.intermediateSize;
    if (this.useMoe) {
      if (this.numExpertsPerTok < 1 || this.numExpertsPerTok > this.nRoutedExperts) {
        throw new Error('Invalid num_experts_per_tok=' + this.numExpertsPerTok + ' for n_routed_experts=' + this.nRoutedExperts);
      }
      if (this.scoringFunc !== 'softmax' && this.scoringFunc !== 'sigmoid') {
        throw new Error('Unsupported MoE scoring_func: ' + this.scoringFunc);
      }
    }

    this.layers = new Array(this.numLayers);
    for (var l = 0; l < this.numLayers; l++) {
      var p = 'model.layers.' + l + '.';
      var layer = {
        inputNorm: tensors[p + 'input_layernorm.weight'],
        wq: tensors[p + 'self_attn.q_proj.weight'],
        wk: tensors[p + 'self_attn.k_proj.weight'],
        wv: tensors[p + 'self_attn.v_proj.weight'],
        wo: tensors[p + 'self_attn.o_proj.weight'],
        postNorm: tensors[p + 'post_attention_layernorm.weight']
      };
      if (!layer.inputNorm || !layer.wq || !layer.wk || !layer.wv || !layer.wo || !layer.postNorm) {
        throw new Error('Missing attention/norm tensor(s) in layer ' + l);
      }
      if (this.useMoe) {
        layer.moeGate = tensors[p + 'mlp.gate.weight'];
        if (!layer.moeGate) {
          throw new Error('Missing MoE gate tensor in layer ' + l);
        }
        layer.experts = new Array(this.nRoutedExperts);
        for (var e = 0; e < this.nRoutedExperts; e++) {
          var ep = p + 'mlp.experts.' + e + '.';
          var exp = {
            wGate: tensors[ep + 'gate_proj.weight'],
            wUp: tensors[ep + 'up_proj.weight'],
            wDown: tensors[ep + 'down_proj.weight']
          };
          if (!exp.wGate || !exp.wUp || !exp.wDown) {
            throw new Error('Missing MoE expert ' + e + ' tensor(s) in layer ' + l);
          }
          layer.experts[e] = exp;
        }
        layer.sharedExperts = new Array(this.nSharedExperts);
        for (var se = 0; se < this.nSharedExperts; se++) {
          var sp = p + 'mlp.shared_experts.' + se + '.';
          var sexp = {
            wGate: tensors[sp + 'gate_proj.weight'],
            wUp: tensors[sp + 'up_proj.weight'],
            wDown: tensors[sp + 'down_proj.weight']
          };
          if (!sexp.wGate || !sexp.wUp || !sexp.wDown) {
            throw new Error('Missing MoE shared expert ' + se + ' tensor(s) in layer ' + l);
          }
          layer.sharedExperts[se] = sexp;
        }
      } else {
        layer.wGate = tensors[p + 'mlp.gate_proj.weight'];
        layer.wUp = tensors[p + 'mlp.up_proj.weight'];
        layer.wDown = tensors[p + 'mlp.down_proj.weight'];
        if (!layer.wGate || !layer.wUp || !layer.wDown) {
          throw new Error('Missing dense MLP tensor(s) in layer ' + l);
        }
      }
      this.layers[l] = layer;
    }

    // Precompute RoPE cos/sin table for half-split (rotate_half) rotation.
    var halfDim = this.headDim >>> 1;
    this.halfDim = halfDim;
    this.ropeCos = new Float32Array(this.maxContextLen * halfDim);
    this.ropeSin = new Float32Array(this.maxContextLen * halfDim);
    var invFreq = new Float64Array(halfDim);
    for (var d = 0; d < halfDim; d++) {
      invFreq[d] = 1.0 / Math.pow(this.ropeTheta, (2 * d) / this.headDim);
    }
    for (var pos = 0; pos < this.maxContextLen; pos++) {
      var rowOff = pos * halfDim;
      for (var i = 0; i < halfDim; i++) {
        var angle = pos * invFreq[i];
        this.ropeCos[rowOff + i] = Math.cos(angle);
        this.ropeSin[rowOff + i] = Math.sin(angle);
      }
    }

    // Reusable scratchpad buffers (zero allocations during generation loop).
    var qDim = this.numHeads * this.headDim;
    this.x = new Float32Array(this.hiddenSize);
    this.xb = new Float32Array(this.hiddenSize);
    this.xb2 = new Float32Array(this.hiddenSize);
    this.q = new Float32Array(qDim);
    this.k = new Float32Array(this.kvDim);
    this.v = new Float32Array(this.kvDim);
    this.qOut = new Float32Array(qDim);
    this.att = new Float32Array(this.maxContextLen);
    var maxInter = Math.max(this.intermediateSize, this.moeIntermediateSize);
    this.hb = new Float32Array(maxInter);
    this.hb2 = new Float32Array(maxInter);
    this.logits = new Float32Array(this.vocabSize);
    this.probs = new Float32Array(this.vocabSize);
    this.candIdx = new Int32Array(this.vocabSize);
    var maxInCols = Math.max(this.hiddenSize, maxInter, qDim);
    var gsInit = parsed.header.group_size || 32;
    this.xGroupSums = new Float32Array(Math.ceil(maxInCols / gsInit));

    if (this.useMoe) {
      this.routerLogits = new Float32Array(this.nRoutedExperts);
      this.routerScores = new Float32Array(this.nRoutedExperts);
      this.routerUsed = new Uint8Array(this.nRoutedExperts);
      this.topkIdx = new Int32Array(this.numExpertsPerTok);
      this.topkWeight = new Float32Array(this.numExpertsPerTok);
      this.moeOut = new Float32Array(this.hiddenSize);
      this.lastTopkIdx = new Int32Array(this.numLayers * this.numExpertsPerTok);
      this.lastTopkWeight = new Float32Array(this.numLayers * this.numExpertsPerTok);
    }

    // Reusable KV cache: [numLayers, maxContextLen, kvDim]
    var cacheLen = this.numLayers * this.maxContextLen * this.kvDim;
    this.kCache = new Float32Array(cacheLen);
    this.vCache = new Float32Array(cacheLen);
    this.cachedTokens = [];
    this.invSqrtHeadDim = 1.0 / Math.sqrt(this.headDim);
  }

  MiniMindEngine.prototype.getMeta = function () {
    var paramLabel = this.paramLabel;
    if (!paramLabel && this.paramCount > 0) {
      paramLabel = Math.round(this.paramCount / 1000000) + 'M';
    }
    return {
      modelName: this.modelName,
      paramCount: this.paramCount,
      paramLabel: paramLabel,
      quantType: this.quantType,
      groupSize: this.header.group_size || 32,
      maxContextLen: this.maxContextLen,
      config: this.config
    };
  };

  MiniMindEngine.prototype.resetCache = function () {
    this.cachedTokens = [];
  };

  MiniMindEngine.prototype.computeCommonPrefix = function (tokens) {
    var cached = this.cachedTokens;
    var limit = Math.min(cached.length, tokens.length - 1);
    if (limit <= 0) return 0;
    var i = 0;
    while (i < limit && cached[i] === tokens[i]) {
      i++;
    }
    return i;
  };

  MiniMindEngine.prototype.embedLookup = function (tokenId, out) {
    var emb = this.embedTokens;
    var cols = emb.cols;
    var gs = emb.groupSize;
    var bpr = emb.blocksPerRow;
    var scales = emb.scales;
    var quants = emb.quants;
    var fp16 = this.fp16;
    var scaleRowOff = tokenId * bpr;

    if (emb.dtype === 'q8_0') {
      var qOff = tokenId * cols;
      for (var g = 0; g < bpr; g++) {
        var s = fp16[scales[scaleRowOff + g]];
        var base = g * gs;
        var qb = qOff + base;
        for (var j = 0; j < gs; j++) {
          out[base + j] = quants[qb + j] * s;
        }
      }
    } else {
      // q4_0: 2 weights per byte, low nibble = even index, high nibble = odd index
      var halfCols = cols >>> 1;
      var halfGs = gs >>> 1;
      var pOff = tokenId * halfCols;
      for (var g4 = 0; g4 < bpr; g4++) {
        var s4 = fp16[scales[scaleRowOff + g4]];
        var outBase = g4 * gs;
        var pb = pOff + g4 * halfGs;
        for (var k = 0; k < halfGs; k++) {
          var byte = quants[pb + k];
          var oi = outBase + (k << 1);
          out[oi] = ((byte & 0x0f) - 8) * s4;
          out[oi + 1] = ((byte >>> 4) - 8) * s4;
        }
      }
    }
  };

  MiniMindEngine.prototype.rmsNorm = function (out, x, normTensor) {
    var w = normTensor.data;
    var n = x.length;
    var ss = 0.0;
    for (var i = 0; i < n; i++) {
      var xi = x[i];
      ss += xi * xi;
    }
    var invRms = 1.0 / Math.sqrt(ss / n + this.rmsNormEps);
    for (var j = 0; j < n; j++) {
      out[j] = x[j] * invRms * w[j];
    }
  };

  // HF LlamaForCausalLM half-split (rotate_half) RoPE: pairs i with i + headDim / 2.
  MiniMindEngine.prototype.applyRope = function (vec, nHeads, pos) {
    var headDim = this.headDim;
    var half = this.halfDim;
    var cosArr = this.ropeCos;
    var sinArr = this.ropeSin;
    var tableOff = pos * half;

    for (var h = 0; h < nHeads; h++) {
      var headOff = h * headDim;
      for (var i = 0; i < half; i++) {
        var c = cosArr[tableOff + i];
        var s = sinArr[tableOff + i];
        var x0 = vec[headOff + i];
        var x1 = vec[headOff + i + half];
        vec[headOff + i] = x0 * c - x1 * s;
        vec[headOff + i + half] = x1 * c + x0 * s;
      }
    }
  };

  MiniMindEngine.prototype.matvecQ8 = function (out, x, tensor) {
    var rows = tensor.rows;
    var cols = tensor.cols;
    var gs = tensor.groupSize;
    var bpr = tensor.blocksPerRow;
    var scales = tensor.scales;
    var quants = tensor.quants;
    var fp16 = this.fp16;

    if (gs === 32) {
      for (var r = 0; r < rows; r++) {
        var sum = 0.0;
        var sRow = r * bpr;
        var qBase = r * cols;
        var xBase = 0;
        for (var g = 0; g < bpr; g++) {
          var scale = fp16[scales[sRow + g]];
          var acc =
            quants[qBase] * x[xBase] +
            quants[qBase + 1] * x[xBase + 1] +
            quants[qBase + 2] * x[xBase + 2] +
            quants[qBase + 3] * x[xBase + 3] +
            quants[qBase + 4] * x[xBase + 4] +
            quants[qBase + 5] * x[xBase + 5] +
            quants[qBase + 6] * x[xBase + 6] +
            quants[qBase + 7] * x[xBase + 7] +
            quants[qBase + 8] * x[xBase + 8] +
            quants[qBase + 9] * x[xBase + 9] +
            quants[qBase + 10] * x[xBase + 10] +
            quants[qBase + 11] * x[xBase + 11] +
            quants[qBase + 12] * x[xBase + 12] +
            quants[qBase + 13] * x[xBase + 13] +
            quants[qBase + 14] * x[xBase + 14] +
            quants[qBase + 15] * x[xBase + 15] +
            quants[qBase + 16] * x[xBase + 16] +
            quants[qBase + 17] * x[xBase + 17] +
            quants[qBase + 18] * x[xBase + 18] +
            quants[qBase + 19] * x[xBase + 19] +
            quants[qBase + 20] * x[xBase + 20] +
            quants[qBase + 21] * x[xBase + 21] +
            quants[qBase + 22] * x[xBase + 22] +
            quants[qBase + 23] * x[xBase + 23] +
            quants[qBase + 24] * x[xBase + 24] +
            quants[qBase + 25] * x[xBase + 25] +
            quants[qBase + 26] * x[xBase + 26] +
            quants[qBase + 27] * x[xBase + 27] +
            quants[qBase + 28] * x[xBase + 28] +
            quants[qBase + 29] * x[xBase + 29] +
            quants[qBase + 30] * x[xBase + 30] +
            quants[qBase + 31] * x[xBase + 31];
          sum += acc * scale;
          qBase += 32;
          xBase += 32;
        }
        out[r] = sum;
      }
      return;
    }

    // Generic fallback for non-32 group sizes.
    for (var rg = 0; rg < rows; rg++) {
      var sumG = 0.0;
      var sr = rg * bpr;
      var qb = rg * cols;
      var xb = 0;
      for (var gg = 0; gg < bpr; gg++) {
        var sg = fp16[scales[sr + gg]];
        var accG = 0.0;
        for (var k = 0; k < gs; k++) {
          accG += quants[qb + k] * x[xb + k];
        }
        sumG += accG * sg;
        qb += gs;
        xb += gs;
      }
      out[rg] = sumG;
    }
  };

  MiniMindEngine.prototype.matvecQ4 = function (out, x, tensor) {
    var rows = tensor.rows;
    var cols = tensor.cols;
    var gs = tensor.groupSize;
    var bpr = tensor.blocksPerRow;
    var scales = tensor.scales;
    var quants = tensor.quants;
    var fp16 = this.fp16;
    var halfCols = cols >>> 1;
    var halfGs = gs >>> 1;

    if (gs === 32) {
      // Precompute group sums of x once per matvec (eliminates redundant inner sums across rows).
      var xSums = this.xGroupSums;
      var blocksPerRow = bpr;
      for (var xg = 0; xg < blocksPerRow; xg++) {
        var xi0 = xg * 32;
        xSums[xg] =
          x[xi0] + x[xi0 + 1] + x[xi0 + 2] + x[xi0 + 3] +
          x[xi0 + 4] + x[xi0 + 5] + x[xi0 + 6] + x[xi0 + 7] +
          x[xi0 + 8] + x[xi0 + 9] + x[xi0 + 10] + x[xi0 + 11] +
          x[xi0 + 12] + x[xi0 + 13] + x[xi0 + 14] + x[xi0 + 15] +
          x[xi0 + 16] + x[xi0 + 17] + x[xi0 + 18] + x[xi0 + 19] +
          x[xi0 + 20] + x[xi0 + 21] + x[xi0 + 22] + x[xi0 + 23] +
          x[xi0 + 24] + x[xi0 + 25] + x[xi0 + 26] + x[xi0 + 27] +
          x[xi0 + 28] + x[xi0 + 29] + x[xi0 + 30] + x[xi0 + 31];
      }

      for (var r = 0; r < rows; r++) {
        var sum = 0.0;
        var sRow = r * blocksPerRow;
        var pBase = r * halfCols;
        var xBase = 0;
        for (var g = 0; g < blocksPerRow; g++) {
          var scale = fp16[scales[sRow + g]];
          var b0 = quants[pBase];
          var b1 = quants[pBase + 1];
          var b2 = quants[pBase + 2];
          var b3 = quants[pBase + 3];
          var b4 = quants[pBase + 4];
          var b5 = quants[pBase + 5];
          var b6 = quants[pBase + 6];
          var b7 = quants[pBase + 7];
          var b8 = quants[pBase + 8];
          var b9 = quants[pBase + 9];
          var b10 = quants[pBase + 10];
          var b11 = quants[pBase + 11];
          var b12 = quants[pBase + 12];
          var b13 = quants[pBase + 13];
          var b14 = quants[pBase + 14];
          var b15 = quants[pBase + 15];
          // Fused dequant dot product: sum(((nibble) - 8) * scale * x) = (sum(nibble * x) - 8 * xSums[g]) * scale
          var acc =
            (b0 & 0x0f) * x[xBase] + (b0 >>> 4) * x[xBase + 1] +
            (b1 & 0x0f) * x[xBase + 2] + (b1 >>> 4) * x[xBase + 3] +
            (b2 & 0x0f) * x[xBase + 4] + (b2 >>> 4) * x[xBase + 5] +
            (b3 & 0x0f) * x[xBase + 6] + (b3 >>> 4) * x[xBase + 7] +
            (b4 & 0x0f) * x[xBase + 8] + (b4 >>> 4) * x[xBase + 9] +
            (b5 & 0x0f) * x[xBase + 10] + (b5 >>> 4) * x[xBase + 11] +
            (b6 & 0x0f) * x[xBase + 12] + (b6 >>> 4) * x[xBase + 13] +
            (b7 & 0x0f) * x[xBase + 14] + (b7 >>> 4) * x[xBase + 15] +
            (b8 & 0x0f) * x[xBase + 16] + (b8 >>> 4) * x[xBase + 17] +
            (b9 & 0x0f) * x[xBase + 18] + (b9 >>> 4) * x[xBase + 19] +
            (b10 & 0x0f) * x[xBase + 20] + (b10 >>> 4) * x[xBase + 21] +
            (b11 & 0x0f) * x[xBase + 22] + (b11 >>> 4) * x[xBase + 23] +
            (b12 & 0x0f) * x[xBase + 24] + (b12 >>> 4) * x[xBase + 25] +
            (b13 & 0x0f) * x[xBase + 26] + (b13 >>> 4) * x[xBase + 27] +
            (b14 & 0x0f) * x[xBase + 28] + (b14 >>> 4) * x[xBase + 29] +
            (b15 & 0x0f) * x[xBase + 30] + (b15 >>> 4) * x[xBase + 31];
          sum += (acc - 8.0 * xSums[g]) * scale;
          pBase += 16;
          xBase += 32;
        }
        out[r] = sum;
      }
      return;
    }

    for (var rg = 0; rg < rows; rg++) {
      var sumG = 0.0;
      var sr = rg * bpr;
      var pb = rg * halfCols;
      var xb = 0;
      for (var gg = 0; gg < bpr; gg++) {
        var sg = fp16[scales[sr + gg]];
        var accG = 0.0;
        var xsG = 0.0;
        for (var kg = 0; kg < halfGs; kg++) {
          var bt = quants[pb + kg];
          var xe = x[xb + (kg << 1)];
          var xo = x[xb + (kg << 1) + 1];
          accG += (bt & 0x0f) * xe + (bt >>> 4) * xo;
          xsG += xe + xo;
        }
        sumG += (accG - 8.0 * xsG) * sg;
        pb += halfGs;
        xb += gs;
      }
      out[rg] = sumG;
    }
  };

  MiniMindEngine.prototype.matvecF32 = function (out, x, tensor) {
    var rows = tensor.rows;
    var cols = tensor.cols;
    var data = tensor.data;
    for (var r = 0; r < rows; r++) {
      var off = r * cols;
      var sum = 0.0;
      for (var c = 0; c < cols; c++) {
        sum += data[off + c] * x[c];
      }
      out[r] = sum;
    }
  };

  MiniMindEngine.prototype.matvecF16 = function (out, x, tensor) {
    var rows = tensor.rows;
    var cols = tensor.cols;
    var data = tensor.data;
    var fp16 = this.fp16;
    for (var r = 0; r < rows; r++) {
      var off = r * cols;
      var sum = 0.0;
      for (var c = 0; c < cols; c++) {
        sum += fp16[data[off + c]] * x[c];
      }
      out[r] = sum;
    }
  };

  MiniMindEngine.prototype.matvec = function (out, x, tensor) {
    if (tensor.dtype === 'q8_0') {
      this.matvecQ8(out, x, tensor);
    } else if (tensor.dtype === 'q4_0') {
      this.matvecQ4(out, x, tensor);
    } else if (tensor.dtype === 'f32') {
      this.matvecF32(out, x, tensor);
    } else if (tensor.dtype === 'f16') {
      this.matvecF16(out, x, tensor);
    } else {
      throw new Error('Unsupported matvec dtype: ' + tensor.dtype);
    }
  };

  MiniMindEngine.prototype.swiglu = function (out, x, expert, inter) {
    var hb = this.hb;
    var hb2 = this.hb2;
    this.matvec(hb, x, expert.wGate);
    this.matvec(hb2, x, expert.wUp);
    for (var im = 0; im < inter; im++) {
      var g = hb[im];
      hb[im] = (g / (1.0 + Math.exp(-g))) * hb2[im];
    }
    this.matvec(out, hb, expert.wDown);
  };

  MiniMindEngine.prototype.getLastRouting = function () {
    if (!this.useMoe) return null;
    var k = this.numExpertsPerTok;
    var layers = new Array(this.numLayers);
    for (var l = 0; l < this.numLayers; l++) {
      var off = l * k;
      var indices = new Array(k);
      var weights = new Array(k);
      for (var j = 0; j < k; j++) {
        indices[j] = this.lastTopkIdx[off + j];
        weights[j] = this.lastTopkWeight[off + j];
      }
      layers[l] = { indices: indices, weights: weights };
    }
    return layers;
  };

  MiniMindEngine.prototype.forwardToken = function (tokenId, pos, computeLogits) {
    if (pos < 0 || pos >= this.maxContextLen) {
      throw new Error('Position out of range: ' + pos + ' (max ' + this.maxContextLen + ')');
    }
    var wantLogits = computeLogits !== false;
    var hidden = this.hiddenSize;
    var numHeads = this.numHeads;
    var headDim = this.headDim;
    var kvDim = this.kvDim;
    var kvMul = this.kvMul;
    var inter = this.intermediateSize;
    var invScale = this.invSqrtHeadDim;

    var x = this.x;
    var xb = this.xb;
    var xb2 = this.xb2;
    var q = this.q;
    var k = this.k;
    var v = this.v;
    var qOut = this.qOut;
    var att = this.att;
    var hb = this.hb;
    var hb2 = this.hb2;
    var kCache = this.kCache;
    var vCache = this.vCache;
    var layerStride = this.maxContextLen * kvDim;

    this.embedLookup(tokenId, x);

    for (var l = 0; l < this.numLayers; l++) {
      var layer = this.layers[l];
      var lOff = l * layerStride;

      // Attention pre-norm
      this.rmsNorm(xb, x, layer.inputNorm);

      // Q, K, V projections
      this.matvec(q, xb, layer.wq);
      this.matvec(k, xb, layer.wk);
      this.matvec(v, xb, layer.wv);

      // Half-split RoPE on Q and K
      this.applyRope(q, numHeads, pos);
      this.applyRope(k, this.numKvHeads, pos);

      // Save K and V into cache at position pos
      var kvPosOff = lOff + pos * kvDim;
      kCache.set(k, kvPosOff);
      vCache.set(v, kvPosOff);

      // Grouped-Query Attention (contiguous head groups matching HF repeat_kv)
      for (var h = 0; h < numHeads; h++) {
        var qOff = h * headDim;
        var kvHead = Math.floor(h / kvMul);
        var kvHeadOff = kvHead * headDim;

        var maxScore = -Infinity;
        for (var t = 0; t <= pos; t++) {
          var kOff = lOff + t * kvDim + kvHeadOff;
          var score = 0.0;
          for (var d = 0; d < headDim; d++) {
            score += q[qOff + d] * kCache[kOff + d];
          }
          score *= invScale;
          att[t] = score;
          if (score > maxScore) maxScore = score;
        }

        // Stable softmax
        var expSum = 0.0;
        for (var ts = 0; ts <= pos; ts++) {
          var e = Math.exp(att[ts] - maxScore);
          att[ts] = e;
          expSum += e;
        }
        var invSum = 1.0 / expSum;

        // Weighted sum of V
        for (var dv = 0; dv < headDim; dv++) {
          qOut[qOff + dv] = 0.0;
        }
        for (var tv = 0; tv <= pos; tv++) {
          var a = att[tv] * invSum;
          var vOff = lOff + tv * kvDim + kvHeadOff;
          for (var dw = 0; dw < headDim; dw++) {
            qOut[qOff + dw] += a * vCache[vOff + dw];
          }
        }
      }

      // Output projection + residual
      this.matvec(xb2, qOut, layer.wo);
      for (var ir = 0; ir < hidden; ir++) {
        x[ir] += xb2[ir];
      }

      // MLP pre-norm + Dense SwiGLU or MoE FFN
      this.rmsNorm(xb, x, layer.postNorm);
      if (!this.useMoe) {
        this.matvec(hb, xb, layer.wGate);
        this.matvec(hb2, xb, layer.wUp);
        for (var im = 0; im < inter; im++) {
          var g = hb[im];
          hb[im] = (g / (1.0 + Math.exp(-g))) * hb2[im];
        }
        this.matvec(xb2, hb, layer.wDown);
        for (var ir2 = 0; ir2 < hidden; ir2++) {
          x[ir2] += xb2[ir2];
        }
      } else {
        var nExp = this.nRoutedExperts;
        var topK = this.numExpertsPerTok;
        var moeInter = this.moeIntermediateSize;
        var rLogits = this.routerLogits;
        var rScores = this.routerScores;
        var rUsed = this.routerUsed;
        var tIdx = this.topkIdx;
        var tW = this.topkWeight;
        var moeOut = this.moeOut;

        // 1. Router gate logits
        this.matvec(rLogits, xb, layer.moeGate);

        // 2. Scoring function (softmax / sigmoid)
        if (this.scoringFunc === 'softmax') {
          var maxR = -Infinity;
          for (var re = 0; re < nExp; re++) {
            if (rLogits[re] > maxR) maxR = rLogits[re];
          }
          var sumR = 0.0;
          for (var re2 = 0; re2 < nExp; re2++) {
            var ev = Math.exp(rLogits[re2] - maxR);
            rScores[re2] = ev;
            sumR += ev;
          }
          var invR = 1.0 / sumR;
          for (var re3 = 0; re3 < nExp; re3++) {
            rScores[re3] *= invR;
          }
        } else {
          for (var rs = 0; rs < nExp; rs++) {
            rScores[rs] = 1.0 / (1.0 + Math.exp(-rLogits[rs]));
          }
        }

        // 3. Top-K expert selection (zero-allocation linear scan)
        rUsed.fill(0);
        var wSum = 0.0;
        for (var kk = 0; kk < topK; kk++) {
          var bestE = -1;
          var bestS = -Infinity;
          for (var ec = 0; ec < nExp; ec++) {
            if (!rUsed[ec] && rScores[ec] > bestS) {
              bestS = rScores[ec];
              bestE = ec;
            }
          }
          rUsed[bestE] = 1;
          tIdx[kk] = bestE;
          tW[kk] = bestS;
          wSum += bestS;
        }
        if (topK > 1 && this.normTopkProb) {
          var invWSum = 1.0 / (wSum + 1e-20);
          for (var kn = 0; kn < topK; kn++) {
            tW[kn] *= invWSum;
          }
        }

        // Record routing decision for alignment verification
        var rSaveOff = l * topK;
        for (var ks = 0; ks < topK; ks++) {
          this.lastTopkIdx[rSaveOff + ks] = tIdx[ks];
          this.lastTopkWeight[rSaveOff + ks] = tW[ks];
        }

        // 4. Execute ONLY the selected Top-K routed experts and accumulate weighted outputs
        moeOut.fill(0);
        for (var ke = 0; ke < topK; ke++) {
          var expWeight = tW[ke];
          this.swiglu(xb2, xb, layer.experts[tIdx[ke]], moeInter);
          for (var io = 0; io < hidden; io++) {
            moeOut[io] += expWeight * xb2[io];
          }
        }

        // 5. Add shared expert(s) output if present
        for (var sh = 0; sh < this.nSharedExperts; sh++) {
          this.swiglu(xb2, xb, layer.sharedExperts[sh], moeInter);
          for (var is = 0; is < hidden; is++) {
            moeOut[is] += xb2[is];
          }
        }

        for (var irm = 0; irm < hidden; irm++) {
          x[irm] += moeOut[irm];
        }
      }
    }

    if (!wantLogits) return null;

    this.rmsNorm(xb, x, this.finalNorm);
    this.matvec(this.logits, xb, this.lmHead);
    return this.logits;
  };

  MiniMindEngine.prototype.buildTruncatedPromptTokens = function (
    tokenizer,
    systemPrompt,
    historyMessages,
    reserveGenTokens
  ) {
    var reserve = Math.max(16, reserveGenTokens || 64);
    var budget = Math.max(32, this.maxContextLen - reserve);

    var sysMsg = {
      role: 'system',
      content: typeof systemPrompt === 'string' && systemPrompt.length > 0
        ? systemPrompt
        : 'You are a helpful assistant'
    };

    var turns = [];
    for (var i = 0; i < historyMessages.length; i++) {
      var m = historyMessages[i];
      if (m.role === 'user' || m.role === 'assistant') {
        turns.push({ role: m.role, content: m.content || '' });
      }
    }

    // Try dropping oldest turns while preserving system prompt and latest turn.
    var startIdx = 0;
    var promptText;
    var tokens;
    while (startIdx < turns.length) {
      var slice = [sysMsg].concat(turns.slice(startIdx));
      promptText = tokenizer.applyChatTemplate(slice, { addGenerationPrompt: true });
      tokens = tokenizer.encode(promptText);
      if (tokens.length <= budget || startIdx === turns.length - 1) {
        break;
      }
      // Drop user+assistant pair together when possible to keep roles balanced.
      if (turns[startIdx].role === 'user' && startIdx + 2 < turns.length && turns[startIdx + 1].role === 'assistant') {
        startIdx += 2;
      } else {
        startIdx += 1;
      }
    }

    if (!tokens) {
      promptText = tokenizer.applyChatTemplate([sysMsg], { addGenerationPrompt: true });
      tokens = tokenizer.encode(promptText);
    }

    // If even [system, latestUser] exceeds budget, trim oldest tokens of the latest user message.
    if (tokens.length > budget && turns.length > 0) {
      var sysText = tokenizer.applyChatTemplate([sysMsg], { addGenerationPrompt: false });
      var sysTokens = tokenizer.encode(sysText);
      var prefixTokens = tokenizer.encode('<|im_start|>user\n');
      var suffixTokens = tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n');
      var lastContentTokens = tokenizer.encode(turns[turns.length - 1].content || '');
      var fixedLen = sysTokens.length + prefixTokens.length + suffixTokens.length;
      if (fixedLen < budget) {
        var keepUser = budget - fixedLen;
        var trimmedUser = lastContentTokens.slice(Math.max(0, lastContentTokens.length - keepUser));
        tokens = sysTokens.concat(prefixTokens, trimmedUser, suffixTokens);
      } else {
        // Extreme edge case: keep beginning of system + suffix within budget
        var keepSys = Math.max(1, budget - suffixTokens.length);
        tokens = sysTokens.slice(0, keepSys).concat(suffixTokens).slice(0, budget);
      }
    }

    return tokens;
  };

  MiniMindEngine.prototype.sampleToken = function (logits, options) {
    var opts = options || {};
    var temperature = opts.temperature !== undefined ? opts.temperature : 0.7;
    var topP = opts.topP !== undefined ? opts.topP : 0.9;
    var repetitionPenalty = opts.repetitionPenalty !== undefined ? opts.repetitionPenalty : 1.0;
    var seenTokens = opts.seenTokens || null;

    var V = logits.length;
    var probs = this.probs;
    probs.set(logits);

    // HF-style repetition penalty over recent unique token IDs.
    if (repetitionPenalty > 1.0 && seenTokens && seenTokens.length > 0) {
      var start = Math.max(0, seenTokens.length - 128);
      var applied = new Set();
      for (var s = start; s < seenTokens.length; s++) {
        var tid = seenTokens[s];
        if (tid >= 0 && tid < V && !applied.has(tid)) {
          applied.add(tid);
          var lv = probs[tid];
          probs[tid] = lv > 0 ? lv / repetitionPenalty : lv * repetitionPenalty;
        }
      }
    }

    // Greedy decoding.
    if (temperature <= 1e-6) {
      var bestId = 0;
      var bestVal = probs[0];
      for (var i = 1; i < V; i++) {
        if (probs[i] > bestVal) {
          bestVal = probs[i];
          bestId = i;
        }
      }
      return bestId;
    }

    var invT = 1.0 / temperature;
    var maxLogit = -Infinity;
    for (var j = 0; j < V; j++) {
      var scaled = probs[j] * invT;
      probs[j] = scaled;
      if (scaled > maxLogit) maxLogit = scaled;
    }

    var expSum = 0.0;
    for (var k = 0; k < V; k++) {
      var ev = Math.exp(probs[k] - maxLogit);
      probs[k] = ev;
      expSum += ev;
    }
    var invSum = 1.0 / expSum;
    for (var m = 0; m < V; m++) {
      probs[m] *= invSum;
    }

    // Top-p (nucleus) filtering without full-vocab object allocation.
    var pLimit = Math.min(Math.max(topP, 0.01), 1.0);
    if (pLimit < 0.9999) {
      var candIdx = this.candIdx;
      var candCount = 0;
      for (var c = 0; c < V; c++) {
        if (probs[c] > 1e-7) {
          candIdx[candCount++] = c;
        }
      }
      if (candCount === 0) {
        return 0;
      }
      // Sort only active candidate subarray by descending probability.
      var view = candIdx.subarray(0, candCount);
      view.sort(function (a, b) {
        return probs[b] - probs[a];
      });

      var cumProb = 0.0;
      var keep = 0;
      for (var n = 0; n < candCount; n++) {
        cumProb += probs[view[n]];
        keep = n + 1;
        if (cumProb >= pLimit) break;
      }

      var r = Math.random() * cumProb;
      var acc = 0.0;
      for (var p = 0; p < keep; p++) {
        var idx = view[p];
        acc += probs[idx];
        if (acc >= r) return idx;
      }
      return view[keep - 1];
    }

    var rand = Math.random();
    var running = 0.0;
    for (var q = 0; q < V; q++) {
      running += probs[q];
      if (running >= rand) return q;
    }
    return V - 1;
  };

  if (root) {
    root.MiniMindEngine = MiniMindEngine;
    root.parseMM2B = parseMM2B;
    root.buildFp16Table = buildFp16Table;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      MiniMindEngine: MiniMindEngine,
      parseMM2B: parseMM2B,
      buildFp16Table: buildFp16Table
    };
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this));
