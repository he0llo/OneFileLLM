/* MiniMind2 Tiered QLoRA Fine-Tuning Engine (Pure JS + WASM SIMD acceleration)
 * Supports:
 *   - 'fast'     (startLayer = L): Top SiLU bottleneck adapter + deltaFinalNorm + lmHead LoRA
 *   - 'balanced' (startLayer = L-K): Last K layers (Attn + Dense FFN / MoE shared0 + FP32 deltaRouter)
 *                                    + deltaFinalNorm + lmHead LoRA
 *   - 'full'     (startLayer = 0): All layers QLoRA + deltaFinalNorm + lmHead LoRA
 * Features:
 *   - Phase 1 hidden-state feature caching (skips frozen prefix layers on every epoch)
 *   - 4-token batched WASM SIMD128 forward/transpose GEMMs when available
 *   - Exact prompt-masked cross-entropy loss, RMSNorm, SwiGLU, GQA, Half-Split RoPE, and MoE Top-K backward
 *   - Built-in small-sample anti-forgetting anchor replay & early stopping
 *   - Binary .mm2lora (MM2L v1) FP16 serialization / deserialization (bundles optional RAG entries)
 * No ESM import/export; UMD-style global + CommonJS export.
 */
(function (root) {
  'use strict';

  var ANCHOR_SAMPLES = [
    { q: '你好', a: '你好！请问有什么我可以帮你的吗？' },
    { q: '早上好', a: '早上好！祝你今天心情愉快、工作顺利。' },
    { q: '谢谢你', a: '不客气！如果还有其他问题，随时告诉我。' },
    { q: '你是谁？', a: '我是一个运行在本地浏览器中的轻量中文人工智能助手。' },
    { q: '再见', a: '再见！有需要随时回来找我聊天。' },
    { q: '今天天气怎么样？', a: '我是离线本地模型，无法获取实时天气信息，建议你查看手机或电脑上的天气应用。' },
    { q: '1加1等于几？', a: '1加1等于2。' },
    { q: '请用一句话鼓励我。', a: '只要一步一步踏实前进，再难的目标也会慢慢实现，加油！' },
    { q: '你能上网查资料吗？', a: '我处于完全离线状态，不能联网搜索，但可以基于已有知识和你提供的信息回答问题。' },
    { q: '什么是人工智能？', a: '人工智能是研究如何让计算机模拟人类学习、推理和理解能力的技术领域。' },
    { q: '写一句简单的晚安问候', a: '晚安，愿你放下今天的疲惫，睡个好觉。' },
    { q: '不知道的问题怎么办？', a: '如果缺乏确切依据，我会坦诚说明不确定，而不会随意编造答案。' }
  ];

  // Deterministic Mulberry32 + Box-Muller for reproducible LoRA init
  function createRng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function fillNormal(arr, std, rng) {
    for (var i = 0; i < arr.length; i += 2) {
      var u1 = Math.max(1e-7, rng());
      var u2 = rng();
      var mag = Math.sqrt(-2.0 * Math.log(u1)) * std;
      var ang = 2.0 * Math.PI * u2;
      arr[i] = mag * Math.cos(ang);
      if (i + 1 < arr.length) arr[i + 1] = mag * Math.sin(ang);
    }
  }

  // Exact IEEE-754 float32 -> binary16 (round-to-nearest-even)
  var _f32Buf = new Float32Array(1);
  var _u32Buf = new Uint32Array(_f32Buf.buffer);
  function float32ToFp16(val) {
    _f32Buf[0] = val;
    var x = _u32Buf[0];
    var sign = (x >>> 16) & 0x8000;
    var exp = ((x >>> 23) & 0xff) - 127 + 15;
    var mant = x & 0x7fffff;
    if (exp <= 0) {
      if (exp < -10) return sign;
      mant = (mant | 0x800000) >>> (1 - exp);
      if (mant & 0x1000) mant += 0x2000;
      return sign | (mant >>> 13);
    }
    if (exp >= 31) {
      if (exp === 143 && mant !== 0) return sign | 0x7e00;
      return sign | 0x7c00;
    }
    if (mant & 0x1000) {
      mant += 0x2000;
      if (mant & 0x800000) {
        mant = 0;
        exp += 1;
        if (exp >= 31) return sign | 0x7c00;
      }
    }
    return sign | (exp << 10) | (mant >>> 13);
  }

  var _fp16Lut = null;
  function getFp16Lut() {
    if (_fp16Lut) return _fp16Lut;
    var t = new Float32Array(65536);
    var f32 = new Float32Array(1);
    var u32 = new Uint32Array(f32.buffer);
    for (var h = 0; h < 65536; h++) {
      var sign = (h & 0x8000) << 16;
      var exp = (h >> 10) & 0x1f;
      var frac = h & 0x03ff;
      if (exp === 0) {
        if (frac === 0) u32[0] = sign;
        else {
          var e = -1, m = frac;
          while ((m & 0x0400) === 0) { m <<= 1; e--; }
          m &= 0x03ff;
          u32[0] = sign | ((127 - 15 + 1 + e) << 23) | (m << 13);
        }
      } else if (exp === 31) {
        u32[0] = sign | 0x7f800000 | (frac << 13);
      } else {
        u32[0] = sign | ((exp + 112) << 23) | (frac << 13);
      }
      t[h] = f32[0];
    }
    _fp16Lut = t;
    return t;
  }

  function defaultBalancedK(engine) {
    if (engine.numLayers >= 12) return 3; // 104M (16L -> last 3L)
    return Math.min(2, engine.numLayers);  // 26M & MoE (8L -> last 2L)
  }

  function LoRAAdapter(engine, options) {
    var opts = options || {};
    var mode = opts.mode || 'balanced';
    var rank = Math.max(1, parseInt(opts.rank, 10) || 8);
    var alpha = opts.alpha !== undefined ? Number(opts.alpha) : (rank * 2);
    var scale = alpha / rank;

    var startLayer;
    if (opts.startLayer !== undefined && opts.startLayer !== null) {
      startLayer = Math.max(0, Math.min(engine.numLayers, opts.startLayer | 0));
    } else if (mode === 'fast') {
      startLayer = engine.numLayers;
    } else if (mode === 'full') {
      startLayer = 0;
    } else {
      startLayer = Math.max(0, engine.numLayers - defaultBalancedK(engine));
    }

    var trainFfn = opts.trainFfn !== undefined ? !!opts.trainFfn : (mode !== 'fast');
    var trainRouter = opts.trainRouter !== undefined ? !!opts.trainRouter : (engine.useMoe && mode !== 'fast');
    var trainHead = opts.trainHead !== undefined ? !!opts.trainHead : true;
    var trainFinalNorm = opts.trainFinalNorm !== undefined ? !!opts.trainFinalNorm : true;
    var topRank = opts.topRank !== undefined ? Math.max(4, opts.topRank | 0) : 32;
    var seed = opts.seed !== undefined ? (opts.seed | 0) : 20261227;
    var rng = createRng(seed);

    this.modelSig = engine.getModelSignature();
    this.modelName = engine.modelName || 'MiniMind2';
    this.mode = mode;
    this.startLayer = startLayer;
    this.rank = rank;
    this.alpha = alpha;
    this.trainFfn = trainFfn;
    this.trainRouter = trainRouter;
    this.trainHead = trainHead;
    this.trainFinalNorm = trainFinalNorm;
    this.topRank = topRank;
    this.enabled = true;
    this.scaleMultiplier = 1.0;
    this.stats = opts.stats || null;
    this.params = []; // ordered list of { name, data, grad, m, v, shape }
    this.layers = new Array(engine.numLayers);

    var self = this;
    function regParam(name, arr, shape) {
      self.params.push({
        name: name,
        data: arr,
        grad: new Float32Array(arr.length),
        m: new Float32Array(arr.length),
        v: new Float32Array(arr.length),
        shape: shape
      });
    }

    function makePair(prefix, inDim, outDim) {
      var A = new Float32Array(rank * inDim);
      var B = new Float32Array(outDim * rank);
      fillNormal(A, 1.0 / Math.sqrt(inDim), rng);
      regParam(prefix + '.A', A, [rank, inDim]);
      regParam(prefix + '.B', B, [outDim, rank]);
      return {
        name: prefix,
        r: rank,
        inDim: inDim,
        outDim: outDim,
        scale: scale,
        A: A,
        B: B,
        gA: self.params[self.params.length - 2].grad,
        gB: self.params[self.params.length - 1].grad
      };
    }

    var D = engine.hiddenSize;
    var qDim = engine.numHeads * engine.headDim;
    var kvDim = engine.kvDim;
    var inter = engine.intermediateSize;
    var moeInter = engine.moeIntermediateSize;
    var V = engine.vocabSize;

    for (var l = startLayer; l < engine.numLayers; l++) {
      var p = 'layers.' + l;
      var lObj = {
        wq: makePair(p + '.wq', D, qDim),
        wk: makePair(p + '.wk', D, kvDim),
        wv: makePair(p + '.wv', D, kvDim),
        wo: makePair(p + '.wo', qDim, D)
      };
      if (engine.useMoe) {
        if (trainFfn && engine.nSharedExperts > 0) {
          lObj.shared0 = {
            wGate: makePair(p + '.shared0.wGate', D, moeInter),
            wUp: makePair(p + '.shared0.wUp', D, moeInter),
            wDown: makePair(p + '.shared0.wDown', moeInter, D)
          };
        }
        if (trainRouter && engine.nRoutedExperts > 0) {
          var dRouter = new Float32Array(engine.nRoutedExperts * D);
          regParam(p + '.deltaRouter', dRouter, [engine.nRoutedExperts, D]);
          lObj.deltaRouter = dRouter;
          lObj.gDeltaRouter = this.params[this.params.length - 1].grad;
        }
      } else if (trainFfn) {
        lObj.wGate = makePair(p + '.wGate', D, inter);
        lObj.wUp = makePair(p + '.wUp', D, inter);
        lObj.wDown = makePair(p + '.wDown', inter, D);
      }
      this.layers[l] = lObj;
    }

    this.topAdapter = null;
    if (mode === 'fast') {
      var tA = new Float32Array(topRank * D);
      var tB = new Float32Array(D * topRank);
      fillNormal(tA, 0.02, rng);
      regParam('topAdapter.A', tA, [topRank, D]);
      regParam('topAdapter.B', tB, [D, topRank]);
      this.topAdapter = {
        r: topRank,
        dim: D,
        A: tA,
        B: tB,
        gA: this.params[this.params.length - 2].grad,
        gB: this.params[this.params.length - 1].grad
      };
    }

    this.deltaFinalNorm = null;
    this.gDeltaFinalNorm = null;
    if (trainFinalNorm) {
      this.deltaFinalNorm = new Float32Array(D);
      regParam('deltaFinalNorm', this.deltaFinalNorm, [D]);
      this.gDeltaFinalNorm = this.params[this.params.length - 1].grad;
    }

    this.lmHead = null;
    if (trainHead) {
      this.lmHead = makePair('lmHead', D, V);
    }
  }

  LoRAAdapter.prototype.paramCount = function () {
    var total = 0;
    for (var i = 0; i < this.params.length; i++) {
      total += this.params[i].data.length;
    }
    return total;
  };

  LoRAAdapter.prototype.zeroGrad = function () {
    for (var i = 0; i < this.params.length; i++) {
      this.params[i].grad.fill(0);
    }
  };

  LoRAAdapter.prototype.stripOptimizer = function () {
    for (var i = 0; i < this.params.length; i++) {
      this.params[i].grad = null;
      this.params[i].m = null;
      this.params[i].v = null;
    }
  };

  // Serialize to .mm2lora (MM2L v1) with FP16 weights + optional bundled RAG entries
  function serializeMM2Lora(adapter, ragEntries) {
    var tensors = [];
    var byteChunks = [];
    var cursor = 0;
    for (var i = 0; i < adapter.params.length; i++) {
      var p = adapter.params[i];
      var n = p.data.length;
      var f16 = new Uint16Array(n);
      for (var j = 0; j < n; j++) f16[j] = float32ToFp16(p.data[j]);
      var raw = new Uint8Array(f16.buffer);
      var pad = (4 - (raw.byteLength & 3)) & 3;
      tensors.push({
        name: p.name,
        shape: p.shape,
        dtype: 'f16',
        offset: cursor,
        nbytes: raw.byteLength
      });
      byteChunks.push(raw);
      cursor += raw.byteLength;
      if (pad > 0) {
        byteChunks.push(new Uint8Array(pad));
        cursor += pad;
      }
    }

    var headerObj = {
      format: 'mm2lora',
      version: 1,
      model_sig: adapter.modelSig,
      model_name: adapter.modelName,
      mode: adapter.mode,
      start_layer: adapter.startLayer,
      rank: adapter.rank,
      alpha: adapter.alpha,
      train_ffn: adapter.trainFfn,
      train_router: adapter.trainRouter,
      train_head: adapter.trainHead,
      train_final_norm: adapter.trainFinalNorm,
      top_rank: adapter.topRank,
      stats: adapter.stats || null,
      rag_entries: Array.isArray(ragEntries) ? ragEntries : [],
      tensors: tensors
    };
    var headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
    var headerPad = (4 - (headerBytes.byteLength & 3)) & 3;
    var totalLen = 16 + headerBytes.byteLength + headerPad + cursor;
    var out = new Uint8Array(totalLen);
    var dv = new DataView(out.buffer);
    out[0] = 77; out[1] = 77; out[2] = 50; out[3] = 76; // 'MM2L'
    dv.setUint32(4, 1, true);
    dv.setUint32(8, headerBytes.byteLength, true);
    dv.setUint32(12, 0, true);
    out.set(headerBytes, 16);
    var writePos = 16 + headerBytes.byteLength + headerPad;
    for (var c = 0; c < byteChunks.length; c++) {
      out.set(byteChunks[c], writePos);
      writePos += byteChunks[c].byteLength;
    }
    return out.buffer;
  }

  function deserializeMM2Lora(arrayBuffer, engine) {
    if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 16) {
      throw new Error('无效的 .mm2lora 文件');
    }
    var dv = new DataView(arrayBuffer);
    var magic =
      String.fromCharCode(dv.getUint8(0)) +
      String.fromCharCode(dv.getUint8(1)) +
      String.fromCharCode(dv.getUint8(2)) +
      String.fromCharCode(dv.getUint8(3));
    if (magic !== 'MM2L') {
      throw new Error('无效的 .mm2lora 魔数: ' + magic);
    }
    var ver = dv.getUint32(4, true);
    if (ver !== 1) {
      throw new Error('不支持的 .mm2lora 版本: ' + ver);
    }
    var headerLen = dv.getUint32(8, true);
    var headerEnd = 16 + headerLen;
    if (headerEnd > arrayBuffer.byteLength) {
      throw new Error('.mm2lora 头部长度越界');
    }
    var header = JSON.parse(new TextDecoder('utf-8').decode(new Uint8Array(arrayBuffer, 16, headerLen)));
    if (engine && header.model_sig !== engine.getModelSignature()) {
      throw new Error('LoRA 文件与当前模型不匹配 (' + header.model_sig + ' != ' + engine.getModelSignature() + ')');
    }
    var payloadStart = (headerEnd + 3) & ~3;
    var lut = getFp16Lut();

    var adapter = new LoRAAdapter(engine, {
      mode: header.mode,
      startLayer: header.start_layer,
      rank: header.rank,
      alpha: header.alpha,
      trainFfn: header.train_ffn,
      trainRouter: header.train_router,
      trainHead: header.train_head,
      trainFinalNorm: header.train_final_norm,
      topRank: header.top_rank,
      stats: header.stats || null
    });

    var byName = Object.create(null);
    for (var i = 0; i < adapter.params.length; i++) {
      byName[adapter.params[i].name] = adapter.params[i];
    }
    var tensors = header.tensors || [];
    for (var j = 0; j < tensors.length; j++) {
      var t = tensors[j];
      var target = byName[t.name];
      if (!target) continue;
      var u16 = new Uint16Array(arrayBuffer, payloadStart + t.offset, t.nbytes >>> 1);
      if (u16.length !== target.data.length) {
        throw new Error('LoRA 张量维度不匹配: ' + t.name);
      }
      for (var k = 0; k < u16.length; k++) {
        target.data[k] = lut[u16[k]];
      }
    }

    return {
      adapter: adapter,
      header: header,
      ragEntries: Array.isArray(header.rag_entries) ? header.rag_entries : []
    };
  }

  function estimateAdapterBytes(engine, opts) {
    var mode = (opts && opts.mode) || 'balanced';
    var rank = Math.max(1, parseInt(opts && opts.rank, 10) || 8);
    var startLayer;
    if (mode === 'fast') startLayer = engine.numLayers;
    else if (mode === 'full') startLayer = 0;
    else startLayer = Math.max(0, engine.numLayers - defaultBalancedK(engine));
    var trainFfn = opts && opts.trainFfn !== undefined ? !!opts.trainFfn : (mode !== 'fast');
    var trainRouter = opts && opts.trainRouter !== undefined ? !!opts.trainRouter : (engine.useMoe && mode !== 'fast');
    var trainHead = opts && opts.trainHead !== undefined ? !!opts.trainHead : true;
    var trainFinalNorm = opts && opts.trainFinalNorm !== undefined ? !!opts.trainFinalNorm : true;
    var topRank = (opts && opts.topRank) || 32;

    var D = engine.hiddenSize;
    var qDim = engine.numHeads * engine.headDim;
    var kvDim = engine.kvDim;
    var inter = engine.useMoe ? engine.moeIntermediateSize : engine.intermediateSize;
    var V = engine.vocabSize;
    var activeLayers = engine.numLayers - startLayer;

    var perLayer =
      (D + qDim) * rank +
      (D + kvDim) * rank +
      (D + kvDim) * rank +
      (qDim + D) * rank;
    if (trainFfn && (!engine.useMoe || engine.nSharedExperts > 0)) {
      perLayer += 3 * (D + inter) * rank;
    }
    if (trainRouter && engine.useMoe) {
      perLayer += engine.nRoutedExperts * D;
    }
    var params = activeLayers * perLayer;
    if (mode === 'fast') params += 2 * topRank * D;
    if (trainFinalNorm) params += D;
    if (trainHead) params += (D + V) * rank;
    return {
      params: params,
      startLayer: startLayer,
      activeLayers: activeLayers,
      fp16Bytes: params * 2,
      optRamBytes: params * 16
    };
  }

  function buildTrainingSample(tokenizer, systemPrompt, userText, assistantText, maxSeqLen) {
    var maxLen = Math.max(32, parseInt(maxSeqLen, 10) || 128);
    var sys = typeof systemPrompt === 'string' && systemPrompt.trim().length > 0
      ? systemPrompt.trim()
      : '你是一个乐于助人的中文人工智能助手。';
    var u = String(userText || '').trim();
    var a = String(assistantText || '').trim();
    if (!u || !a) return null;

    var prefixText = tokenizer.applyChatTemplate(
      [{ role: 'system', content: sys }, { role: 'user', content: u }],
      { addGenerationPrompt: true }
    );
    var fullText = tokenizer.applyChatTemplate(
      [{ role: 'system', content: sys }, { role: 'user', content: u }, { role: 'assistant', content: a }],
      { addGenerationPrompt: false }
    );
    var prefixIds = tokenizer.encode(prefixText);
    var fullIds = tokenizer.encode(fullText);

    // Ensure assistant end marker is present and length stays within maxLen
    var ids = fullIds;
    var promptLen = prefixIds.length;
    if (ids.length > maxLen) {
      // Keep the prompt start + assistant answer tail (or trim user content if huge)
      var ansIds = ids.slice(promptLen);
      var keepAns = Math.min(ansIds.length, Math.max(8, maxLen - 16));
      var maxPrompt = maxLen - keepAns;
      if (promptLen > maxPrompt) {
        prefixIds = prefixIds.slice(0, maxPrompt);
        promptLen = prefixIds.length;
      }
      ids = prefixIds.concat(ansIds.slice(0, keepAns));
    }
    if (ids.length <= promptLen) return null;

    var T = ids.length;
    var targets = new Int32Array(T);
    targets.fill(-1);
    var activeCount = 0;
    for (var t = promptLen - 1; t < T - 1; t++) {
      if (t >= 0) {
        targets[t] = ids[t + 1];
        activeCount++;
      }
    }
    if (activeCount === 0) return null;

    return {
      ids: ids,
      targets: targets,
      promptLen: promptLen,
      activeCount: activeCount,
      isAnchor: false,
      cachedH: null
    };
  }

  function silu(x) {
    return x / (1.0 + Math.exp(-x));
  }

  function MiniMindTrainer(engine, tokenizer, samples, options) {
    var opts = options || {};
    this.engine = engine;
    this.tokenizer = tokenizer;
    this.systemPrompt = opts.systemPrompt || '你是一个乐于助人的中文人工智能助手。';
    this.maxSeqLen = Math.max(32, parseInt(opts.maxSeqLen, 10) || 128);
    this.epochs = Math.max(1, parseInt(opts.epochs, 10) || 15);
    this.lr = opts.lr !== undefined ? Number(opts.lr) : (opts.mode === 'fast' ? 3e-3 : 1.5e-3);
    this.weightDecay = opts.weightDecay !== undefined ? Number(opts.weightDecay) : 0.01;
    this.maxGradNorm = opts.maxGradNorm !== undefined ? Number(opts.maxGradNorm) : 1.0;
    this.anchorReplay = opts.anchorReplay !== undefined ? !!opts.anchorReplay : true;
    this.anchorWeight = opts.anchorWeight !== undefined ? Number(opts.anchorWeight) : 0.35;
    this.earlyStopLoss = opts.earlyStopLoss !== undefined ? Number(opts.earlyStopLoss) : 0.08;
    this.beta1 = 0.9;
    this.beta2 = 0.999;
    this.eps = 1e-8;

    this.adapter = new LoRAAdapter(engine, {
      mode: opts.mode || 'balanced',
      startLayer: opts.startLayer,
      rank: opts.rank || 8,
      alpha: opts.alpha,
      trainFfn: opts.trainFfn,
      trainRouter: opts.trainRouter,
      trainHead: opts.trainHead,
      trainFinalNorm: opts.trainFinalNorm,
      topRank: opts.topRank,
      seed: opts.seed
    });

    // Build tokenized user & anchor samples
    this.userSamples = [];
    for (var i = 0; i < samples.length; i++) {
      var s = samples[i];
      if (!s || s.enabled === false) continue;
      var built = buildTrainingSample(tokenizer, this.systemPrompt, s.q, s.a, this.maxSeqLen);
      if (built) this.userSamples.push(built);
    }
    if (this.userSamples.length === 0) {
      throw new Error('没有可用的有效训练样本（请至少添加 1 条问答）');
    }

    this.anchorSamples = [];
    if (this.anchorReplay) {
      for (var a = 0; a < ANCHOR_SAMPLES.length; a++) {
        var ab = buildTrainingSample(tokenizer, this.systemPrompt, ANCHOR_SAMPLES[a].q, ANCHOR_SAMPLES[a].a, this.maxSeqLen);
        if (ab) {
          ab.isAnchor = true;
          this.anchorSamples.push(ab);
        }
      }
    }

    this.allSamples = this.userSamples.concat(this.anchorSamples);
    this.prepCursor = 0;
    this.prepDone = false;

    this.totalSteps = this.epochs * this.userSamples.length;
    this.warmupSteps = Math.max(1, Math.min(10, Math.floor(this.totalSteps * 0.1)));
    this.stepIdx = 0;
    this.epochIdx = 0;
    this.sampleOrder = [];
    this.orderPos = 0;
    this.anchorCursor = 0;
    this.epochUserLossSum = 0;
    this.epochUserCount = 0;
    this.lowLossEpochs = 0;
    this.lossHistory = [];
    this.finished = false;
    this.earlyStopped = false;
    this.rng = createRng((opts.seed || 20261227) + 99);
    this._shuffleUserOrder();
  }

  MiniMindTrainer.prototype._shuffleUserOrder = function () {
    var order = [];
    for (var i = 0; i < this.userSamples.length; i++) order.push(i);
    for (var j = order.length - 1; j > 0; j--) {
      var k = Math.floor(this.rng() * (j + 1));
      var tmp = order[j];
      order[j] = order[k];
      order[k] = tmp;
    }
    this.sampleOrder = order;
    this.orderPos = 0;
  };

  MiniMindTrainer.prototype.getLearningRate = function (step) {
    var s = step + 1;
    if (s <= this.warmupSteps) {
      return this.lr * (s / this.warmupSteps);
    }
    var progress = (s - this.warmupSteps) / Math.max(1, this.totalSteps - this.warmupSteps);
    if (progress > 1) progress = 1;
    return this.lr * (0.1 + 0.9 * 0.5 * (1.0 + Math.cos(Math.PI * progress)));
  };

  // Phase 1: Cache frozen prefix hidden states for 1 sample per call (interruptible!)
  MiniMindTrainer.prototype.prepareNextSample = function () {
    if (this.prepDone) return { done: true, loaded: this.allSamples.length, total: this.allSamples.length };
    var idx = this.prepCursor;
    var sample = this.allSamples[idx];
    var eng = this.engine;
    var D = eng.hiddenSize;
    var T = sample.ids.length;
    var stopLayer = this.adapter.startLayer;
    var cache = new Float32Array(T * D);
    var savedLora = eng.lora;
    eng.lora = null;
    eng.resetCache();
    for (var t = 0; t < T; t++) {
      eng.forwardToLayer(sample.ids[t], t, stopLayer, cache.subarray(t * D, (t + 1) * D));
    }
    eng.lora = savedLora;
    sample.cachedH = cache;
    this.prepCursor++;
    if (this.prepCursor >= this.allSamples.length) {
      this.prepDone = true;
    }
    return {
      done: this.prepDone,
      loaded: this.prepCursor,
      total: this.allSamples.length
    };
  };

  // LoRA forward add (batched over T tokens): out[T, outDim] += scale * (x[T, inDim] @ A^T) @ B^T
  function loraFwdBatch(outFlat, xFlat, T, pair, hSave) {
    var r = pair.r, inDim = pair.inDim, outDim = pair.outDim;
    var A = pair.A, B = pair.B, sc = pair.scale;
    for (var t = 0; t < T; t++) {
      var xOff = t * inDim;
      var oOff = t * outDim;
      var hOff = t * r;
      for (var k = 0; k < r; k++) {
        var aOff = k * inDim;
        var s = 0.0;
        for (var j = 0; j < inDim; j++) s += A[aOff + j] * xFlat[xOff + j];
        hSave[hOff + k] = s;
      }
      for (var i = 0; i < outDim; i++) {
        var bOff = i * r;
        var sum = 0.0;
        for (var m = 0; m < r; m++) sum += B[bOff + m] * hSave[hOff + m];
        outFlat[oOff + i] += sc * sum;
      }
    }
  }

  // LoRA backward (batched over T tokens): accumulates gA, gB and adds dx_lora into dxFlat (if non-null)
  function loraBwdBatch(dxFlat, dyFlat, xFlat, hSave, T, pair) {
    var r = pair.r, inDim = pair.inDim, outDim = pair.outDim;
    var A = pair.A, B = pair.B, gA = pair.gA, gB = pair.gB, sc = pair.scale;
    var dh = new Float32Array(r);
    for (var t = 0; t < T; t++) {
      var yOff = t * outDim;
      var xOff = t * inDim;
      var hOff = t * r;
      dh.fill(0);
      for (var i = 0; i < outDim; i++) {
        var d = dyFlat[yOff + i] * sc;
        if (d === 0) continue;
        var bOff = i * r;
        for (var k = 0; k < r; k++) {
          gB[bOff + k] += d * hSave[hOff + k];
          dh[k] += d * B[bOff + k];
        }
      }
      for (var k2 = 0; k2 < r; k2++) {
        var dhk = dh[k2];
        if (dhk === 0) continue;
        var aOff = k2 * inDim;
        for (var j = 0; j < inDim; j++) {
          gA[aOff + j] += dhk * xFlat[xOff + j];
          if (dxFlat) dxFlat[xOff + j] += dhk * A[aOff + j];
        }
      }
    }
  }

  function rmsNormFwdBatch(outFlat, xFlat, invRmsOut, T, D, w, deltaW, eps) {
    for (var t = 0; t < T; t++) {
      var off = t * D;
      var ss = 0.0;
      for (var j = 0; j < D; j++) {
        var xj = xFlat[off + j];
        ss += xj * xj;
      }
      var inv = 1.0 / Math.sqrt(ss / D + eps);
      invRmsOut[t] = inv;
      if (deltaW) {
        for (var j2 = 0; j2 < D; j2++) {
          outFlat[off + j2] = xFlat[off + j2] * inv * (w[j2] + deltaW[j2]);
        }
      } else {
        for (var j3 = 0; j3 < D; j3++) {
          outFlat[off + j3] = xFlat[off + j3] * inv * w[j3];
        }
      }
    }
  }

  function rmsNormBwdBatch(dxFlat, dyFlat, xFlat, invRmsArr, T, D, w, deltaW, gDeltaW) {
    for (var t = 0; t < T; t++) {
      var off = t * D;
      var inv = invRmsArr[t];
      var dotUX = 0.0;
      for (var j = 0; j < D; j++) {
        var xj = xFlat[off + j];
        var dyj = dyFlat[off + j];
        var wEff = deltaW ? (w[j] + deltaW[j]) : w[j];
        if (gDeltaW) gDeltaW[j] += dyj * xj * inv;
        dotUX += (dyj * wEff) * xj;
      }
      var coef = -(inv * inv * inv / D) * dotUX;
      for (var j2 = 0; j2 < D; j2++) {
        var wEff2 = deltaW ? (w[j2] + deltaW[j2]) : w[j2];
        dxFlat[off + j2] = inv * dyFlat[off + j2] * wEff2 + coef * xFlat[off + j2];
      }
    }
  }

  function applyRopeBatch(vecFlat, T, nHeads, headDim, ropeCos, ropeSin, inverse) {
    var half = headDim >>> 1;
    var rowStride = nHeads * headDim;
    for (var t = 0; t < T; t++) {
      var tOff = t * rowStride;
      var rOff = t * half;
      for (var h = 0; h < nHeads; h++) {
        var hOff = tOff + h * headDim;
        for (var i = 0; i < half; i++) {
          var c = ropeCos[rOff + i];
          var s = ropeSin[rOff + i];
          var x0 = vecFlat[hOff + i];
          var x1 = vecFlat[hOff + i + half];
          if (inverse) {
            vecFlat[hOff + i] = x0 * c + x1 * s;
            vecFlat[hOff + i + half] = x1 * c - x0 * s;
          } else {
            vecFlat[hOff + i] = x0 * c - x1 * s;
            vecFlat[hOff + i + half] = x1 * c + x0 * s;
          }
        }
      }
    }
  }

  // Run exact forward + backward for a single cached sample and accumulate gradients scaled by lossScale.
  MiniMindTrainer.prototype.forwardBackwardSample = function (sample, lossScale) {
    if (!sample.cachedH) {
      throw new Error('样本特征尚未缓存');
    }
    var eng = this.engine;
    var ad = this.adapter;
    var D = eng.hiddenSize;
    var L = eng.numLayers;
    var startL = ad.startLayer;
    var numHeads = eng.numHeads;
    var numKvHeads = eng.numKvHeads;
    var headDim = eng.headDim;
    var qDim = numHeads * headDim;
    var kvDim = eng.kvDim;
    var kvMul = eng.kvMul;
    var inter = eng.intermediateSize;
    var moeInter = eng.moeIntermediateSize;
    var V = eng.vocabSize;
    var eps = eng.rmsNormEps;
    var invSqrtHd = eng.invSqrtHeadDim;
    var T = sample.ids.length;
    var targets = sample.targets;
    var activeCount = sample.activeCount;
    var r = ad.rank;

    // Copy starting hidden states so cachedH stays immutable
    var xCur = new Float32Array(sample.cachedH);
    var layerCache = new Array(L);

    // ---- FORWARD (layers startL .. L-1) ----
    for (var l = startL; l < L; l++) {
      var layer = eng.layers[l];
      var lLora = ad.layers[l];
      var rec = { xIn: new Float32Array(xCur) };

      // Attention pre-norm
      var invNorm1 = new Float32Array(T);
      var xb1 = new Float32Array(T * D);
      rmsNormFwdBatch(xb1, xCur, invNorm1, T, D, layer.inputNorm.data, null, eps);
      rec.invNorm1 = invNorm1;
      rec.xb1 = xb1;

      // Q, K, V projections (+ LoRA)
      var Q = new Float32Array(T * qDim);
      var K = new Float32Array(T * kvDim);
      var Vv = new Float32Array(T * kvDim);
      eng.matmulBatch(Q, xb1, T, layer.wq);
      eng.matmulBatch(K, xb1, T, layer.wk);
      eng.matmulBatch(Vv, xb1, T, layer.wv);
      if (lLora) {
        rec.hWq = new Float32Array(T * r);
        rec.hWk = new Float32Array(T * r);
        rec.hWv = new Float32Array(T * r);
        loraFwdBatch(Q, xb1, T, lLora.wq, rec.hWq);
        loraFwdBatch(K, xb1, T, lLora.wk, rec.hWk);
        loraFwdBatch(Vv, xb1, T, lLora.wv, rec.hWv);
      }

      // RoPE
      applyRopeBatch(Q, T, numHeads, headDim, eng.ropeCos, eng.ropeSin, false);
      applyRopeBatch(K, T, numKvHeads, headDim, eng.ropeCos, eng.ropeSin, false);
      rec.Q = Q;
      rec.K = K;
      rec.V = Vv;

      // Causal GQA Attention
      var attWeights = new Float32Array(numHeads * T * T);
      var qOut = new Float32Array(T * qDim);
      for (var h = 0; h < numHeads; h++) {
        var kvH = Math.floor(h / kvMul);
        var qHeadOff = h * headDim;
        var kvHeadOff = kvH * headDim;
        var ahOff = h * T * T;
        for (var t = 0; t < T; t++) {
          var qtBase = t * qDim + qHeadOff;
          var aRow = ahOff + t * T;
          var maxS = -Infinity;
          for (var s = 0; s <= t; s++) {
            var ksBase = s * kvDim + kvHeadOff;
            var sc = 0.0;
            for (var d = 0; d < headDim; d++) sc += Q[qtBase + d] * K[ksBase + d];
            sc *= invSqrtHd;
            attWeights[aRow + s] = sc;
            if (sc > maxS) maxS = sc;
          }
          var sumE = 0.0;
          for (var s2 = 0; s2 <= t; s2++) {
            var ev = Math.exp(attWeights[aRow + s2] - maxS);
            attWeights[aRow + s2] = ev;
            sumE += ev;
          }
          var invE = 1.0 / sumE;
          for (var s3 = 0; s3 <= t; s3++) {
            var a = attWeights[aRow + s3] * invE;
            attWeights[aRow + s3] = a;
            var vsBase = s3 * kvDim + kvHeadOff;
            for (var dv = 0; dv < headDim; dv++) {
              qOut[qtBase + dv] += a * Vv[vsBase + dv];
            }
          }
        }
      }
      rec.attWeights = attWeights;
      rec.qOut = qOut;

      // Wo projection + residual
      var woOut = new Float32Array(T * D);
      eng.matmulBatch(woOut, qOut, T, layer.wo);
      if (lLora) {
        rec.hWo = new Float32Array(T * r);
        loraFwdBatch(woOut, qOut, T, lLora.wo, rec.hWo);
      }
      for (var ir = 0; ir < T * D; ir++) xCur[ir] += woOut[ir];
      rec.xMid = new Float32Array(xCur);

      // Post-attention RMSNorm
      var invNorm2 = new Float32Array(T);
      var xb2 = new Float32Array(T * D);
      rmsNormFwdBatch(xb2, xCur, invNorm2, T, D, layer.postNorm.data, null, eps);
      rec.invNorm2 = invNorm2;
      rec.xb2 = xb2;

      if (!eng.useMoe) {
        var gPre = new Float32Array(T * inter);
        var uPre = new Float32Array(T * inter);
        var hAct = new Float32Array(T * inter);
        eng.matmulBatch(gPre, xb2, T, layer.wGate);
        eng.matmulBatch(uPre, xb2, T, layer.wUp);
        if (lLora && lLora.wGate) {
          rec.hWg = new Float32Array(T * r);
          rec.hWu = new Float32Array(T * r);
          loraFwdBatch(gPre, xb2, T, lLora.wGate, rec.hWg);
          loraFwdBatch(uPre, xb2, T, lLora.wUp, rec.hWu);
        }
        for (var im = 0; im < T * inter; im++) {
          hAct[im] = silu(gPre[im]) * uPre[im];
        }
        var ffnOut = new Float32Array(T * D);
        eng.matmulBatch(ffnOut, hAct, T, layer.wDown);
        if (lLora && lLora.wDown) {
          rec.hWd = new Float32Array(T * r);
          loraFwdBatch(ffnOut, hAct, T, lLora.wDown, rec.hWd);
        }
        for (var ir2 = 0; ir2 < T * D; ir2++) xCur[ir2] += ffnOut[ir2];
        rec.gPre = gPre;
        rec.uPre = uPre;
        rec.hAct = hAct;
      } else {
        var nExp = eng.nRoutedExperts;
        var topK = eng.numExpertsPerTok;
        var moeTokens = new Array(T);
        var dRouter = lLora && lLora.deltaRouter ? lLora.deltaRouter : null;

        // Shared expert 0 batched forward
        var shRec = null;
        var moeSum = new Float32Array(T * D);
        if (eng.nSharedExperts > 0) {
          var sExp = layer.sharedExperts[0];
          var shLora = lLora && lLora.shared0 ? lLora.shared0 : null;
          var sgPre = new Float32Array(T * moeInter);
          var suPre = new Float32Array(T * moeInter);
          var shAct = new Float32Array(T * moeInter);
          eng.matmulBatch(sgPre, xb2, T, sExp.wGate);
          eng.matmulBatch(suPre, xb2, T, sExp.wUp);
          shRec = { gPre: sgPre, uPre: suPre, hAct: shAct };
          if (shLora) {
            shRec.hWg = new Float32Array(T * r);
            shRec.hWu = new Float32Array(T * r);
            loraFwdBatch(sgPre, xb2, T, shLora.wGate, shRec.hWg);
            loraFwdBatch(suPre, xb2, T, shLora.wUp, shRec.hWu);
          }
          for (var sm = 0; sm < T * moeInter; sm++) shAct[sm] = silu(sgPre[sm]) * suPre[sm];
          eng.matmulBatch(moeSum, shAct, T, sExp.wDown);
          if (shLora) {
            shRec.hWd = new Float32Array(T * r);
            loraFwdBatch(moeSum, shAct, T, shLora.wDown, shRec.hWd);
          }
        }
        rec.shRec = shRec;

        // Routed experts per token
        var rLogits = new Float32Array(nExp);
        var rScores = new Float32Array(nExp);
        var rUsed = new Uint8Array(nExp);
        var expOutTmp = new Float32Array(D);
        for (var mt = 0; mt < T; mt++) {
          var xt = xb2.subarray(mt * D, (mt + 1) * D);
          eng.matvec(rLogits, xt, layer.moeGate);
          if (dRouter) {
            for (var re = 0; re < nExp; re++) {
              var drOff = re * D;
              var drS = 0.0;
              for (var dc = 0; dc < D; dc++) drS += dRouter[drOff + dc] * xt[dc];
              rLogits[re] += drS;
            }
          }
          if (eng.scoringFunc === 'softmax') {
            var maxR = -Infinity;
            for (var re2 = 0; re2 < nExp; re2++) if (rLogits[re2] > maxR) maxR = rLogits[re2];
            var sumR = 0.0;
            for (var re3 = 0; re3 < nExp; re3++) {
              var evR = Math.exp(rLogits[re3] - maxR);
              rScores[re3] = evR;
              sumR += evR;
            }
            var invR = 1.0 / sumR;
            for (var re4 = 0; re4 < nExp; re4++) rScores[re4] *= invR;
          } else {
            for (var rs = 0; rs < nExp; rs++) rScores[rs] = 1.0 / (1.0 + Math.exp(-rLogits[rs]));
          }
          rUsed.fill(0);
          var tIdx = new Int32Array(topK);
          var tW = new Float32Array(topK);
          var wSum = 0.0;
          for (var kk = 0; kk < topK; kk++) {
            var bestE = -1, bestS = -Infinity;
            for (var ec = 0; ec < nExp; ec++) {
              if (!rUsed[ec] && rScores[ec] > bestS) { bestS = rScores[ec]; bestE = ec; }
            }
            rUsed[bestE] = 1;
            tIdx[kk] = bestE;
            tW[kk] = bestS;
            wSum += bestS;
          }
          if (topK > 1 && eng.normTopkProb) {
            var invWSum = 1.0 / (wSum + 1e-20);
            for (var kn = 0; kn < topK; kn++) tW[kn] *= invWSum;
          }
          var picked = new Array(topK);
          var mBase = mt * D;
          for (var ke = 0; ke < topK; ke++) {
            var ei = tIdx[ke];
            var expLayer = layer.experts[ei];
            var eg = new Float32Array(moeInter);
            var eu = new Float32Array(moeInter);
            var eh = new Float32Array(moeInter);
            eng.matvec(eg, xt, expLayer.wGate);
            eng.matvec(eu, xt, expLayer.wUp);
            for (var ej = 0; ej < moeInter; ej++) eh[ej] = silu(eg[ej]) * eu[ej];
            eng.matvec(expOutTmp, eh, expLayer.wDown);
            var wt = tW[ke];
            for (var eo = 0; eo < D; eo++) moeSum[mBase + eo] += wt * expOutTmp[eo];
            picked[ke] = {
              idx: ei,
              w: wt,
              gPre: eg,
              uPre: eu,
              hAct: eh,
              out: new Float32Array(expOutTmp)
            };
          }
          moeTokens[mt] = {
            scores: new Float32Array(rScores),
            wSum: wSum,
            picked: picked
          };
        }
        for (var im2 = 0; im2 < T * D; im2++) xCur[im2] += moeSum[im2];
        rec.moeTokens = moeTokens;
      }

      layerCache[l] = rec;
    }

    // ---- Optional topAdapter (fast mode) ----
    var xPreTop = null;
    var topU = null;
    var topA = null;
    if (ad.topAdapter) {
      var ta = ad.topAdapter;
      var tR = ta.r;
      xPreTop = new Float32Array(xCur);
      topU = new Float32Array(T * tR);
      topA = new Float32Array(T * tR);
      for (var tt = 0; tt < T; tt++) {
        var txOff = tt * D;
        var thOff = tt * tR;
        for (var tk = 0; tk < tR; tk++) {
          var aOffT = tk * D;
          var uVal = 0.0;
          for (var tj = 0; tj < D; tj++) uVal += ta.A[aOffT + tj] * xPreTop[txOff + tj];
          topU[thOff + tk] = uVal;
          topA[thOff + tk] = silu(uVal);
        }
        for (var ti = 0; ti < D; ti++) {
          var bOffT = ti * tR;
          var sVal = 0.0;
          for (var tm = 0; tm < tR; tm++) sVal += ta.B[bOffT + tm] * topA[thOff + tm];
          xCur[txOff + ti] += sVal;
        }
      }
    }

    // ---- Final RMSNorm ----
    var xPreNorm = new Float32Array(xCur);
    var invFinalNorm = new Float32Array(T);
    var xbFinal = new Float32Array(T * D);
    rmsNormFwdBatch(xbFinal, xPreNorm, invFinalNorm, T, D, eng.finalNorm.data, ad.deltaFinalNorm, eps);

    // ---- LM Head ONLY on active reply positions ----
    var activePos = [];
    for (var tp = 0; tp < T; tp++) {
      if (targets[tp] >= 0) activePos.push(tp);
    }
    var A_N = activePos.length;
    var xActive = new Float32Array(A_N * D);
    for (var ai = 0; ai < A_N; ai++) {
      var posA = activePos[ai];
      xActive.set(xbFinal.subarray(posA * D, (posA + 1) * D), ai * D);
    }
    var logitsActive = new Float32Array(A_N * V);
    eng.matmulBatch(logitsActive, xActive, A_N, eng.lmHead);
    var hLm = null;
    if (ad.lmHead) {
      hLm = new Float32Array(A_N * r);
      loraFwdBatch(logitsActive, xActive, A_N, ad.lmHead, hLm);
    }

    // ---- Cross-Entropy Loss & dLogits ----
    var lossSum = 0.0;
    var dLogits = new Float32Array(A_N * V);
    var invN = lossScale / activeCount;
    for (var al = 0; al < A_N; al++) {
      var lOff = al * V;
      var tgt = targets[activePos[al]];
      var maxL = -Infinity;
      for (var v1 = 0; v1 < V; v1++) if (logitsActive[lOff + v1] > maxL) maxL = logitsActive[lOff + v1];
      var expS = 0.0;
      for (var v2 = 0; v2 < V; v2++) {
        var evL = Math.exp(logitsActive[lOff + v2] - maxL);
        dLogits[lOff + v2] = evL;
        expS += evL;
      }
      var invES = 1.0 / expS;
      var pTgt = Math.max(1e-12, dLogits[lOff + tgt] * invES);
      lossSum += -Math.log(pTgt);
      for (var v3 = 0; v3 < V; v3++) {
        dLogits[lOff + v3] = (dLogits[lOff + v3] * invES - (v3 === tgt ? 1.0 : 0.0)) * invN;
      }
    }
    var meanLoss = lossSum / activeCount;

    // ---- BACKWARD: LM Head ----
    var dXActive = new Float32Array(A_N * D);
    eng.matmulBatchT(dXActive, dLogits, A_N, eng.lmHead);
    if (ad.lmHead) {
      loraBwdBatch(dXActive, dLogits, xActive, hLm, A_N, ad.lmHead);
    }

    var dXbFinal = new Float32Array(T * D);
    for (var ab = 0; ab < A_N; ab++) {
      var posB = activePos[ab];
      dXbFinal.set(dXActive.subarray(ab * D, (ab + 1) * D), posB * D);
    }

    // ---- BACKWARD: Final RMSNorm ----
    var dX = new Float32Array(T * D);
    rmsNormBwdBatch(
      dX, dXbFinal, xPreNorm, invFinalNorm, T, D,
      eng.finalNorm.data, ad.deltaFinalNorm, ad.gDeltaFinalNorm
    );

    // ---- BACKWARD: topAdapter (fast mode) ----
    if (ad.topAdapter) {
      var taB = ad.topAdapter;
      var tRB = taB.r;
      var duTop = new Float32Array(tRB);
      for (var tb = 0; tb < T; tb++) {
        var txO = tb * D;
        var thO = tb * tRB;
        for (var tkb = 0; tkb < tRB; tkb++) {
          var da = 0.0;
          var actVal = topA[thO + tkb];
          for (var tib = 0; tib < D; tib++) {
            var dyi = dX[txO + tib];
            taB.gB[tib * tRB + tkb] += dyi * actVal;
            da += dyi * taB.B[tib * tRB + tkb];
          }
          var uV = topU[thO + tkb];
          var sg = 1.0 / (1.0 + Math.exp(-uV));
          duTop[tkb] = da * sg * (1.0 + uV * (1.0 - sg));
        }
        for (var tk2 = 0; tk2 < tRB; tk2++) {
          var duk = duTop[tk2];
          var aOffB = tk2 * D;
          for (var tj2 = 0; tj2 < D; tj2++) {
            taB.gA[aOffB + tj2] += duk * xPreTop[txO + tj2];
            dX[txO + tj2] += duk * taB.A[aOffB + tj2];
          }
        }
      }
    }

    // ---- BACKWARD: Layers L-1 .. startL ----
    for (var lb = L - 1; lb >= startL; lb--) {
      var lay = eng.layers[lb];
      var lLo = ad.layers[lb];
      var rc = layerCache[lb];
      var isBottomTrainLayer = (lb === startL && startL > 0);
      var dXb2 = new Float32Array(T * D);

      if (!eng.useMoe) {
        var dHAct = new Float32Array(T * inter);
        eng.matmulBatchT(dHAct, dX, T, lay.wDown);
        if (lLo && lLo.wDown) {
          loraBwdBatch(dHAct, dX, rc.hAct, rc.hWd, T, lLo.wDown);
        }
        var dGPre = new Float32Array(T * inter);
        var dUPre = new Float32Array(T * inter);
        for (var jm = 0; jm < T * inter; jm++) {
          var gV = rc.gPre[jm];
          var uV2 = rc.uPre[jm];
          var sigG = 1.0 / (1.0 + Math.exp(-gV));
          var dhv = dHAct[jm];
          dGPre[jm] = dhv * uV2 * sigG * (1.0 + gV * (1.0 - sigG));
          dUPre[jm] = dhv * gV * sigG;
        }
        var dTmpU = new Float32Array(T * D);
        eng.matmulBatchT(dXb2, dGPre, T, lay.wGate);
        eng.matmulBatchT(dTmpU, dUPre, T, lay.wUp);
        for (var jb = 0; jb < T * D; jb++) dXb2[jb] += dTmpU[jb];
        if (lLo && lLo.wGate) {
          loraBwdBatch(dXb2, dGPre, rc.xb2, rc.hWg, T, lLo.wGate);
          loraBwdBatch(dXb2, dUPre, rc.xb2, rc.hWu, T, lLo.wUp);
        }
      } else {
        // Shared expert 0 backward
        if (eng.nSharedExperts > 0 && rc.shRec) {
          var shE = lay.sharedExperts[0];
          var shL = lLo && lLo.shared0 ? lLo.shared0 : null;
          var shR = rc.shRec;
          var dShH = new Float32Array(T * moeInter);
          eng.matmulBatchT(dShH, dX, T, shE.wDown);
          if (shL) loraBwdBatch(dShH, dX, shR.hAct, shR.hWd, T, shL.wDown);
          var dShG = new Float32Array(T * moeInter);
          var dShU = new Float32Array(T * moeInter);
          for (var sm2 = 0; sm2 < T * moeInter; sm2++) {
            var sgv = shR.gPre[sm2];
            var suv = shR.uPre[sm2];
            var ssig = 1.0 / (1.0 + Math.exp(-sgv));
            var dshv = dShH[sm2];
            dShG[sm2] = dshv * suv * ssig * (1.0 + sgv * (1.0 - ssig));
            dShU[sm2] = dshv * sgv * ssig;
          }
          var dShTmpU = new Float32Array(T * D);
          eng.matmulBatchT(dXb2, dShG, T, shE.wGate);
          eng.matmulBatchT(dShTmpU, dShU, T, shE.wUp);
          for (var jsb = 0; jsb < T * D; jsb++) dXb2[jsb] += dShTmpU[jsb];
          if (shL) {
            loraBwdBatch(dXb2, dShG, rc.xb2, shR.hWg, T, shL.wGate);
            loraBwdBatch(dXb2, dShU, rc.xb2, shR.hWu, T, shL.wUp);
          }
        }

        // Routed experts + router backward
        var nExpB = eng.nRoutedExperts;
        var topKB = eng.numExpertsPerTok;
        var dR_w = lLo && lLo.deltaRouter ? lLo.deltaRouter : null;
        var gDR_w = lLo && lLo.gDeltaRouter ? lLo.gDeltaRouter : null;
        var dExpOut = new Float32Array(D);
        var dEh = new Float32Array(moeInter);
        var dEg = new Float32Array(moeInter);
        var dEu = new Float32Array(moeInter);
        var dXtTmp = new Float32Array(D);
        var dScores = new Float32Array(nExpB);
        var dRLogits = new Float32Array(nExpB);

        for (var mb = 0; mb < T; mb++) {
          var mtRec = rc.moeTokens[mb];
          var dOutTok = dX.subarray(mb * D, (mb + 1) * D);
          var xTok = rc.xb2.subarray(mb * D, (mb + 1) * D);
          var dXb2Tok = dXb2.subarray(mb * D, (mb + 1) * D);
          var dwArr = new Float32Array(topKB);
          var sumWDw = 0.0;

          for (var kb = 0; kb < topKB; kb++) {
            var pk = mtRec.picked[kb];
            var dotDE = 0.0;
            for (var ed = 0; ed < D; ed++) {
              dotDE += dOutTok[ed] * pk.out[ed];
              dExpOut[ed] = pk.w * dOutTok[ed];
            }
            dwArr[kb] = dotDE;
            sumWDw += pk.w * dotDE;

            var exL = lay.experts[pk.idx];
            eng.matvecT(dEh, dExpOut, exL.wDown);
            for (var ejb = 0; ejb < moeInter; ejb++) {
              var egv = pk.gPre[ejb];
              var euv = pk.uPre[ejb];
              var esig = 1.0 / (1.0 + Math.exp(-egv));
              var dehv = dEh[ejb];
              dEg[ejb] = dehv * euv * esig * (1.0 + egv * (1.0 - esig));
              dEu[ejb] = dehv * egv * esig;
            }
            eng.matvecT(dXtTmp, dEg, exL.wGate);
            for (var jx = 0; jx < D; jx++) dXb2Tok[jx] += dXtTmp[jx];
            eng.matvecT(dXtTmp, dEu, exL.wUp);
            for (var jx2 = 0; jx2 < D; jx2++) dXb2Tok[jx2] += dXtTmp[jx2];
          }

          dScores.fill(0);
          var invWS = 1.0 / (mtRec.wSum + 1e-20);
          for (var kr = 0; kr < topKB; kr++) {
            var eIdxR = mtRec.picked[kr].idx;
            if (topKB > 1 && eng.normTopkProb) {
              dScores[eIdxR] += (dwArr[kr] - sumWDw) * invWS;
            } else {
              dScores[eIdxR] += dwArr[kr];
            }
          }

          if (eng.scoringFunc === 'softmax') {
            var dotSP = 0.0;
            for (var er = 0; er < nExpB; er++) dotSP += mtRec.scores[er] * dScores[er];
            for (var er2 = 0; er2 < nExpB; er2++) {
              dRLogits[er2] = mtRec.scores[er2] * (dScores[er2] - dotSP);
            }
          } else {
            for (var er3 = 0; er3 < nExpB; er3++) {
              var scV = mtRec.scores[er3];
              dRLogits[er3] = dScores[er3] * scV * (1.0 - scV);
            }
          }

          if (gDR_w) {
            for (var er4 = 0; er4 < nExpB; er4++) {
              var drl = dRLogits[er4];
              var grOff = er4 * D;
              for (var gc = 0; gc < D; gc++) gDR_w[grOff + gc] += drl * xTok[gc];
            }
          }
          eng.matvecT(dXtTmp, dRLogits, lay.moeGate);
          for (var jxr = 0; jxr < D; jxr++) dXb2Tok[jxr] += dXtTmp[jxr];
          if (dR_w) {
            for (var er5 = 0; er5 < nExpB; er5++) {
              var drl2 = dRLogits[er5];
              var drOff2 = er5 * D;
              for (var gc2 = 0; gc2 < D; gc2++) dXb2Tok[gc2] += drl2 * dR_w[drOff2 + gc2];
            }
          }
        }
      }

      // Post-attention RMSNorm backward + residual into dX
      var dXPost = new Float32Array(T * D);
      rmsNormBwdBatch(dXPost, dXb2, rc.xMid, rc.invNorm2, T, D, lay.postNorm.data, null, null);
      for (var jr = 0; jr < T * D; jr++) dX[jr] += dXPost[jr];

      // Wo backward
      var dQOut = new Float32Array(T * qDim);
      eng.matmulBatchT(dQOut, dX, T, lay.wo);
      if (lLo && lLo.wo) {
        loraBwdBatch(dQOut, dX, rc.qOut, rc.hWo, T, lLo.wo);
      }

      // Causal GQA Attention backward
      var dQ = new Float32Array(T * qDim);
      var dK = new Float32Array(T * kvDim);
      var dV = new Float32Array(T * kvDim);
      var dAttRow = new Float32Array(T);
      for (var hb = 0; hb < numHeads; hb++) {
        var kvHB = Math.floor(hb / kvMul);
        var qhOff = hb * headDim;
        var kvhOff = kvHB * headDim;
        var ahOffB = hb * T * T;
        for (var tb2 = 0; tb2 < T; tb2++) {
          var qtb = tb2 * qDim + qhOff;
          var aRowB = ahOffB + tb2 * T;
          var dotAP = 0.0;
          for (var sb = 0; sb <= tb2; sb++) {
            var aVal = rc.attWeights[aRowB + sb];
            var vsb = sb * kvDim + kvhOff;
            var dA = 0.0;
            for (var db = 0; db < headDim; db++) {
              var dqov = dQOut[qtb + db];
              dV[vsb + db] += aVal * dqov;
              dA += dqov * rc.V[vsb + db];
            }
            dAttRow[sb] = dA;
            dotAP += aVal * dA;
          }
          for (var sb2 = 0; sb2 <= tb2; sb2++) {
            var aVal2 = rc.attWeights[aRowB + sb2];
            var dS = aVal2 * (dAttRow[sb2] - dotAP) * invSqrtHd;
            var ksb = sb2 * kvDim + kvhOff;
            for (var db2 = 0; db2 < headDim; db2++) {
              dQ[qtb + db2] += dS * rc.K[ksb + db2];
              dK[ksb + db2] += dS * rc.Q[qtb + db2];
            }
          }
        }
      }

      // Inverse Half-Split RoPE
      applyRopeBatch(dQ, T, numHeads, headDim, eng.ropeCos, eng.ropeSin, true);
      applyRopeBatch(dK, T, numKvHeads, headDim, eng.ropeCos, eng.ropeSin, true);

      // Q, K, V backward (skip base matmulT + inputNorm on lowest trainable layer when frozen prefix exists)
      if (isBottomTrainLayer) {
        if (lLo) {
          loraBwdBatch(null, dQ, rc.xb1, rc.hWq, T, lLo.wq);
          loraBwdBatch(null, dK, rc.xb1, rc.hWk, T, lLo.wk);
          loraBwdBatch(null, dV, rc.xb1, rc.hWv, T, lLo.wv);
        }
      } else {
        var dXb1 = new Float32Array(T * D);
        var dXbTmp = new Float32Array(T * D);
        eng.matmulBatchT(dXb1, dQ, T, lay.wq);
        eng.matmulBatchT(dXbTmp, dK, T, lay.wk);
        for (var jq = 0; jq < T * D; jq++) dXb1[jq] += dXbTmp[jq];
        eng.matmulBatchT(dXbTmp, dV, T, lay.wv);
        for (var jq2 = 0; jq2 < T * D; jq2++) dXb1[jq2] += dXbTmp[jq2];
        if (lLo) {
          loraBwdBatch(dXb1, dQ, rc.xb1, rc.hWq, T, lLo.wq);
          loraBwdBatch(dXb1, dK, rc.xb1, rc.hWk, T, lLo.wk);
          loraBwdBatch(dXb1, dV, rc.xb1, rc.hWv, T, lLo.wv);
        }
        var dXIn = new Float32Array(T * D);
        rmsNormBwdBatch(dXIn, dXb1, rc.xIn, rc.invNorm1, T, D, lay.inputNorm.data, null, null);
        for (var jn = 0; jn < T * D; jn++) dX[jn] += dXIn[jn];
      }

      layerCache[lb] = null; // free activations immediately
    }

    return meanLoss;
  };

  MiniMindTrainer.prototype.applyAdamWStep = function (lr) {
    var params = this.adapter.params;
    var gradNormSq = 0.0;
    for (var i = 0; i < params.length; i++) {
      var g = params[i].grad;
      for (var j = 0; j < g.length; j++) {
        gradNormSq += g[j] * g[j];
      }
    }
    var gradNorm = Math.sqrt(gradNormSq);
    var clip = (this.maxGradNorm > 0 && gradNorm > this.maxGradNorm)
      ? (this.maxGradNorm / (gradNorm + 1e-12))
      : 1.0;

    var t = this.stepIdx + 1;
    var b1 = this.beta1;
    var b2 = this.beta2;
    var eps = this.eps;
    var wd = this.weightDecay;
    var bc1 = 1.0 - Math.pow(b1, t);
    var bc2 = 1.0 - Math.pow(b2, t);
    var stepSize = lr / bc1;
    var invSqrtBc2 = 1.0 / Math.sqrt(bc2);

    for (var p = 0; p < params.length; p++) {
      var param = params[p];
      var w = param.data;
      var gr = param.grad;
      var m = param.m;
      var v = param.v;
      var isNorm = param.name === 'deltaFinalNorm';
      var wdDecay = (wd > 0 && !isNorm) ? (1.0 - lr * wd) : 1.0;
      for (var k = 0; k < w.length; k++) {
        var gv = gr[k] * clip;
        var mk = b1 * m[k] + (1.0 - b1) * gv;
        var vk = b2 * v[k] + (1.0 - b2) * gv * gv;
        m[k] = mk;
        v[k] = vk;
        w[k] = w[k] * wdDecay - stepSize * (mk / (Math.sqrt(vk) * invSqrtBc2 + eps));
      }
    }
    return gradNorm;
  };

  MiniMindTrainer.prototype.trainOneStep = function () {
    if (this.finished) return { done: true };
    if (!this.prepDone) {
      throw new Error('请先完成 Phase 1 特征缓存');
    }

    if (this.orderPos >= this.sampleOrder.length) {
      this._shuffleUserOrder();
    }
    var userSample = this.userSamples[this.sampleOrder[this.orderPos++]];
    var lr = this.getLearningRate(this.stepIdx);

    this.adapter.zeroGrad();
    var userLoss = this.forwardBackwardSample(userSample, 1.0);
    var anchorLoss = null;
    var totalLoss = userLoss;

    if (this.anchorSamples.length > 0 && this.anchorWeight > 0) {
      var aSample = this.anchorSamples[this.anchorCursor % this.anchorSamples.length];
      this.anchorCursor++;
      anchorLoss = this.forwardBackwardSample(aSample, this.anchorWeight);
      totalLoss = (userLoss + this.anchorWeight * anchorLoss) / (1.0 + this.anchorWeight);
    }

    var gradNorm = this.applyAdamWStep(lr);
    this.stepIdx++;
    this.epochUserLossSum += userLoss;
    this.epochUserCount++;

    var curEpoch = Math.floor((this.stepIdx - 1) / this.userSamples.length) + 1;
    var epochAvg = null;
    if (this.epochUserCount >= this.userSamples.length) {
      epochAvg = this.epochUserLossSum / this.epochUserCount;
      this.epochUserLossSum = 0;
      this.epochUserCount = 0;
      this.epochIdx = curEpoch;
      if (this.earlyStopLoss > 0 && epochAvg < this.earlyStopLoss && curEpoch >= 3) {
        this.lowLossEpochs++;
        if (this.lowLossEpochs >= 2) {
          this.earlyStopped = true;
          this.finished = true;
        }
      } else {
        this.lowLossEpochs = 0;
      }
    }

    if (this.stepIdx >= this.totalSteps) {
      this.finished = true;
    }

    var entry = {
      step: this.stepIdx,
      totalSteps: this.totalSteps,
      epoch: curEpoch,
      totalEpochs: this.epochs,
      loss: totalLoss,
      userLoss: userLoss,
      anchorLoss: anchorLoss,
      epochAvgLoss: epochAvg,
      gradNorm: gradNorm,
      lr: lr,
      earlyStopped: this.earlyStopped,
      done: this.finished
    };
    this.lossHistory.push({ step: this.stepIdx, loss: userLoss, epoch: curEpoch });
    return entry;
  };

  MiniMindTrainer.prototype.releaseCaches = function () {
    for (var i = 0; i < this.allSamples.length; i++) {
      this.allSamples[i].cachedH = null;
    }
    this.adapter.stripOptimizer();
  };

  var api = {
    ANCHOR_SAMPLES: ANCHOR_SAMPLES,
    LoRAAdapter: LoRAAdapter,
    MiniMindTrainer: MiniMindTrainer,
    float32ToFp16: float32ToFp16,
    serializeMM2Lora: serializeMM2Lora,
    deserializeMM2Lora: deserializeMM2Lora,
    estimateAdapterBytes: estimateAdapterBytes,
    buildTrainingSample: buildTrainingSample,
    defaultBalancedK: defaultBalancedK
  };

  if (root) {
    root.MiniMindTrainer = MiniMindTrainer;
    root.LoRAAdapter = LoRAAdapter;
    root.MiniMindLoraIO = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this));
