/* MiniMind2 Micro Local Knowledge Retrieval (Micro-RAG)
 * Zero-dependency pure JS Chinese bigram + ASCII token BM25 retriever with
 * strict relevance gating (zero pollution on unrelated everyday chat prompts),
 * compact prompt augmentation, and deterministic Chinese knowledge-to-QA expansion.
 * No ESM import/export; UMD-style global + CommonJS export.
 */
(function (root) {
  'use strict';

  var STOP_CHARS = new Set([
    '的', '了', '是', '在', '我', '你', '他', '她', '它', '们',
    '这', '那', '吗', '呢', '啊', '吧', '呀', '哦', '嗯', '嘛',
    '什', '么', '怎', '样', '为', '何', '请', '帮', '一', '下',
    '有', '和', '与', '就', '都', '也', '很', '把', '被', '给',
    '说', '问', '答', '能', '会', '可', '以', '对', '到', '从',
    '个', '种', '件', '条', '些', '哪', '谁', '多', '少', '几',
    '不', '没', '别', '要', '想', '去', '来', '用', '做', '看',
    '得', '地', '着', '过', '并', '或', '而', '但', '却', '只'
  ]);

  var STOP_WORDS = new Set([
    'the', 'is', 'are', 'was', 'were', 'a', 'an', 'of', 'to', 'in', 'on', 'for', 'and', 'or',
    'what', 'how', 'why', 'when', 'where', 'who', 'can', 'could', 'please', 'tell', 'me',
    '关于', '一下', '如何', '什么', '怎么', '请问', '帮我', '介绍', '解释', '告诉', '可以', '是不是', '有什么'
  ]);

  var CJK_RUN_RE = /[\u4e00-\u9fff]+/g;
  var ALNUM_RE = /[a-z0-9_+#.-]+/gi;

  function normalizeText(text) {
    return String(text || '').toLowerCase().trim();
  }

  /**
   * Tokenize text into weighted terms:
   *  - ASCII/numeric tokens (kind: 'en', weight: 1.5)
   *  - CJK unigrams excluding stopwords (kind: 'uni', weight: 1.0)
   *  - CJK bigrams (kind: 'bi', weight: 2.2)
   * Returns { counts: Map<string, number>, weights: Map<string, number>, kinds: Map<string, string>, len: number }
   */
  function tokenize(text) {
    var norm = normalizeText(text);
    var counts = new Map();
    var weights = new Map();
    var kinds = new Map();
    var totalLen = 0;

    function addTerm(key, kind, w) {
      counts.set(key, (counts.get(key) || 0) + 1);
      if (!weights.has(key)) {
        weights.set(key, w);
        kinds.set(key, kind);
      }
      totalLen += 1;
    }

    // 1. ASCII / alphanumeric tokens
    var alnumMatches = norm.match(ALNUM_RE);
    if (alnumMatches) {
      for (var i = 0; i < alnumMatches.length; i++) {
        var tok = alnumMatches[i].replace(/^[._-]+|[._-]+$/g, '');
        if (!tok || STOP_WORDS.has(tok)) continue;
        if (tok.length === 1 && !/[0-9a-z]/.test(tok)) continue;
        addTerm('e:' + tok, 'en', 1.5);
      }
    }

    // 2. CJK runs -> filtered unigrams + all meaningful adjacent bigrams
    var cjkMatches = norm.match(CJK_RUN_RE);
    if (cjkMatches) {
      for (var r = 0; r < cjkMatches.length; r++) {
        var run = cjkMatches[r];
        for (var c = 0; c < run.length; c++) {
          var ch = run.charAt(c);
          if (!STOP_CHARS.has(ch)) {
            addTerm('u:' + ch, 'uni', 1.0);
          }
          if (c + 1 < run.length) {
            var bi = run.slice(c, c + 2);
            if (STOP_WORDS.has(bi)) continue;
            var s0 = STOP_CHARS.has(bi.charAt(0));
            var s1 = STOP_CHARS.has(bi.charAt(1));
            if (s0 && s1) continue;
            // Slightly downweight bigrams where one char is a stopword
            addTerm('b:' + bi, 'bi', (s0 || s1) ? 1.4 : 2.2);
          }
        }
      }
    }

    return {
      counts: counts,
      weights: weights,
      kinds: kinds,
      len: totalLen
    };
  }

  function formatEntrySnippet(entry) {
    if (!entry) return '';
    var q = typeof entry.q === 'string' ? entry.q.trim() : '';
    var a = typeof entry.a === 'string' ? entry.a.trim() : '';
    var text = typeof entry.text === 'string' ? entry.text.trim() : '';
    if (text) return text;
    if (q && a) return q + ' -> ' + a;
    return a || q;
  }

  function entryFullText(entry) {
    if (!entry) return '';
    var parts = [];
    if (entry.q) parts.push(entry.q);
    if (entry.a) parts.push(entry.a);
    if (entry.text) parts.push(entry.text);
    return parts.join(' ');
  }

  /**
   * Retrieve most relevant knowledge entries using smoothed BM25 + bigram precision gating.
   */
  function retrieve(query, entries, options) {
    if (!query || !Array.isArray(entries) || entries.length === 0) return [];
    var opts = options || {};
    var topK = opts.topK !== undefined ? opts.topK : 3;
    var minScore = opts.minScore !== undefined ? opts.minScore : 0.45;
    var maxChars = opts.maxChars !== undefined ? opts.maxChars : 340;

    var qTok = tokenize(query);
    if (qTok.counts.size === 0) return [];

    var active = [];
    for (var i = 0; i < entries.length; i++) {
      var e = entries[i];
      if (!e || e.enabled === false) continue;
      var full = entryFullText(e).trim();
      if (!full) continue;
      var snippet = formatEntrySnippet(e);
      if (!snippet) continue;
      var dTok = tokenize(full);
      var qFieldTok = e.q ? tokenize(e.q) : null;
      active.push({ entry: e, snippet: snippet, tok: dTok, qTok: qFieldTok });
    }
    if (active.length === 0) return [];

    var N = active.length;
    var avgLen = 0;
    for (var j = 0; j < N; j++) avgLen += Math.max(1, active[j].tok.len);
    avgLen /= N;

    // Document frequency for query terms
    var df = new Map();
    qTok.counts.forEach(function (_v, term) {
      var c = 0;
      for (var d = 0; d < N; d++) {
        if (active[d].tok.counts.has(term)) c++;
      }
      df.set(term, c);
    });

    var k1 = 1.5;
    var b = 0.6;
    var scored = [];

    for (var di = 0; di < N; di++) {
      var doc = active[di];
      var dLen = Math.max(1, doc.tok.len);
      var score = 0;
      var hitEn = 0;
      var hitBi = 0;
      var hitStrongBi = 0;
      var hitUni = 0;
      var qBoost = 0;

      qTok.counts.forEach(function (_qCount, term) {
        var tf = doc.tok.counts.get(term) || 0;
        if (tf === 0) return;

        var kind = qTok.kinds.get(term);
        var w = qTok.weights.get(term) || 1.0;
        var docFreq = df.get(term) || 0;
        // Smoothed BM25 IDF (stays positive even when N is small, e.g. 5-15 entries)
        var idf = Math.log(1.0 + (N - docFreq + 0.5) / (docFreq + 0.5));
        var tfNorm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dLen / avgLen)));
        score += idf * tfNorm * w;

        if (kind === 'en') {
          hitEn += 1;
        } else if (kind === 'bi') {
          hitBi += 1;
          if (w >= 2.0) hitStrongBi += 1;
          score += 0.25; // exact bigram bonus
        } else if (kind === 'uni') {
          hitUni += 1;
        }

        if (doc.qTok && doc.qTok.counts.has(term)) {
          qBoost += (kind === 'bi' || kind === 'en') ? 0.35 : 0.1;
        }
      });

      score += qBoost;

      // Strict relevance gate: prevent noisy single common-character matches
      var passedGate =
        hitStrongBi >= 1 ||
        hitEn >= 1 ||
        (hitBi >= 1 && hitUni >= 2) ||
        hitUni >= 3;

      if (passedGate && score >= minScore) {
        scored.push({
          entry: doc.entry,
          score: score,
          snippet: doc.snippet
        });
      }
    }

    scored.sort(function (a, b) {
      return b.score - a.score;
    });

    var hits = [];
    var usedChars = 0;
    for (var s = 0; s < scored.length && hits.length < topK; s++) {
      var item = scored[s];
      var snip = item.snippet;
      if (hits.length === 0 && snip.length > maxChars) {
        snip = snip.slice(0, maxChars - 1) + '…';
      } else if (usedChars + snip.length > maxChars) {
        continue;
      }
      hits.push({
        entry: item.entry,
        score: item.score,
        snippet: snip
      });
      usedChars += snip.length;
    }

    return hits;
  }

  /**
   * Append concise reference knowledge block to system prompt when hits exist.
   */
  function augmentSystemPrompt(baseSystemPrompt, hits) {
    var base = typeof baseSystemPrompt === 'string' ? baseSystemPrompt.trim() : '';
    if (!Array.isArray(hits) || hits.length === 0) {
      return base;
    }
    var lines = hits.map(function (h, idx) {
      return (idx + 1) + '. ' + h.snippet;
    });
    var block =
      '以下是与当前问题相关的参考知识，请结合这些事实自然、准确、灵活地回答用户问题，不要编造未提及的信息：\n' +
      lines.join('\n');
    return base ? (base + '\n\n' + block) : block;
  }

  function cleanFactSentence(raw) {
    return String(raw || '')
      .replace(/^[\s\d.、\-•*]+/, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function stripTrailingPunct(s) {
    return String(s || '').replace(/[。！？!?.；;]+$/, '').trim();
  }

  /**
   * Deterministically expand plain Chinese knowledge sentences (5-15 lines) into
   * multi-angle Q&A training pairs (definition, detail follow-up, scenario application).
   */
  function expandKnowledgeToQA(rawText) {
    var text = String(rawText || '').replace(/\r\n/g, '\n');
    var rawLines = text.split(/\n+/);
    var sentences = [];
    for (var i = 0; i < rawLines.length; i++) {
      var line = cleanFactSentence(rawLines[i]);
      if (!line) continue;
      if (line.length > 90) {
        var subs = line.split(/(?<=[。！？；])/).map(cleanFactSentence).filter(Boolean);
        for (var j = 0; j < subs.length; j++) sentences.push(subs[j]);
      } else {
        sentences.push(line);
      }
    }

    var qaPairs = [];
    var ragEntries = [];
    var seenQ = new Set();

    function pushQA(q, a, factIdx) {
      var qClean = q.trim();
      var aClean = a.trim();
      if (!qClean || !aClean || seenQ.has(qClean)) return;
      seenQ.add(qClean);
      qaPairs.push({
        id: 'qa_' + factIdx + '_' + qaPairs.length,
        q: qClean,
        a: aClean,
        enabled: true,
        source: 'auto'
      });
    }

    var patterns = [
      { re: /^([^，。；：:]{1,20}?)(?:是指|指的是|是一种|是一个|属于|定义为|就是|是)(.+)$/, type: 'def' },
      { re: /^([^，。；：:]{1,20}?)(?:位于|坐落于|位于中国|地址是|总部在)(.+)$/, type: 'loc' },
      { re: /^([^，。；：:]{1,20}?)(?:成立于|发布于|发明于|创建于|始于|上线于|诞生于)(.+)$/, type: 'time' },
      { re: /^([^，。；：:]{1,20}?)(?:采用|支持|包含|具有|特点是|核心是|优势是|由|通过|使用|依赖|主打)(.+)$/, type: 'feat' },
      { re: /^如果(.+?)[，,]\s*(?:则|那么|就|需要|应该|会|可以)(.+)$/, type: 'cond' },
      { re: /^当(.+?)时[，,]\s*(.+)$/, type: 'cond' },
      { re: /^([^：:]{1,20})[：:]\s*(.+)$/, type: 'kv' }
    ];

    for (var s = 0; s < sentences.length; s++) {
      var fact = sentences[s];
      var factNoP = stripTrailingPunct(fact);
      if (factNoP.length < 4) continue;
      if (!/[。！？!?]$/.test(fact)) fact = factNoP + '。';

      ragEntries.push({
        id: 'rag_' + s,
        text: fact,
        enabled: true
      });

      var matched = false;
      for (var p = 0; p < patterns.length; p++) {
        var pat = patterns[p];
        var m = factNoP.match(pat.re);
        if (!m) continue;
        var subj = m[1].trim();
        var pred = m[2].trim();
        if (!subj || !pred) continue;
        matched = true;

        if (pat.type === 'def') {
          pushQA(subj + '是什么？', fact, s);
          pushQA('请简单介绍一下' + subj + '。', fact, s);
          pushQA('如果有人问起' + subj + '，应该怎么解释？', '简单来说，' + fact, s);
        } else if (pat.type === 'loc') {
          pushQA(subj + '在哪里？', fact, s);
          pushQA('请问' + subj + '的位置是？', fact, s);
        } else if (pat.type === 'time') {
          pushQA(subj + '是什么时候发布或创建的？', fact, s);
          pushQA('关于' + subj + '的时间信息是什么？', fact, s);
        } else if (pat.type === 'feat') {
          pushQA(subj + '有什么特点或功能？', fact, s);
          pushQA(subj + '主要采用或支持什么？', fact, s);
          pushQA('结合' + subj + '的特点，说说它的关键机制。', fact, s);
        } else if (pat.type === 'cond') {
          pushQA('如果' + subj + '，应该怎么办或会发生什么？', fact, s);
          pushQA('遇到' + subj + '的情况如何处理？', fact, s);
        } else if (pat.type === 'kv') {
          pushQA(subj + '是什么？', subj + '是' + pred + '。', s);
          pushQA('关于' + subj + '有什么具体说明？', fact, s);
        }
        break;
      }

      if (!matched) {
        var topic = factNoP.slice(0, Math.min(10, Math.max(4, factNoP.indexOf('，') > 1 ? factNoP.indexOf('，') : 8)));
        pushQA('请解释一下关于“' + topic + '”的内容。', fact, s);
        pushQA('关于' + topic + '有哪些关键事实？', fact, s);
      }
    }

    return {
      facts: sentences,
      ragEntries: ragEntries,
      qaPairs: qaPairs
    };
  }

  var api = {
    tokenize: tokenize,
    retrieve: retrieve,
    augmentSystemPrompt: augmentSystemPrompt,
    expandKnowledgeToQA: expandKnowledgeToQA,
    formatEntrySnippet: formatEntrySnippet
  };

  if (root) {
    root.MiniMindRAG = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this));
