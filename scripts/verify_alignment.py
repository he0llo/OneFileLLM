#!/usr/bin/env python3
"""
Verify exact alignment between Hugging Face (Python AutoTokenizer + LlamaForCausalLM)
and the pure JS modules (src/tokenizer.js + src/engine.js running on Node.js).

Checks:
  1. Exact 100% token ID match across Chinese, English, mixed, punctuation, newlines, emoji, and ChatML.
  2. Token-by-token streaming UTF-8 decode: ZERO U+FFFD replacement characters at every step.
  3. Final-position logits numerical alignment (cosine similarity, RMSE, max abs diff, Top-1/Top-5).
  4. Greedy continuation (16 tokens) sanity check and JS tokens/s benchmark for q8_0 (and q4_0 if provided).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NODE_DRIVER = r"""
const fs = require('fs');
const path = require('path');

const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const { MiniMindTokenizer } = require(path.resolve('src/tokenizer.js'));
const { MiniMindEngine } = require(path.resolve('src/engine.js'));

const slim = JSON.parse(fs.readFileSync(payload.tokenizerPath, 'utf8'));
const tok = new MiniMindTokenizer(slim);

const result = {
  encoded: [],
  streamChecks: [],
  models: {}
};

for (const text of payload.tokenTests) {
  result.encoded.push(tok.encode(text));
}

for (const text of payload.streamTests) {
  const ids = tok.encode(text);
  const dec = tok.createStreamDecoder({ skipSpecialTokens: false });
  const steps = [];
  let badSteps = 0;
  let joined = '';
  for (const id of ids) {
    const piece = dec.push(id);
    if (piece.includes('\uFFFD')) {
      badSteps++;
    }
    joined += piece;
    steps.push(piece);
  }
  const tail = dec.flush();
  if (tail.includes('\uFFFD')) {
    badSteps++;
  }
  joined += tail;
  result.streamChecks.push({
    text,
    ids,
    badSteps,
    exactMatch: joined === text,
    decoded: joined,
    steps
  });
}

for (const m of payload.models) {
  const buf = fs.readFileSync(m.mm2bPath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const tLoad0 = performance.now();
  const engine = new MiniMindEngine(ab, { maxContextLen: 512 });
  const loadMs = performance.now() - tLoad0;

  const promptText = tok.applyChatTemplate(payload.chatMessages, { addGenerationPrompt: true });
  const promptIds = tok.encode(promptText);

  const tPre0 = performance.now();
  let logits = null;
  for (let i = 0; i < promptIds.length; i++) {
    logits = engine.forwardToken(promptIds[i], i, i === promptIds.length - 1);
  }
  const prefillMs = performance.now() - tPre0;
  const lastLogits = Array.from(logits);
  const lastRouting = typeof engine.getLastRouting === 'function' ? engine.getLastRouting() : null;

  // Greedy continuation
  const genIds = [];
  const dec = tok.createStreamDecoder({ skipSpecialTokens: true });
  let genText = '';
  let badChars = 0;
  let pos = promptIds.length;
  let curLogits = logits;
  const tGen0 = performance.now();
  for (let step = 0; step < payload.maxGenTokens; step++) {
    const nextId = engine.sampleToken(curLogits, { temperature: 0, repetitionPenalty: 1.0 });
    genIds.push(nextId);
    if (nextId === engine.eosTokenId || nextId === engine.padTokenId) {
      break;
    }
    const piece = dec.push(nextId);
    if (piece.includes('\uFFFD')) badChars++;
    genText += piece;
    if (pos < engine.maxContextLen) {
      curLogits = engine.forwardToken(nextId, pos, true);
      pos++;
    } else {
      break;
    }
  }
  const genMs = performance.now() - tGen0;
  const tail = dec.flush();
  if (tail.includes('\uFFFD')) badChars++;
  genText += tail;

  // Additional realistic Chinese prompt checks (with repetition_penalty=1.1, greedy)
  const chatChecks = [];
  for (const userPrompt of payload.chatPrompts) {
    engine.resetCache();
    const pText = tok.applyChatTemplate([{ role: 'user', content: userPrompt }], { addGenerationPrompt: true });
    const pIds = tok.encode(pText);
    let lg = null;
    const tP0 = performance.now();
    for (let i = 0; i < pIds.length; i++) {
      lg = engine.forwardToken(pIds[i], i, i === pIds.length - 1);
    }
    const pMs = performance.now() - tP0;
    const seen = pIds.slice();
    const gIds = [];
    const sDec = tok.createStreamDecoder({ skipSpecialTokens: true });
    let gText = '';
    let bChars = 0;
    let curPos = pIds.length;
    const tG0 = performance.now();
    for (let step = 0; step < payload.chatMaxTokens; step++) {
      const nid = engine.sampleToken(lg, {
        temperature: 0,
        repetitionPenalty: 1.1,
        seenTokens: seen
      });
      gIds.push(nid);
      if (nid === engine.eosTokenId || nid === engine.padTokenId) break;
      seen.push(nid);
      const piece = sDec.push(nid);
      if (piece.includes('\uFFFD')) bChars++;
      gText += piece;
      if (curPos < engine.maxContextLen) {
        lg = engine.forwardToken(nid, curPos, true);
        curPos++;
      } else {
        break;
      }
    }
    const gMs = performance.now() - tG0;
    const tail = sDec.flush();
    if (tail.includes('\uFFFD')) bChars++;
    gText += tail;
    chatChecks.push({
      prompt: userPrompt,
      genIds: gIds,
      genText: gText,
      badChars: bChars,
      prefillMs: pMs,
      genMs: gMs,
      tokensPerSec: gIds.length > 0 && gMs > 0 ? (gIds.length / (gMs / 1000)) : 0
    });
  }

  result.models[m.label] = {
    meta: engine.getMeta(),
    loadMs,
    promptIds,
    prefillMs,
    genMs,
    genIds,
    genText,
    badChars,
    tokensPerSec: genIds.length > 0 && genMs > 0 ? (genIds.length / (genMs / 1000)) : 0,
    lastLogits,
    lastRouting,
    chatChecks
  };
}

fs.writeFileSync(payload.outPath, JSON.stringify(result), 'utf8');
"""


def verify_base122_roundtrip() -> bool:
    """Verify Python HTML-safe Base122 encoder -> Node src/worker.js decoder byte-for-byte."""
    import importlib.util

    build_html_path = Path("scripts/build_html.py").resolve()
    spec = importlib.util.spec_from_file_location("build_html_mod", str(build_html_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load scripts/build_html.py")
    build_html_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_html_mod)
    encode_base122 = build_html_mod.encode_base122
    illegal_chars = {chr(b) for b in build_html_mod.BASE122_ILLEGAL}

    rng = np.random.default_rng(42)
    cases: List[Tuple[str, bytes]] = [
        ("empty", b""),
        ("all_256_bytes", bytes(range(256))),
        ("adversarial_html", b"\x00</script></SCRIPT><script>\\\r\n&<!--\x00\x00\x0a\x0d&<\\\x00"),
        ("repeated_illegal", (b"\x00\x0a\x0d&<\\" * 37)),
        ("random_100kb", rng.integers(0, 256, size=100_000, dtype=np.uint8).tobytes()),
    ]
    for length in range(1, 22):
        cases.append((f"len_{length}", rng.integers(0, 256, size=length, dtype=np.uint8).tobytes()))

    # Multi-chunk test matching build_html.py (raw chunk size divisible by 7)
    chunk_src = rng.integers(0, 256, size=50_000, dtype=np.uint8).tobytes()
    chunk_sz = 14_000  # divisible by 7
    chunk_encoded = [encode_base122(chunk_src[i : i + chunk_sz]) for i in range(0, len(chunk_src), chunk_sz)]

    js_cases = []
    for name, raw in cases:
        enc = encode_base122(raw)
        if any(ch in illegal_chars for ch in enc) or "</script" in enc.lower():
            print(f"  [FAIL] base122 {name}: encoded string contains forbidden char or </script>")
            return False
        js_cases.append({"name": name, "encoded": enc, "expectedLen": len(raw), "expectedHex": raw.hex()})

    node_b122 = r"""
const fs = require('fs');
const path = require('path');
const { calcBase122DecodedLength, decodeBase122ChunkInto } = require(path.resolve('src/worker.js'));
const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const results = [];
for (const c of data.cases) {
  const decLen = calcBase122DecodedLength(c.encoded);
  const buf = new Uint8Array(decLen);
  const wrote = decodeBase122ChunkInto(c.encoded, buf, 0);
  const hex = Buffer.from(buf.subarray(0, wrote)).toString('hex');
  results.push({
    name: c.name,
    ok: decLen === c.expectedLen && wrote === c.expectedLen && hex === c.expectedHex,
    decLen,
    wrote,
    expectedLen: c.expectedLen
  });
}
const mc = data.multiChunk;
const mcBuf = new Uint8Array(mc.expectedLen);
let pos = 0;
for (const part of mc.chunks) {
  const pLen = calcBase122DecodedLength(part);
  pos = decodeBase122ChunkInto(part, mcBuf, pos);
}
const mcHex = Buffer.from(mcBuf.subarray(0, pos)).toString('hex');
results.push({
  name: 'multi_chunk_50kb',
  ok: pos === mc.expectedLen && mcHex === mc.expectedHex,
  decLen: pos,
  wrote: pos,
  expectedLen: mc.expectedLen
});
fs.writeFileSync(data.outPath, JSON.stringify(results), 'utf8');
"""
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "b122.js"
        inp = Path(tmp) / "in.json"
        outp = Path(tmp) / "out.json"
        drv.write_text(node_b122, encoding="utf-8")
        inp.write_text(
            json.dumps(
                {
                    "cases": js_cases,
                    "multiChunk": {
                        "chunks": chunk_encoded,
                        "expectedLen": len(chunk_src),
                        "expectedHex": chunk_src.hex(),
                    },
                    "outPath": str(outp.resolve()),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(["node", str(drv), str(inp)], capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            print("  [FAIL] base122 node runner error:", proc.stderr, file=sys.stderr)
            return False
        res = json.loads(outp.read_text(encoding="utf-8"))

    all_ok = all(r["ok"] for r in res)
    print(f"  [{'PASS' if all_ok else 'FAIL'}] {len(res)} cases (incl. 0x00, </script>, \\, &, \\r\\n, 100KB random, multi-chunk 50KB)")
    for r in res:
        if not r["ok"]:
            print(f"    [FAIL] {r}")
    return all_ok


def capture_moe_routing(model, input_ids_t: torch.Tensor):
    """Capture last-position (topk_idx, topk_weight) for each MoE layer via forward hooks."""
    captured: Dict[int, Dict[str, Any]] = {}
    hooks = []
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        return None, None
    for li, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        if gate is None:
            continue

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple) and len(out) >= 2:
                    t_idx, t_w = out[0], out[1]
                    idxs = t_idx[-1].detach().cpu().tolist()
                    ws = t_w[-1].detach().float().cpu().tolist()
                    pairs = sorted(zip(idxs, ws), key=lambda p: p[0])
                    captured[layer_idx] = {
                        "indices": [int(p[0]) for p in pairs],
                        "weights": [float(p[1]) for p in pairs],
                    }

            return _hook

        hooks.append(gate.register_forward_hook(_make_hook(li)))

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids_t)
    finally:
        for h in hooks:
            h.remove()

    routing = [captured[i] for i in sorted(captured.keys())] if captured else None
    return out, routing


def compare_routing(py_routing: List[Dict[str, Any]], js_routing: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    """Return (exact_layer_matches, total_layers, max_weight_diff_on_matched)."""
    exact = 0
    max_w_diff = 0.0
    total = min(len(py_routing), len(js_routing))
    for i in range(total):
        py_pairs = sorted(zip(py_routing[i]["indices"], py_routing[i]["weights"]), key=lambda p: p[0])
        js_pairs = sorted(zip(js_routing[i]["indices"], js_routing[i]["weights"]), key=lambda p: p[0])
        if [p[0] for p in py_pairs] == [p[0] for p in js_pairs]:
            exact += 1
            for (_, pw), (_, jw) in zip(py_pairs, js_pairs):
                max_w_diff = max(max_w_diff, abs(pw - jw))
    return exact, total, max_w_diff


def load_hf_model_fp32(model_dir: Path):
    """Load HF model in FP32; supports both safetensors and pytorch_model.bin via weights_only=True."""
    if (model_dir / "model.safetensors").is_file() or not (model_dir / "pytorch_model.bin").is_file():
        m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32, trust_remote_code=True)
        m.eval()
        return m

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = torch.load(str(model_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    m.load_state_dict(sd, strict=False)
    m = m.float()
    m.eval()
    return m


def load_dequantized_mm2b_into_model(base_dir: Path, mm2b_path: Path):
    """Reconstruct a PyTorch model using the exact dequantized weights stored in .mm2b."""
    import struct
    from transformers import AutoConfig

    raw = mm2b_path.read_bytes()
    ver, hlen, _ = struct.unpack("<III", raw[4:16])
    if ver != 1:
        raise ValueError(f"Unsupported .mm2b version: {ver}")
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    ps = (16 + hlen + 3) & ~3

    cfg = AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True)
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    m.eval()
    sd = m.state_dict()
    for t in hdr["tensors"]:
        name = t["name"]
        if t["dtype"] == "f32":
            arr = np.frombuffer(raw, dtype="<f4", count=t["nbytes"] // 4, offset=ps + t["offset"]).copy()
            sd[name] = torch.from_numpy(arr.reshape(t["shape"]))
        elif t["dtype"] == "f16":
            arr = np.frombuffer(raw, dtype="<f2", count=t["nbytes"] // 2, offset=ps + t["offset"]).astype(np.float32)
            sd[name] = torch.from_numpy(arr.reshape(t["shape"]))
        elif t["dtype"] == "q8_0":
            rows, cols = t["shape"]
            gs = t["group_size"]
            scales = np.frombuffer(
                raw, dtype="<f2", count=t["scales_bytes"] // 2, offset=ps + t["scales_offset"]
            ).astype(np.float32)
            quants = np.frombuffer(
                raw, dtype=np.int8, count=t["data_bytes"], offset=ps + t["data_offset"]
            ).reshape(-1, gs).astype(np.float32)
            sd[name] = torch.from_numpy((quants * scales[:, None]).reshape(rows, cols))
        elif t["dtype"] == "q4_0":
            rows, cols = t["shape"]
            gs = t["group_size"]
            scales = np.frombuffer(
                raw, dtype="<f2", count=t["scales_bytes"] // 2, offset=ps + t["scales_offset"]
            ).astype(np.float32)
            packed = np.frombuffer(
                raw, dtype=np.uint8, count=t["data_bytes"], offset=ps + t["data_offset"]
            ).reshape(-1, gs // 2)
            q = np.empty((packed.shape[0], gs), dtype=np.float32)
            q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
            q[:, 1::2] = (packed >> 4).astype(np.float32) - 8.0
            sd[name] = torch.from_numpy((q * scales[:, None]).reshape(rows, cols))
    if hdr["config"].get("tie_word_embeddings"):
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    m.load_state_dict(sd)
    return m


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


VARIANT_PRESETS: Dict[str, Dict[str, str]] = {
    "26m": {
        "model_dir": "models/MiniMind2-Small",
        "mm2b": "build/model_q8_0.mm2b",
        "mm2b_q4": "build/model_q4_0.mm2b",
        "tokenizer": "build/tokenizer_slim.json",
    },
    "104m": {
        "model_dir": "models/MiniMind2",
        "mm2b": "build/104m/model_q4_0.mm2b",
        "mm2b_q4": "",
        "tokenizer": "build/104m/tokenizer_slim.json",
    },
    "moe": {
        "model_dir": "models/MiniMind2-MoE",
        "mm2b": "build/moe/model_q4_0.mm2b",
        "mm2b_q4": "",
        "tokenizer": "build/moe/tokenizer_slim.json",
    },
}


def has_repetition_loop(text: str) -> str | None:
    """Detect degenerate consecutive repeating substrings (length 3..12 repeated >= 4 times)."""
    cleaned = text.strip()
    for n in range(3, 13):
        for i in range(0, len(cleaned) - 4 * n + 1):
            sub = cleaned[i : i + n]
            if cleaned[i : i + 4 * n] == sub * 4:
                return sub
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify HF vs pure JS tokenizer and engine alignment.")
    parser.add_argument("--variant", choices=["26m", "104m", "moe"], default="104m")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--mm2b", type=str, default=None)
    parser.add_argument("--mm2b-q4", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--max-gen-tokens", type=int, default=20)
    parser.add_argument("--chat-max-tokens", type=int, default=48)
    args = parser.parse_args()

    preset = VARIANT_PRESETS[args.variant]
    model_dir = Path(args.model_dir or preset["model_dir"])
    mm2b_path = Path(args.mm2b if args.mm2b is not None else preset["mm2b"])
    mm2b_q4_str = args.mm2b_q4 if args.mm2b_q4 is not None else preset["mm2b_q4"]
    tok_path = Path(args.tokenizer or preset["tokenizer"])
    if not model_dir.is_dir():
        print(f"ERROR: model directory not found: {model_dir}", file=sys.stderr)
        return 1

    print("\n=== 0. HTML-Safe Base122 Roundtrip Check (Python -> JS) ===")
    all_b122_ok = verify_base122_roundtrip()

    print(f"\n[align] Variant: {args.variant} | Loading HF tokenizer & model from {model_dir} ...")
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    hf_model = load_hf_model_fp32(model_dir)

    chat_messages = [{"role": "user", "content": "你好，请介绍一下你自己"}]
    chat_prompts = [
        "你好，请介绍一下你自己",
        "帮我写一句早安问候",
    ]
    hf_chat_text = hf_tok.apply_chat_template(chat_messages, tokenize=False, add_generation_prompt=True)

    token_tests = [
        "你好，请介绍一下你自己",
        "帮我写一句早安问候",
        hf_chat_text,
        "I'm don't it's we'll you've they'd he're!",
        "MiniMind2是一个开源中文LLM模型！123+456=579",
        "第一行内容\n\n第二行\t带制表符\n<|im_start|>user\n你好<|im_end|>\n",
        "《红楼梦》：‘你好’——测试……（括号）",
        "你好😀🚀🎉世界",
    ]
    stream_tests = [
        "你好，请介绍一下你自己",
        "帮我写一句早安问候",
        "MiniMind2是一个开源中文LLM模型！123+456=579",
        "你好😀🚀🎉世界",
        "《红楼梦》：‘你好’——测试……（括号）",
    ]

    model_entries: List[Dict[str, str]] = []
    if mm2b_path.is_file():
        hdr_peek = json.loads(
            mm2b_path.read_bytes()[16 : 16 + __import__("struct").unpack("<I", mm2b_path.read_bytes()[8:12])[0]].decode("utf-8")
        )
        lbl = hdr_peek.get("quant_type", "q8_0")
        model_entries.append({"label": lbl, "mm2bPath": str(mm2b_path.resolve())})
    if mm2b_q4_str and Path(mm2b_q4_str).is_file():
        p_q4 = Path(mm2b_q4_str).resolve()
        if all(Path(e["mm2bPath"]).resolve() != p_q4 for e in model_entries):
            model_entries.append({"label": "q4_0", "mm2bPath": str(p_q4)})
    if not model_entries:
        print("ERROR: no .mm2b files found to verify", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        driver_path = Path(tmp) / "driver.js"
        in_path = Path(tmp) / "input.json"
        out_path = Path(tmp) / "output.json"

        driver_path.write_text(NODE_DRIVER, encoding="utf-8")
        in_path.write_text(
            json.dumps(
                {
                    "tokenizerPath": str(tok_path.resolve()),
                    "outPath": str(out_path.resolve()),
                    "tokenTests": token_tests,
                    "streamTests": stream_tests,
                    "chatMessages": chat_messages,
                    "chatPrompts": chat_prompts,
                    "maxGenTokens": args.max_gen_tokens,
                    "chatMaxTokens": args.chat_max_tokens,
                    "models": model_entries,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        proc = subprocess.run(
            ["node", str(driver_path), str(in_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            print("ERROR: Node driver failed:", file=sys.stderr)
            print(proc.stdout, file=sys.stderr)
            print(proc.stderr, file=sys.stderr)
            return 1

        node_res = json.loads(out_path.read_text(encoding="utf-8"))

    # 1. Tokenizer exact match check
    print("\n=== 1. Tokenizer Alignment (HF AutoTokenizer vs JS src/tokenizer.js) ===")
    all_tok_ok = True
    for i, text in enumerate(token_tests):
        hf_ids = hf_tok.encode(text, add_special_tokens=False)
        js_ids = node_res["encoded"][i]
        ok = hf_ids == js_ids
        all_tok_ok = all_tok_ok and ok
        preview = text.replace("\n", "\\n")
        if len(preview) > 48:
            preview = preview[:48] + "..."
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] #{i+1} len={len(hf_ids)} text={preview!r}")
        if not ok:
            print(f"    HF: {hf_ids}")
            print(f"    JS: {js_ids}")

    # 2. Streaming UTF-8 anti-mojibake check
    print("\n=== 2. Streaming UTF-8 Decode Check (Zero U+FFFD) ===")
    all_stream_ok = True
    for chk in node_res["streamChecks"]:
        ok = chk["badSteps"] == 0 and chk["exactMatch"]
        all_stream_ok = all_stream_ok and ok
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] tokens={len(chk['ids'])} badSteps={chk['badSteps']} exact={chk['exactMatch']} text={chk['text']!r}")
        if not ok:
            print(f"    decoded={chk['decoded']!r}")

    # 3. HF reference forward pass & greedy generation
    print("\n=== 3. Forward Logits & Greedy Generation Alignment ===")
    hf_prompt_ids = hf_tok.encode(hf_chat_text, add_special_tokens=False)
    input_ids_t = torch.tensor([hf_prompt_ids], dtype=torch.long)
    hf_out, hf_routing = capture_moe_routing(hf_model, input_ids_t)
    hf_last_logits = hf_out.logits[0, -1].cpu().numpy().astype(np.float64)
    with torch.no_grad():
        hf_gen_ids: List[int] = []
        cur = input_ids_t
        for _ in range(args.max_gen_tokens):
            out = hf_model(input_ids=cur)
            next_id = int(torch.argmax(out.logits[0, -1]).item())
            hf_gen_ids.append(next_id)
            if next_id == hf_tok.eos_token_id or next_id == hf_tok.pad_token_id:
                break
            cur = torch.cat([cur, torch.tensor([[next_id]], dtype=torch.long)], dim=1)

    hf_gen_text = hf_tok.decode(hf_gen_ids, skip_special_tokens=True)
    hf_top5 = list(np.argsort(hf_last_logits)[-5:][::-1])
    print(f"Prompt tokens ({len(hf_prompt_ids)}): {hf_prompt_ids}")
    print(f"HF FP32 top-5 : {[int(x) for x in hf_top5]}")
    print(f"HF first 10   : {hf_gen_ids[:10]} -> {hf_tok.decode(hf_gen_ids[:10], skip_special_tokens=True)!r}")
    print(f"HF FP32 gen   : {hf_gen_ids} -> {hf_gen_text!r}")

    all_models_ok = True
    mm2b_paths = {e["label"]: Path(e["mm2bPath"]) for e in model_entries}
    for label, mres in node_res["models"].items():
        js_logits = np.array(mres["lastLogits"], dtype=np.float64)
        cos = cosine_sim(hf_last_logits, js_logits)
        diff = js_logits - hf_last_logits
        rmse = float(np.sqrt(np.mean(diff * diff)))
        max_abs = float(np.max(np.abs(diff)))
        js_top5 = [int(x) for x in np.argsort(js_logits)[-5:][::-1]]
        top1_match = js_top5[0] == int(hf_top5[0])
        top5_overlap = len(set(js_top5) & set(int(x) for x in hf_top5))

        # Verify JS kernel exactness against Python-dequantized .mm2b weights (isolating quant noise).
        dq_model = load_dequantized_mm2b_into_model(model_dir, mm2b_paths[label])
        dq_out, dq_routing = capture_moe_routing(dq_model, input_ids_t)
        dq_logits = dq_out.logits[0, -1].cpu().numpy().astype(np.float64)
        dq_cos = cosine_sim(dq_logits, js_logits)
        dq_diff = js_logits - dq_logits
        dq_rmse = float(np.sqrt(np.mean(dq_diff * dq_diff)))
        dq_max_abs = float(np.max(np.abs(dq_diff)))

        routing_ok = True
        routing_report: List[str] = []
        js_routing = mres.get("lastRouting")
        if dq_routing and js_routing:
            dq_match, dq_total, dq_wdiff = compare_routing(dq_routing, js_routing)
            routing_ok = dq_match == dq_total
            routing_report.append(
                f"    MoE vs Py DQ  : Top-K exact {dq_match}/{dq_total} layers | max weight diff={dq_wdiff:.6e}"
            )
            if hf_routing:
                hf_match, hf_total, hf_wdiff = compare_routing(hf_routing, js_routing)
                routing_report.append(
                    f"    MoE vs HF FP32: Top-K exact {hf_match}/{hf_total} layers | max weight diff={hf_wdiff:.6e}"
                )
            for li in range(dq_total):
                jp = sorted(zip(js_routing[li]["indices"], js_routing[li]["weights"]), key=lambda p: p[0])
                dp = sorted(zip(dq_routing[li]["indices"], dq_routing[li]["weights"]), key=lambda p: p[0])
                j_str = "[" + ", ".join(f"{idx}:{w:.3f}" for idx, w in jp) + "]"
                d_str = "[" + ", ".join(f"{idx}:{w:.3f}" for idx, w in dp) + "]"
                mark = "OK" if [p[0] for p in jp] == [p[0] for p in dp] else "DIFF"
                routing_report.append(f"      L{li} [{mark}] JS={j_str} | PyDQ={d_str}")

        fp32_ok = True if label == "q4_0" else (cos >= 0.99)
        kernel_ok = dq_cos >= 0.9999
        chat_ok = True
        for cc in mres.get("chatChecks", []):
            loop = has_repetition_loop(cc["genText"])
            cc_ok = cc["badChars"] == 0 and len(cc["genText"].strip()) > 0 and loop is None
            chat_ok = chat_ok and cc_ok
        ok = (
            mres["promptIds"] == hf_prompt_ids
            and fp32_ok
            and kernel_ok
            and routing_ok
            and mres["badChars"] == 0
            and len(mres["genIds"]) > 0
            and chat_ok
        )
        all_models_ok = all_models_ok and ok
        status = "PASS" if ok else "FAIL"
        p_lbl = mres["meta"].get("paramLabel", "")
        print(f"\n  [{status}] JS {label.upper()} ({mres['meta']['modelName']} {p_lbl}, {mres['meta']['config']['num_hidden_layers']}L x {mres['meta']['config']['hidden_size']}D)")
        print(f"    vs HF FP32    : cosine={cos:.6f} rmse={rmse:.5f} maxAbs={max_abs:.5f}" + (" (threshold >= 0.99)" if label != "q4_0" else " (info: 4-bit quant vs FP32)"))
        print(f"    vs Py Dequant : cosine={dq_cos:.8f} rmse={dq_rmse:.6f} maxAbs={dq_max_abs:.6f} (kernel check >= 0.9999)")
        for line in routing_report:
            print(line)
        print(f"    Top-1 match   : {top1_match} | Top-5 overlap: {top5_overlap}/5 | JS top-5: {js_top5}")
        print(f"    JS first 10   : {mres['genIds'][:10]} -> {hf_tok.decode(mres['genIds'][:10], skip_special_tokens=True)!r}")
        print(f"    JS gen ids    : {mres['genIds']}")
        print(f"    JS gen text   : {mres['genText']!r}")
        print(f"    Speed         : load={mres['loadMs']:.1f}ms prefill={mres['prefillMs']:.1f}ms decode={mres['tokensPerSec']:.2f} tok/s | badChars={mres['badChars']}")
        for cc in mres.get("chatChecks", []):
            loop = has_repetition_loop(cc["genText"])
            c_status = "PASS" if (cc["badChars"] == 0 and len(cc["genText"].strip()) > 0 and loop is None) else "FAIL"
            print(f"    Chat [{c_status}] ({cc['tokensPerSec']:.2f} tok/s, prefill={cc['prefillMs']:.0f}ms, loop={loop}) {cc['prompt']!r} -> {cc['genText']!r}")

    print("\n=== Alignment Summary ===")
    print(f"Base122 roundtrip     : {'PASS' if all_b122_ok else 'FAIL'}")
    print(f"Tokenizer exact match : {'PASS' if all_tok_ok else 'FAIL'}")
    print(f"Streaming zero U+FFFD : {'PASS' if all_stream_ok else 'FAIL'}")
    print(f"Engine logits & gen   : {'PASS' if all_models_ok else 'FAIL'}")
    return 0 if (all_b122_ok and all_tok_ok and all_stream_ok and all_models_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
