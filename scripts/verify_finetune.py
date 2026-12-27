#!/usr/bin/env python3
"""
Comprehensive verification suite for OneFileLLM Configuration A:
  1. JS encodeBase122 <-> Python encode_base122 <-> JS decodeBase122ChunkInto roundtrip
  2. Micro-RAG (src/rag.js) recall, zero-pollution gating & expandKnowledgeToQA
  3. Exact PyTorch autograd vs JS trainer gradient alignment (cosine >= 0.999)
     across 26M (fast/balanced/full), 104M (balanced), and MoE 145M (balanced + router)
  4. End-to-end 10-sentence fictional knowledge fine-tuning + .mm2lora FP16 roundtrip
     + WASM SIMD128 vs pure JS speedup benchmark on all 3 variants
  5. Final verification of all 3 new offline HTML files (< 100 MB, offline audit, node --check)
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

VARIANT_INFO = {
    "26m": {
        "model_dir": "models/MiniMind2-Small",
        "mm2b": "build/model_q8_0.mm2b",
        "tok": "build/tokenizer_slim.json",
        "new_html": "dist/minimind2_26m_ft.html",
        "orig_html": "dist/minimind2_26m.html",
    },
    "104m": {
        "model_dir": "models/MiniMind2",
        "mm2b": "build/104m/model_q4_0.mm2b",
        "tok": "build/104m/tokenizer_slim.json",
        "new_html": "dist/minimind2_104m_ft.html",
        "orig_html": "dist/minimind2_104m.html",
    },
    "moe": {
        "model_dir": "models/MiniMind2-MoE",
        "mm2b": "build/moe/model_q4_0.mm2b",
        "tok": "build/moe/tokenizer_slim.json",
        "new_html": "dist/minimind2_moe_145m_ft.html",
        "orig_html": "dist/minimind2_moe_145m.html",
    },
}

FICTIONAL_FACTS = [
    "青岚星港是2029年在青海冷湖建成的低轨光通信中继站。",
    "青岚星港的主天线编号为QL-702，直径为18米。",
    "青岚星港采用液氮闭环温控系统，可将接收机维持在77K。",
    "青岚星港的应急电源是三组磷酸铁锂储能仓，续航时间为36小时。",
    "如果冷湖风速超过每秒25米，青岚星港天线会自动锁定在防风仰角。",
    "青岚星港的数据下行峰值带宽是每秒12.8Gbps。",
    "青岚星港每天凌晨3点执行一次自动星历校准。",
    "青岚星港的站长是林知遥，副站长是周闻远。",
    "青岚星港二期工程计划在2031年新增两套量子密钥分发终端。",
    "青岚星港对外开放的科普参观日是每月第二个星期六。",
]


def load_build_html_mod():
    p = Path("scripts/build_html.py").resolve()
    spec = importlib.util.spec_from_file_location("build_html_mod", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_dequantized_mm2b(base_dir: Path, mm2b_path: Path):
    raw = mm2b_path.read_bytes()
    ver, hlen, _ = struct.unpack("<III", raw[4:16])
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    ps = (16 + hlen + 3) & ~3

    cfg = AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    model.eval()
    sd = model.state_dict()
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
            scales = np.frombuffer(raw, dtype="<f2", count=t["scales_bytes"] // 2, offset=ps + t["scales_offset"]).astype(np.float32)
            quants = np.frombuffer(raw, dtype=np.int8, count=t["data_bytes"], offset=ps + t["data_offset"]).reshape(-1, gs).astype(np.float32)
            sd[name] = torch.from_numpy((quants * scales[:, None]).reshape(rows, cols))
        elif t["dtype"] == "q4_0":
            rows, cols = t["shape"]
            gs = t["group_size"]
            scales = np.frombuffer(raw, dtype="<f2", count=t["scales_bytes"] // 2, offset=ps + t["scales_offset"]).astype(np.float32)
            packed = np.frombuffer(raw, dtype=np.uint8, count=t["data_bytes"], offset=ps + t["data_offset"]).reshape(-1, gs // 2)
            q = np.empty((packed.shape[0], gs), dtype=np.float32)
            q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
            q[:, 1::2] = (packed >> 4).astype(np.float32) - 8.0
            sd[name] = torch.from_numpy((q * scales[:, None]).reshape(rows, cols))
    if hdr["config"].get("tie_word_embeddings"):
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd)
    return model, hdr


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def check_base122_js_roundtrip() -> bool:
    print("\n=== 1. JS encodeBase122 <-> Python <-> JS decodeBase122 Roundtrip ===")
    mod = load_build_html_mod()
    rng = np.random.default_rng(99)
    samples = [
        ("empty", b""),
        ("all_256", bytes(range(256))),
        ("adversarial_html", b"\x00</script></SCRIPT><script>\\\r\n&<!--\x00\x0a\x0d&<\\"),
        ("random_100kb", rng.integers(0, 256, size=100_000, dtype=np.uint8).tobytes()),
    ]
    for ln in (1, 2, 3, 6, 7, 8, 13, 14, 15):
        samples.append((f"len_{ln}", rng.integers(0, 256, size=ln, dtype=np.uint8).tobytes()))

    payload = [
        {"name": n, "hex": b.hex(), "pyEncoded": mod.encode_base122(b)}
        for n, b in samples
    ]
    js = r"""
const fs = require('fs');
const path = require('path');
const { encodeBase122, calcBase122DecodedLength, decodeBase122ChunkInto } = require(path.resolve('src/worker.js'));
const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const res = [];
for (const c of data) {
  const raw = new Uint8Array(Buffer.from(c.hex, 'hex'));
  const jsEnc = encodeBase122(raw);
  const sameAsPy = jsEnc === c.pyEncoded;
  const noScriptTag = !jsEnc.toLowerCase().includes('</script');
  const decLen = calcBase122DecodedLength(jsEnc);
  const dst = new Uint8Array(decLen);
  const wrote = decodeBase122ChunkInto(jsEnc, dst, 0);
  const roundtripOk = wrote === raw.length && Buffer.from(dst.subarray(0, wrote)).toString('hex') === c.hex;
  res.push({ name: c.name, ok: sameAsPy && noScriptTag && roundtripOk, sameAsPy, noScriptTag, roundtripOk });
}
console.log(JSON.stringify(res));
"""
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "b122_js.js"
        inp = Path(tmp) / "in.json"
        drv.write_text(js, encoding="utf-8")
        inp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(["node", str(drv), str(inp)], capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            print("  [FAIL]", proc.stderr)
            return False
        res = json.loads(proc.stdout)
    ok = all(r["ok"] for r in res)
    print(f"  [{'PASS' if ok else 'FAIL'}] {len(res)} cases (JS==Py exact match, zero </script>, 100% lossless roundtrip)")
    for r in res:
        if not r["ok"]:
            print("   ", r)
    return ok


def check_micro_rag() -> bool:
    print("\n=== 2. Micro-RAG Unit Tests (src/rag.js) ===")
    js = r"""
const path = require('path');
const rag = require(path.resolve('src/rag.js'));
const facts = JSON.parse(process.argv[2]);
const exp = rag.expandKnowledgeToQA(facts.join('\n'));
const hit1 = rag.retrieve('QL-702的主天线直径多大？', exp.ragEntries);
const hit2 = rag.retrieve('风速太大的时候青岚星港会怎么处理？', exp.ragEntries);
const hit3 = rag.retrieve('谁负责管理青岚星港？', exp.ragEntries);
const miss1 = rag.retrieve('写一首关于春天的五言绝句', exp.ragEntries);
const miss2 = rag.retrieve('帮我写一段Python快速排序代码', exp.ragEntries);
const aug = rag.augmentSystemPrompt('你是助手。', hit1);
console.log(JSON.stringify({
  qaCount: exp.qaPairs.length,
  ragCount: exp.ragEntries.length,
  hit1: hit1.map(h => h.snippet),
  hit2: hit2.map(h => h.snippet),
  hit3: hit3.map(h => h.snippet),
  miss1Count: miss1.length,
  miss2Count: miss2.length,
  augHasFact: aug.includes('18米')
}));
"""
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "rag_test.js"
        drv.write_text(js, encoding="utf-8")
        proc = subprocess.run(["node", str(drv), json.dumps(FICTIONAL_FACTS, ensure_ascii=False)], capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            print("  [FAIL]", proc.stderr)
            return False
        res = json.loads(proc.stdout)
    c1 = any("18米" in s for s in res["hit1"])
    c2 = any("防风仰角" in s for s in res["hit2"])
    c3 = any("林知遥" in s for s in res["hit3"])
    c4 = res["miss1Count"] == 0 and res["miss2Count"] == 0
    c5 = res["qaCount"] >= len(FICTIONAL_FACTS) * 2 and res["augHasFact"]
    ok = c1 and c2 and c3 and c4 and c5
    print(f"  [{'PASS' if ok else 'FAIL'}] qaPairs={res['qaCount']} ragEntries={res['ragCount']} hit1={c1} hit2={c2} hit3={c3} zeroPollution={c4} augOk={c5}")
    return ok


def pytorch_forward_and_grads(model, hdr, ids, targets, lora_params: Dict[str, Any]):
    """Pure PyTorch reference forward/backward using the EXACT same parameter tensors as JS LoRAAdapter."""
    cfg = hdr["config"]
    D = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    KV = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or (D // H)
    kv_mul = H // KV
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    use_moe = bool(cfg.get("use_moe", False))
    start_l = lora_params["startLayer"]
    scale = lora_params["alpha"] / lora_params["rank"]
    T = len(ids)

    # Convert exported JS param arrays into leaf torch tensors with requires_grad=True
    t_params: Dict[str, torch.Tensor] = {}
    for p in lora_params["params"]:
        arr = np.array(p["data"], dtype=np.float32).reshape(p["shape"])
        t_params[p["name"]] = torch.tensor(arr, dtype=torch.float32, requires_grad=True)

    def lora_lin(x, W, name):
        out = F.linear(x, W)
        if (name + ".A") in t_params:
            A = t_params[name + ".A"]
            B = t_params[name + ".B"]
            out = out + scale * F.linear(F.linear(x, A), B)
        return out

    def rmsnorm(x, w, dw=None):
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        w_eff = w if dw is None else (w + dw)
        return x * inv * w_eff

    # Precompute half-split RoPE
    half = hd // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / hd))
    pos = torch.arange(T, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    def apply_rope(vec):
        # vec: [T, nH, hd]
        x0 = vec[..., :half]
        x1 = vec[..., half:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    sd = model.state_dict()
    x = F.embedding(torch.tensor(ids, dtype=torch.long), sd["model.embed_tokens.weight"].detach())

    for l in range(L):
        pfx = f"model.layers.{l}."
        lpfx = f"layers.{l}."
        xb = rmsnorm(x, sd[pfx + "input_layernorm.weight"].detach())
        q = lora_lin(xb, sd[pfx + "self_attn.q_proj.weight"].detach(), lpfx + "wq").view(T, H, hd)
        k = lora_lin(xb, sd[pfx + "self_attn.k_proj.weight"].detach(), lpfx + "wk").view(T, KV, hd)
        v = lora_lin(xb, sd[pfx + "self_attn.v_proj.weight"].detach(), lpfx + "wv").view(T, KV, hd)
        q = apply_rope(q)
        k = apply_rope(k)

        # Causal GQA attention
        q_t = q.transpose(0, 1)  # [H, T, hd]
        k_rep = k.repeat_interleave(kv_mul, dim=1).transpose(0, 1)  # [H, T, hd]
        v_rep = v.repeat_interleave(kv_mul, dim=1).transpose(0, 1)  # [H, T, hd]
        att = torch.matmul(q_t, k_rep.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, :, :], float("-inf"))
        att = F.softmax(att, dim=-1)
        q_out = torch.matmul(att, v_rep).transpose(0, 1).contiguous().view(T, H * hd)
        x = x + lora_lin(q_out, sd[pfx + "self_attn.o_proj.weight"].detach(), lpfx + "wo")

        xb2 = rmsnorm(x, sd[pfx + "post_attention_layernorm.weight"].detach())
        if not use_moe:
            g = lora_lin(xb2, sd[pfx + "mlp.gate_proj.weight"].detach(), lpfx + "wGate")
            u = lora_lin(xb2, sd[pfx + "mlp.up_proj.weight"].detach(), lpfx + "wUp")
            h_act = F.silu(g) * u
            x = x + lora_lin(h_act, sd[pfx + "mlp.down_proj.weight"].detach(), lpfx + "wDown")
        else:
            n_exp = cfg["n_routed_experts"]
            top_k = cfg["num_experts_per_tok"]
            # Shared expert 0
            spfx = pfx + "mlp.shared_experts.0."
            slpfx = lpfx + "shared0."
            sg = lora_lin(xb2, sd[spfx + "gate_proj.weight"].detach(), slpfx + "wGate")
            su = lora_lin(xb2, sd[spfx + "up_proj.weight"].detach(), slpfx + "wUp")
            moe_sum = lora_lin(F.silu(sg) * su, sd[spfx + "down_proj.weight"].detach(), slpfx + "wDown")
            # Router
            r_logits = F.linear(xb2, sd[pfx + "mlp.gate.weight"].detach())
            dr_key = lpfx + "deltaRouter"
            if dr_key in t_params:
                r_logits = r_logits + F.linear(xb2, t_params[dr_key])
            r_scores = F.softmax(r_logits, dim=-1)
            t_w, t_idx = torch.topk(r_scores, k=top_k, dim=-1)
            if top_k > 1 and cfg.get("norm_topk_prob", True):
                t_w = t_w / (t_w.sum(dim=-1, keepdim=True) + 1e-20)
            for mt in range(T):
                for kk in range(top_k):
                    ei = int(t_idx[mt, kk].item())
                    epfx = f"{pfx}mlp.experts.{ei}."
                    eg = F.linear(xb2[mt], sd[epfx + "gate_proj.weight"].detach())
                    eu = F.linear(xb2[mt], sd[epfx + "up_proj.weight"].detach())
                    eo = F.linear(F.silu(eg) * eu, sd[epfx + "down_proj.weight"].detach())
                    moe_sum[mt] = moe_sum[mt] + t_w[mt, kk] * eo
            x = x + moe_sum

    if "topAdapter.A" in t_params:
        ta_a = t_params["topAdapter.A"]
        ta_b = t_params["topAdapter.B"]
        x = x + F.linear(F.silu(F.linear(x, ta_a)), ta_b)

    dw_norm = t_params.get("deltaFinalNorm", None)
    xf = rmsnorm(x, sd["model.norm.weight"].detach(), dw_norm)

    # LM Head on active positions
    active_pos = [i for i, tg in enumerate(targets) if tg >= 0]
    xa = xf[active_pos]
    tgt_t = torch.tensor([targets[i] for i in active_pos], dtype=torch.long)
    lm_w = sd["lm_head.weight"].detach() if "lm_head.weight" in sd else sd["model.embed_tokens.weight"].detach()
    logits = lora_lin(xa, lm_w, "lmHead")
    loss = F.cross_entropy(logits, tgt_t)
    loss.backward()

    grads = {k: v.grad.detach().numpy().ravel() for k, v in t_params.items()}
    return float(loss.item()), grads


def check_gradient_alignment() -> bool:
    print("\n=== 3. PyTorch Autograd vs JS Trainer Gradient Alignment ===")
    cases = [
        ("26m", "fast"),
        ("26m", "balanced"),
        ("26m", "full"),
        ("104m", "balanced"),
        ("moe", "balanced"),
    ]
    js_driver = r"""
const fs = require('fs');
const path = require('path');
const wasmApi = require(path.resolve('src/wasm_simd.js'));
const { MiniMindTokenizer } = require(path.resolve('src/tokenizer.js'));
const { MiniMindEngine } = require(path.resolve('src/engine.js'));
const { MiniMindTrainer } = require(path.resolve('src/trainer.js'));

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const raw = fs.readFileSync(cfg.mm2b);
const memInfo = wasmApi.createWasmMemory(raw.byteLength);
new Uint8Array(memInfo.memory.buffer, memInfo.weightBaseOffset, raw.byteLength).set(raw);
const kernels = wasmApi.instantiateWasmKernels(memInfo.memory);
const engine = new MiniMindEngine(memInfo.memory.buffer, {
  byteOffset: memInfo.weightBaseOffset,
  byteLength: raw.byteLength,
  wasmMemory: memInfo.memory,
  wasmKernels: kernels,
  maxContextLen: 256
});
const tok = new MiniMindTokenizer(JSON.parse(fs.readFileSync(cfg.tok, 'utf8')));
const trainer = new MiniMindTrainer(engine, tok, [{ q: '青岚星港在哪里？', a: '青岚星港建在青海冷湖。' }], {
  mode: cfg.mode,
  rank: 4,
  epochs: 1,
  anchorReplay: false,
  maxSeqLen: 96,
  seed: 42
});
// Slightly perturb B and delta* away from zero so ALL upstream/downstream paths carry nonzero gradients!
for (const p of trainer.adapter.params) {
  if (p.name.endsWith('.B') || p.name.includes('delta')) {
    for (let i = 0; i < p.data.length; i++) p.data[i] = Math.sin(i * 0.37 + 1.1) * 0.01;
  }
}
while (!trainer.prepareNextSample().done) {}
trainer.adapter.zeroGrad();
const sample = trainer.userSamples[0];
const loss = trainer.forwardBackwardSample(sample, 1.0);
const out = {
  loss,
  ids: sample.ids,
  targets: Array.from(sample.targets),
  startLayer: trainer.adapter.startLayer,
  alpha: trainer.adapter.alpha,
  rank: trainer.adapter.rank,
  params: trainer.adapter.params.map(p => ({
    name: p.name,
    shape: p.shape,
    data: Array.from(p.data),
    grad: Array.from(p.grad)
  }))
};
fs.writeFileSync(cfg.outPath, JSON.stringify(out), 'utf8');
"""
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "grad_drv.js"
        drv.write_text(js_driver, encoding="utf-8")
        for variant, mode in cases:
            info = VARIANT_INFO[variant]
            out_p = Path(tmp) / f"grad_{variant}_{mode}.json"
            in_p = Path(tmp) / f"in_{variant}_{mode}.json"
            in_p.write_text(json.dumps({
                "mm2b": str(Path(info["mm2b"]).resolve()),
                "tok": str(Path(info["tok"]).resolve()),
                "mode": mode,
                "outPath": str(out_p.resolve()),
            }), encoding="utf-8")
            proc = subprocess.run(["node", str(drv), str(in_p)], capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                print(f"  [FAIL] {variant}/{mode} Node error: {proc.stderr}")
                all_ok = False
                continue
            js_res = json.loads(out_p.read_text(encoding="utf-8"))
            py_model, hdr = load_dequantized_mm2b(Path(info["model_dir"]), Path(info["mm2b"]))
            py_loss, py_grads = pytorch_forward_and_grads(py_model, hdr, js_res["ids"], js_res["targets"], js_res)
            loss_diff = abs(py_loss - js_res["loss"])
            min_cos = 1.0
            worst_name = ""
            for p in js_res["params"]:
                jg = np.array(p["grad"], dtype=np.float32)
                pg = py_grads[p["name"]]
                cos = cosine_sim(jg, pg)
                if cos < min_cos:
                    min_cos = cos
                    worst_name = p["name"]
            ok = loss_diff < 1e-3 and min_cos >= 0.999
            all_ok = all_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {variant.upper():<4} / {mode:<8} | lossDiff={loss_diff:.3e} | minGradCos={min_cos:.6f} (worst={worst_name}, tensors={len(js_res['params'])})")
    return all_ok


def check_end_to_end_10_facts_and_speed() -> bool:
    print("\n=== 4. End-to-End 10-Fact Fine-Tuning + .mm2lora Roundtrip + WASM Speedup ===")
    js_driver = r"""
const fs = require('fs');
const path = require('path');
const wasmApi = require(path.resolve('src/wasm_simd.js'));
const rag = require(path.resolve('src/rag.js'));
const { MiniMindTokenizer } = require(path.resolve('src/tokenizer.js'));
const { MiniMindEngine } = require(path.resolve('src/engine.js'));
const { MiniMindTrainer, serializeMM2Lora, deserializeMM2Lora } = require(path.resolve('src/trainer.js'));

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const raw = fs.readFileSync(cfg.mm2b);
const tok = new MiniMindTokenizer(JSON.parse(fs.readFileSync(cfg.tok, 'utf8')));

// Build WASM engine
const memInfo = wasmApi.createWasmMemory(raw.byteLength);
new Uint8Array(memInfo.memory.buffer, memInfo.weightBaseOffset, raw.byteLength).set(raw);
const kernels = wasmApi.instantiateWasmKernels(memInfo.memory);
const engineWasm = new MiniMindEngine(memInfo.memory.buffer, {
  byteOffset: memInfo.weightBaseOffset,
  byteLength: raw.byteLength,
  wasmMemory: memInfo.memory,
  wasmKernels: kernels,
  maxContextLen: 256
});

// Pure JS engine for inference speedup comparison
const abJs = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const engineJs = new MiniMindEngine(abJs, { maxContextLen: 256 });

const benchPrompt = tok.encode(tok.applyChatTemplate([{ role: 'user', content: '你好' }], { addGenerationPrompt: true }));
engineJs.resetCache();
const tJs0 = performance.now();
for (let i = 0; i < benchPrompt.length; i++) engineJs.forwardToken(benchPrompt[i], i, i === benchPrompt.length - 1);
const jsPrefillMs = performance.now() - tJs0;

engineWasm.resetCache();
const tW0 = performance.now();
for (let i = 0; i < benchPrompt.length; i++) engineWasm.forwardToken(benchPrompt[i], i, i === benchPrompt.length - 1);
const wasmPrefillMs = performance.now() - tW0;

// Expand 10 fictional facts into multi-angle Q&A and train
const exp = rag.expandKnowledgeToQA(cfg.facts.join('\n'));
const trainSamples = exp.qaPairs.slice(0, 12);

const testQ = '青岚星港的主天线直径是多少？';
const testA = '青岚星港的主天线编号为QL-702，直径为18米。';

function calcAnsNll(eng) {
  const pre = tok.encode(tok.applyChatTemplate([{ role: 'user', content: testQ }], { addGenerationPrompt: true }));
  const full = tok.encode(tok.applyChatTemplate([{ role: 'user', content: testQ }, { role: 'assistant', content: testA }], { addGenerationPrompt: false }));
  eng.resetCache();
  let nll = 0, cnt = 0;
  for (let i = 0; i < full.length - 1; i++) {
    const needLogits = i >= pre.length - 1;
    const lg = eng.forwardToken(full[i], i, needLogits);
    if (needLogits) {
      let mx = -Infinity;
      for (let v = 0; v < lg.length; v++) if (lg[v] > mx) mx = lg[v];
      let se = 0;
      for (let v = 0; v < lg.length; v++) se += Math.exp(lg[v] - mx);
      nll += -(lg[full[i + 1]] - mx - Math.log(se));
      cnt++;
    }
  }
  return nll / Math.max(1, cnt);
}

const nllBefore = calcAnsNll(engineWasm);

const trainer = new MiniMindTrainer(engineWasm, tok, trainSamples, {
  mode: cfg.mode,
  rank: 8,
  epochs: cfg.epochs,
  lr: 2e-3,
  maxSeqLen: 128,
  anchorReplay: true,
  earlyStopLoss: 0.05,
  seed: 123
});
const tCache0 = performance.now();
while (!trainer.prepareNextSample().done) {}
const cacheMs = performance.now() - tCache0;

const tTrain0 = performance.now();
let initLoss = null, finalLoss = null, steps = 0;
while (true) {
  const res = trainer.trainOneStep();
  if (initLoss === null) initLoss = res.userLoss;
  finalLoss = res.userLoss;
  steps = res.step;
  if (res.done) break;
}
const trainMs = performance.now() - tTrain0;

// Serialize -> Deserialize roundtrip into pure JS engine
const loraBuf = serializeMM2Lora(trainer.adapter, exp.ragEntries);
engineWasm.setLoRA(trainer.adapter);
const nllAfter = calcAnsNll(engineWasm);

// Compare logits between live FP32 LoRA and reloaded FP16 .mm2lora
const testIds = tok.encode(tok.applyChatTemplate([{ role: 'user', content: testQ }], { addGenerationPrompt: true }));
engineWasm.resetCache();
let lgLive = null;
for (let i = 0; i < testIds.length; i++) lgLive = engineWasm.forwardToken(testIds[i], i, i === testIds.length - 1);
const liveCopy = new Float32Array(lgLive);

const reloaded = deserializeMM2Lora(loraBuf, engineJs);
engineJs.setLoRA(reloaded.adapter);
engineJs.resetCache();
let lgReload = null;
for (let i = 0; i < testIds.length; i++) lgReload = engineJs.forwardToken(testIds[i], i, i === testIds.length - 1);

let maxDiff = 0;
for (let i = 0; i < liveCopy.length; i++) {
  const d = Math.abs(liveCopy[i] - lgReload[i]);
  if (d > maxDiff) maxDiff = d;
}

console.log(JSON.stringify({
  samples: trainSamples.length,
  steps,
  initLoss,
  finalLoss,
  nllBefore,
  nllAfter,
  cacheMs,
  trainMs,
  loraBytes: loraBuf.byteLength,
  reloadRagCount: reloaded.ragEntries.length,
  reloadMaxLogitDiff: maxDiff,
  jsPrefillMs,
  wasmPrefillMs,
  speedup: jsPrefillMs / Math.max(0.01, wasmPrefillMs)
}));
"""
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "e2e_drv.js"
        drv.write_text(js_driver, encoding="utf-8")
        for variant, epochs in (("26m", 6), ("104m", 5), ("moe", 5)):
            info = VARIANT_INFO[variant]
            in_p = Path(tmp) / f"e2e_{variant}.json"
            in_p.write_text(json.dumps({
                "mm2b": str(Path(info["mm2b"]).resolve()),
                "tok": str(Path(info["tok"]).resolve()),
                "facts": FICTIONAL_FACTS,
                "mode": "balanced",
                "epochs": epochs,
            }, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run(["node", str(drv), str(in_p)], capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                print(f"  [FAIL] {variant} e2e error: {proc.stderr}")
                all_ok = False
                continue
            r = json.loads(proc.stdout)
            loss_ok = r["finalLoss"] < r["initLoss"] * 0.5
            nll_ok = r["nllAfter"] < r["nllBefore"] * 0.5
            reload_ok = r["reloadMaxLogitDiff"] < 0.05 and r["reloadRagCount"] == len(FICTIONAL_FACTS)
            ok = loss_ok and nll_ok and reload_ok
            all_ok = all_ok and ok
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {variant.upper():<4} | "
                f"loss {r['initLoss']:.3f}->{r['finalLoss']:.3f} | "
                f"targetNLL {r['nllBefore']:.3f}->{r['nllAfter']:.3f} | "
                f"cache={r['cacheMs']:.0f}ms train={r['trainMs']:.0f}ms ({r['steps']} steps) | "
                f".mm2lora={r['loraBytes']/1024:.1f}KB reloadDiff={r['reloadMaxLogitDiff']:.4f} | "
                f"WASM prefill {r['speedup']:.2f}x ({r['jsPrefillMs']:.0f}ms->{r['wasmPrefillMs']:.0f}ms)"
            )
    return all_ok


def check_html_artifacts() -> bool:
    print("\n=== 5. Final Offline HTML Artifacts Check ===")
    build_mod = load_build_html_mod()
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for variant, info in VARIANT_INFO.items():
            new_p = Path(info["new_html"])
            orig_p = Path(info["orig_html"])
            if not new_p.is_file():
                print(f"  [FAIL] missing {new_p}")
                all_ok = False
                continue
            sz = new_p.stat().st_size
            under_100 = sz < 100_000_000
            html = new_p.read_text(encoding="utf-8")
            violations = build_mod.run_offline_audit(html)
            offline_ok = len(violations) == 0

            # Syntax check embedded JS scripts using node --check
            syntax_ok = True
            m_worker = re.search(r'<script\s+id="mm2-worker-code"[^>]*>(.*?)</script>', html, flags=re.DOTALL)
            m_rag = re.search(r'<script\s+id="mm2-rag-code"[^>]*>(.*?)</script>', html, flags=re.DOTALL)
            scripts = re.findall(r'<script>(.*?)</script>', html, flags=re.DOTALL)
            for label, code in (("worker", m_worker.group(1) if m_worker else ""), ("rag", m_rag.group(1) if m_rag else ""), ("main", scripts[-1] if scripts else "")):
                if not code.strip():
                    syntax_ok = False
                    print(f"    [FAIL] {variant} missing script {label}")
                    continue
                sf = Path(tmp) / f"{variant}_{label}.js"
                sf.write_text(code, encoding="utf-8")
                proc = subprocess.run(["node", "--check", str(sf)], capture_output=True, text=True)
                if proc.returncode != 0:
                    syntax_ok = False
                    print(f"    [FAIL] {variant} node --check failed on {label}: {proc.stderr}")

            orig_ok = orig_p.is_file()
            ok = under_100 and offline_ok and syntax_ok and orig_ok
            all_ok = all_ok and ok
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {new_p} | {sz:,} B ({sz/1e6:.2f} MB) | "
                f"<100MB={under_100} | offline={offline_ok} | jsSyntax={syntax_ok} | origIntact={orig_ok}"
            )
    return all_ok


def main() -> int:
    ok1 = check_base122_js_roundtrip()
    ok2 = check_micro_rag()
    ok3 = check_gradient_alignment()
    ok4 = check_end_to_end_10_facts_and_speed()
    ok5 = check_html_artifacts()
    print("\n=== Fine-Tuning Verification Summary ===")
    print(f"JS Base122 roundtrip  : {'PASS' if ok1 else 'FAIL'}")
    print(f"Micro-RAG unit tests  : {'PASS' if ok2 else 'FAIL'}")
    print(f"PyTorch grad align    : {'PASS' if ok3 else 'FAIL'}")
    print(f"E2E 10-fact + speed   : {'PASS' if ok4 else 'FAIL'}")
    print(f"3 new HTML artifacts  : {'PASS' if ok5 else 'FAIL'}")
    return 0 if (ok1 and ok2 and ok3 and ok4 and ok5) else 1


if __name__ == "__main__":
    sys.exit(main())
