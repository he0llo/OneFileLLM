#!/usr/bin/env python3
"""
Download / read a LlamaForCausalLM checkpoint (MiniMind2-Small 26M or MiniMind2 104M),
quantize 2D weights to q8_0 or q4_0 (group_size=32, FP16 scale, SoA layout), keep RMSNorm
in FP32, and export:
  - <out_dir>/model_<quant>.mm2b
  - <out_dir>/tokenizer_slim.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from safetensors import safe_open

MAGIC = b"MM2B"
FORMAT_VERSION = 1

ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "*.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
]


def _has_weights_file(model_dir: Path) -> bool:
    return (model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file()


class _CheckpointReader:
    """Unified CPU tensor reader supporting both model.safetensors and pytorch_model.bin."""

    def __init__(self, model_dir: Path):
        self.sf_path = model_dir / "model.safetensors"
        self.bin_path = model_dir / "pytorch_model.bin"
        self._sf_ctx = None
        self._sf = None
        self._state_dict = None
        if self.sf_path.is_file():
            self.path = self.sf_path
        elif self.bin_path.is_file():
            self.path = self.bin_path
        else:
            raise FileNotFoundError(f"Neither model.safetensors nor pytorch_model.bin found in {model_dir}")
        self.file_bytes = self.path.stat().st_size

    def __enter__(self) -> "_CheckpointReader":
        if self.path == self.sf_path:
            self._sf_ctx = safe_open(str(self.sf_path), framework="pt", device="cpu")
            self._sf = self._sf_ctx.__enter__()
        else:
            import torch

            try:
                loaded = torch.load(str(self.bin_path), map_location="cpu", weights_only=True)
            except Exception:
                loaded = torch.load(str(self.bin_path), map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
                loaded = loaded["state_dict"]
            self._state_dict = loaded
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._sf_ctx is not None:
            self._sf_ctx.__exit__(exc_type, exc, tb)
            self._sf_ctx = None
            self._sf = None
        self._state_dict = None

    def keys(self) -> set[str]:
        if self._sf is not None:
            return set(self._sf.keys())
        return set(self._state_dict.keys())

    def get_tensor(self, name: str):
        if self._sf is not None:
            return self._sf.get_tensor(name)
        return self._state_dict[name]


def align4(n: int) -> int:
    return (n + 3) & ~3


def pad4_bytes(data: bytes) -> bytes:
    rem = len(data) & 3
    if rem:
        return data + (b"\x00" * (4 - rem))
    return data


def _download_from_hf(repo_id: str, local_dir: Path, endpoint: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "allow_patterns": ALLOW_PATTERNS,
    }
    if endpoint:
        kwargs["endpoint"] = endpoint
    print(f"[download] Fetching {repo_id} from {endpoint or 'https://huggingface.co'} -> {local_dir}")
    snapshot_download(**kwargs)
    return local_dir


def _download_from_modelscope(repo_id: str, local_dir: Path) -> Path:
    from modelscope import snapshot_download

    print(f"[download] Fetching {repo_id} from ModelScope -> {local_dir}")
    downloaded = snapshot_download(repo_id, local_dir=str(local_dir), allow_file_pattern=ALLOW_PATTERNS)
    return Path(downloaded)


def resolve_model_dir(args: argparse.Namespace) -> Path:
    if args.model_dir:
        model_dir = Path(args.model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
        required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        missing = [f for f in required if not (model_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing required files in {model_dir}: {missing}")
        if not _has_weights_file(model_dir):
            raise FileNotFoundError(f"Missing model.safetensors or pytorch_model.bin in {model_dir}")
        return model_dir

    slug = args.repo_id.strip().split("/")[-1]
    local_dir = Path("models") / slug
    local_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "hf":
        return _download_from_hf(args.repo_id, local_dir)
    if args.source == "hf-mirror":
        return _download_from_hf(args.repo_id, local_dir, endpoint="https://hf-mirror.com")
    if args.source == "modelscope":
        return _download_from_modelscope(args.repo_id, local_dir)

    # auto: reuse complete local copy if already downloaded
    required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    if all((local_dir / f).is_file() for f in required) and _has_weights_file(local_dir):
        print(f"[download] Reusing existing local model directory: {local_dir}")
        return local_dir

    try:
        return _download_from_hf(args.repo_id, local_dir)
    except Exception as exc:
        print(f"[download] HF failed ({exc}); retrying via hf-mirror.com ...")
        return _download_from_hf(args.repo_id, local_dir, endpoint="https://hf-mirror.com")


def quantize_q8_0(arr_f32: np.ndarray, group_size: int) -> Tuple[bytes, bytes]:
    rows, cols = arr_f32.shape
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} is not divisible by group_size={group_size}")
    blocks = arr_f32.reshape(-1, group_size)
    amax = np.max(np.abs(blocks), axis=1)
    # Round scale to FP16 first, then dequant scale back to FP32 for consistent integer rounding.
    scale_f16 = (amax / 127.0).astype(np.float16)
    scale_q = scale_f16.astype(np.float32)
    inv_scale = np.zeros_like(scale_q)
    nz = scale_q > 0
    inv_scale[nz] = 1.0 / scale_q[nz]
    quants = np.clip(np.rint(blocks * inv_scale[:, None]), -127, 127).astype(np.int8)
    scales_bytes = scale_f16.view(np.uint16).astype("<u2", copy=False).tobytes()
    data_bytes = quants.reshape(rows, cols).tobytes()
    return scales_bytes, data_bytes


def quantize_q4_0(arr_f32: np.ndarray, group_size: int) -> Tuple[bytes, bytes]:
    rows, cols = arr_f32.shape
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} is not divisible by group_size={group_size}")
    blocks = arr_f32.reshape(-1, group_size)
    amax = np.max(np.abs(blocks), axis=1)
    scale_f16 = (amax / 7.0).astype(np.float16)
    scale_q = scale_f16.astype(np.float32)
    inv_scale = np.zeros_like(scale_q)
    nz = scale_q > 0
    inv_scale[nz] = 1.0 / scale_q[nz]
    q_signed = np.clip(np.rint(blocks * inv_scale[:, None]), -7, 7).astype(np.int16)
    q_u4 = (q_signed + 8).astype(np.uint8)
    # Low nibble = even index (2k), high nibble = odd index (2k+1)
    packed = (q_u4[:, 0::2] & 0x0F) | ((q_u4[:, 1::2] & 0x0F) << 4)
    scales_bytes = scale_f16.view(np.uint16).astype("<u2", copy=False).tobytes()
    data_bytes = packed.tobytes()
    return scales_bytes, data_bytes


def build_export_plan(
    cfg: Dict[str, Any], available_keys: set[str]
) -> List[Tuple[str, str, str]]:
    """Return ordered list of (tensor_name, export_kind, module_group).

    export_kind in {'quant', 'f32'}; module_group used for size breakdown reporting.
    """
    num_layers = int(cfg["num_hidden_layers"])
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
    use_moe = bool(cfg.get("use_moe", False))

    plan: List[Tuple[str, str, str]] = [("model.embed_tokens.weight", "quant", "embed_tokens")]
    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        plan.extend(
            [
                (f"{prefix}.input_layernorm.weight", "f32", "norms"),
                (f"{prefix}.self_attn.q_proj.weight", "quant", "attention"),
                (f"{prefix}.self_attn.k_proj.weight", "quant", "attention"),
                (f"{prefix}.self_attn.v_proj.weight", "quant", "attention"),
                (f"{prefix}.self_attn.o_proj.weight", "quant", "attention"),
                (f"{prefix}.post_attention_layernorm.weight", "f32", "norms"),
            ]
        )
        if use_moe:
            n_routed = int(cfg["n_routed_experts"])
            n_shared = int(cfg.get("n_shared_experts", 0))
            # Keep MoE router weights in FP32 to prevent quantization-induced routing flips.
            plan.append((f"{prefix}.mlp.gate.weight", "f32", "moe_gate"))
            for exp_idx in range(n_routed):
                ep = f"{prefix}.mlp.experts.{exp_idx}"
                plan.extend(
                    [
                        (f"{ep}.gate_proj.weight", "quant", "routed_experts"),
                        (f"{ep}.up_proj.weight", "quant", "routed_experts"),
                        (f"{ep}.down_proj.weight", "quant", "routed_experts"),
                    ]
                )
            for s_idx in range(n_shared):
                sp = f"{prefix}.mlp.shared_experts.{s_idx}"
                plan.extend(
                    [
                        (f"{sp}.gate_proj.weight", "quant", "shared_experts"),
                        (f"{sp}.up_proj.weight", "quant", "shared_experts"),
                        (f"{sp}.down_proj.weight", "quant", "shared_experts"),
                    ]
                )
        else:
            plan.extend(
                [
                    (f"{prefix}.mlp.gate_proj.weight", "quant", "dense_mlp"),
                    (f"{prefix}.mlp.up_proj.weight", "quant", "dense_mlp"),
                    (f"{prefix}.mlp.down_proj.weight", "quant", "dense_mlp"),
                ]
            )
    plan.append(("model.norm.weight", "f32", "norms"))

    if not tie_word_embeddings:
        if "lm_head.weight" in available_keys:
            plan.append(("lm_head.weight", "quant", "lm_head"))
        else:
            raise KeyError("tie_word_embeddings is False but lm_head.weight is missing from checkpoint")

    for name, _, _ in plan:
        if name not in available_keys:
            raise KeyError(f"Expected tensor '{name}' not found in checkpoint")

    return plan


def export_mm2b(
    model_dir: Path,
    out_path: Path,
    quant_type: str,
    group_size: int,
    model_name: str,
) -> Dict[str, Any]:
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    with open(model_dir / "tokenizer_config.json", "r", encoding="utf-8") as f:
        tok_cfg = json.load(f)

    hidden_size = int(raw_cfg["hidden_size"])
    num_heads = int(raw_cfg["num_attention_heads"])
    head_dim = int(raw_cfg.get("head_dim") or (hidden_size // num_heads))
    pad_token_id = raw_cfg.get("pad_token_id")
    if pad_token_id is None:
        # Resolve pad_token_id from tokenizer_config added_tokens_decoder
        pad_tok = tok_cfg.get("pad_token")
        pad_token_id = 0
        if isinstance(pad_tok, str):
            for tid, info in tok_cfg.get("added_tokens_decoder", {}).items():
                if info.get("content") == pad_tok:
                    pad_token_id = int(tid)
                    break

    export_cfg: Dict[str, Any] = {
        "architectures": raw_cfg.get("architectures", ["LlamaForCausalLM"]),
        "model_type": raw_cfg.get("model_type", "llama"),
        "hidden_size": hidden_size,
        "num_hidden_layers": int(raw_cfg["num_hidden_layers"]),
        "num_attention_heads": num_heads,
        "num_key_value_heads": int(raw_cfg.get("num_key_value_heads", num_heads)),
        "head_dim": head_dim,
        "intermediate_size": int(raw_cfg["intermediate_size"]),
        "vocab_size": int(raw_cfg["vocab_size"]),
        "max_position_embeddings": int(raw_cfg.get("max_position_embeddings", 2048)),
        "rms_norm_eps": float(raw_cfg.get("rms_norm_eps", 1e-5)),
        "rope_theta": float(raw_cfg.get("rope_theta", 10000.0)),
        "tie_word_embeddings": bool(raw_cfg.get("tie_word_embeddings", False)),
        "bos_token_id": int(raw_cfg.get("bos_token_id", 1)),
        "eos_token_id": int(raw_cfg.get("eos_token_id", 2)),
        "pad_token_id": int(pad_token_id),
    }

    use_moe = bool(raw_cfg.get("use_moe", False))
    if use_moe:
        n_routed = int(raw_cfg.get("n_routed_experts", 0))
        if n_routed <= 0:
            raise ValueError(f"use_moe is True but n_routed_experts={n_routed}")
        export_cfg["use_moe"] = True
        export_cfg["n_routed_experts"] = n_routed
        export_cfg["n_shared_experts"] = int(raw_cfg.get("n_shared_experts", 0))
        export_cfg["num_experts_per_tok"] = int(raw_cfg.get("num_experts_per_tok", 1))
        export_cfg["norm_topk_prob"] = bool(raw_cfg.get("norm_topk_prob", True))
        export_cfg["scoring_func"] = str(raw_cfg.get("scoring_func", "softmax"))
        if "aux_loss_alpha" in raw_cfg:
            export_cfg["aux_loss_alpha"] = float(raw_cfg["aux_loss_alpha"])
        if "seq_aux" in raw_cfg:
            export_cfg["seq_aux"] = bool(raw_cfg["seq_aux"])
        if raw_cfg.get("moe_intermediate_size") is not None:
            export_cfg["moe_intermediate_size"] = int(raw_cfg["moe_intermediate_size"])

    quant_fn = quantize_q8_0 if quant_type == "q8_0" else quantize_q4_0

    raw_tensor_bytes = 0
    quant_params = 0
    norm_params = 0
    router_params = 0
    module_stats: Dict[str, Dict[str, int]] = {}
    tensor_headers: List[Dict[str, Any]] = []
    payload_chunks: List[bytes] = []
    cursor = 0

    with _CheckpointReader(model_dir) as reader:
        available_keys = reader.keys()
        checkpoint_file_bytes = reader.file_bytes

        # Safely detect weight tying when config.json omits tie_word_embeddings (e.g. MiniMind2-MoE).
        if "tie_word_embeddings" not in raw_cfg:
            if "lm_head.weight" not in available_keys:
                export_cfg["tie_word_embeddings"] = True
            else:
                import torch

                emb_t = reader.get_tensor("model.embed_tokens.weight")
                lm_t = reader.get_tensor("lm_head.weight")
                export_cfg["tie_word_embeddings"] = bool(
                    emb_t.shape == lm_t.shape and torch.equal(emb_t, lm_t)
                )

        plan = build_export_plan(export_cfg, available_keys)

        for name, kind, group in plan:
            t_slice = reader.get_tensor(name)
            raw_tensor_bytes += t_slice.numel() * t_slice.element_size()
            arr = t_slice.float().numpy()
            mod_stat = module_stats.setdefault(group, {"params": 0, "bytes": 0, "tensors": 0})
            mod_stat["tensors"] += 1

            if kind == "f32":
                if arr.ndim not in (1, 2):
                    raise ValueError(f"Expected 1D/2D FP32 tensor for {name}, got shape {arr.shape}")
                if arr.ndim == 1:
                    norm_params += int(arr.size)
                else:
                    router_params += int(arr.size)
                data_bytes = arr.astype("<f4", copy=False).tobytes()
                nbytes = len(data_bytes)
                padded = pad4_bytes(data_bytes)
                tensor_headers.append(
                    {
                        "name": name,
                        "dtype": "f32",
                        "shape": list(arr.shape),
                        "offset": cursor,
                        "nbytes": nbytes,
                    }
                )
                payload_chunks.append(padded)
                cursor += len(padded)
                mod_stat["params"] += int(arr.size)
                mod_stat["bytes"] += len(padded)
            else:
                if arr.ndim != 2:
                    raise ValueError(f"Expected 2D tensor for {name}, got shape {arr.shape}")
                rows, cols = arr.shape
                if cols % group_size != 0:
                    raise ValueError(f"Tensor {name} shape {arr.shape} not divisible by group_size={group_size}")
                quant_params += int(arr.size)
                scales_bytes, data_bytes = quant_fn(arr, group_size)

                scales_offset = cursor
                scales_padded = pad4_bytes(scales_bytes)
                payload_chunks.append(scales_padded)
                cursor += len(scales_padded)

                data_offset = cursor
                data_padded = pad4_bytes(data_bytes)
                payload_chunks.append(data_padded)
                cursor += len(data_padded)

                tensor_headers.append(
                    {
                        "name": name,
                        "dtype": quant_type,
                        "shape": [rows, cols],
                        "group_size": group_size,
                        "scales_offset": scales_offset,
                        "scales_bytes": len(scales_bytes),
                        "data_offset": data_offset,
                        "data_bytes": len(data_bytes),
                    }
                )
                mod_stat["params"] += int(arr.size)
                mod_stat["bytes"] += len(scales_padded) + len(data_padded)

    total_params = quant_params + norm_params + router_params
    param_label = f"{round(total_params / 1_000_000)}M"
    header_obj = {
        "format": "mm2b",
        "version": FORMAT_VERSION,
        "model_name": model_name,
        "param_count": total_params,
        "param_label": param_label,
        "quant_type": quant_type,
        "group_size": group_size,
        "scale_dtype": "f16",
        "norm_dtype": "f32",
        "config": export_cfg,
        "tensors": tensor_headers,
    }
    header_json = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    prefix = MAGIC + struct.pack("<III", FORMAT_VERSION, len(header_json), 0)
    header_padded = pad4_bytes(prefix + header_json)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out_f:
        out_f.write(header_padded)
        for chunk in payload_chunks:
            out_f.write(chunk)

    mm2b_bytes = out_path.stat().st_size
    return {
        "raw_tensor_bytes": raw_tensor_bytes,
        "safetensors_file_bytes": checkpoint_file_bytes,
        "mm2b_bytes": mm2b_bytes,
        "header_bytes": len(header_padded),
        "payload_bytes": cursor,
        "quant_params": quant_params,
        "norm_params": norm_params,
        "router_params": router_params,
        "module_stats": module_stats,
        "param_count": total_params,
        "param_label": param_label,
        "num_tensors": len(tensor_headers),
        "config": export_cfg,
    }


def export_slim_tokenizer(model_dir: Path, out_path: Path) -> Dict[str, Any]:
    with open(model_dir / "tokenizer.json", "r", encoding="utf-8") as f:
        tok = json.load(f)
    with open(model_dir / "tokenizer_config.json", "r", encoding="utf-8") as f:
        tok_cfg = json.load(f)

    model_section = tok["model"]
    vocab_dict: Dict[str, int] = model_section["vocab"]
    max_id = max(vocab_dict.values())
    vocab_size = max_id + 1
    id_to_token: List[str] = [""] * vocab_size
    for token_str, tid in vocab_dict.items():
        id_to_token[int(tid)] = token_str

    # Support both array merges (["Ġ", "t"]) and space-joined string merges ("Ġ t").
    raw_merges = model_section.get("merges", [])
    norm_merges: List[str] = []
    for entry in raw_merges:
        if isinstance(entry, list):
            if len(entry) != 2:
                raise ValueError(f"Unexpected merge entry length: {entry!r}")
            a, b = str(entry[0]), str(entry[1])
        elif isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Unexpected string merge entry: {entry!r}")
            a, b = parts[0], parts[1]
        else:
            raise TypeError(f"Unsupported merge entry type: {type(entry)}")
        if " " in a or " " in b:
            raise ValueError(f"Literal space inside BPE merge symbol is unsupported: {a!r}, {b!r}")
        norm_merges.append(f"{a} {b}")

    added_tokens = []
    token_to_id_special: Dict[str, int] = {}
    for at in tok.get("added_tokens", []):
        tid = int(at["id"])
        content = str(at["content"])
        added_tokens.append(
            {
                "id": tid,
                "content": content,
                "special": bool(at.get("special", False)),
            }
        )
        token_to_id_special[content] = tid
        if 0 <= tid < vocab_size and id_to_token[tid] == "":
            id_to_token[tid] = content

    def _resolve_tok_id(key: str, default: int | None) -> Tuple[str | None, int | None]:
        val = tok_cfg.get(key)
        if isinstance(val, dict):
            val = val.get("content")
        if isinstance(val, str):
            if val in token_to_id_special:
                return val, token_to_id_special[val]
            if val in vocab_dict:
                return val, int(vocab_dict[val])
        return val if isinstance(val, str) else None, default

    bos_token, bos_id = _resolve_tok_id("bos_token", 1)
    eos_token, eos_id = _resolve_tok_id("eos_token", 2)
    pad_token, pad_id = _resolve_tok_id("pad_token", 0)
    unk_token, unk_id = _resolve_tok_id("unk_token", 0)

    pre_tok = tok.get("pre_tokenizer") or {}
    slim = {
        "vocab": id_to_token,
        "merges": norm_merges,
        "added_tokens": added_tokens,
        "special_tokens": {
            "bos_token": bos_token,
            "bos_id": bos_id,
            "eos_token": eos_token,
            "eos_id": eos_id,
            "pad_token": pad_token,
            "pad_id": pad_id,
            "unk_token": unk_token,
            "unk_id": unk_id,
        },
        "pre_tokenizer": {
            "type": pre_tok.get("type", "ByteLevel"),
            "add_prefix_space": bool(pre_tok.get("add_prefix_space", False)),
            "use_regex": bool(pre_tok.get("use_regex", True)),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "raw_tokenizer_bytes": (model_dir / "tokenizer.json").stat().st_size,
        "slim_tokenizer_bytes": out_path.stat().st_size,
        "vocab_size": vocab_size,
        "merges_count": len(norm_merges),
        "added_tokens_count": len(added_tokens),
    }


def fmt_mb(n: int) -> str:
    return f"{n / 1_000_000:.2f} MB ({n / (1024 * 1024):.2f} MiB, {n:,} B)"


VARIANT_PRESETS: Dict[str, Dict[str, str]] = {
    "26m": {
        "repo_id": "jingyaogong/MiniMind2-Small",
        "quant": "q8_0",
        "out_dir": "build",
        "model_name": "MiniMind2-Small",
    },
    "104m": {
        "repo_id": "jingyaogong/MiniMind2",
        "quant": "q4_0",
        "out_dir": "build/104m",
        "model_name": "MiniMind2",
    },
    "moe": {
        "repo_id": "jingyaogong/MiniMind2-MoE",
        "quant": "q4_0",
        "out_dir": "build/moe",
        "model_name": "MiniMind2-MoE",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare quantized .mm2b weights and slim tokenizer for MiniMind2.")
    parser.add_argument("--variant", choices=["26m", "104m", "moe"], default="104m", help="Preset model variant.")
    parser.add_argument("--model-dir", type=str, default=None, help="Local directory with HF model files.")
    parser.add_argument("--repo-id", type=str, default=None, help="HF/ModelScope repo ID override.")
    parser.add_argument(
        "--source",
        choices=["auto", "hf", "hf-mirror", "modelscope"],
        default="auto",
        help="Download source when --model-dir is omitted.",
    )
    parser.add_argument("--quant", choices=["q8_0", "q4_0"], default=None, help="Weight quantization format override.")
    parser.add_argument("--group-size", type=int, default=32, help="Weights per quantization group.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory override for build artifacts.")
    args = parser.parse_args()

    preset = VARIANT_PRESETS[args.variant]
    if not args.repo_id:
        args.repo_id = preset["repo_id"]
    if not args.quant:
        args.quant = preset["quant"]
    if not args.out_dir:
        args.out_dir = preset["out_dir"]

    if args.group_size <= 0 or (args.group_size & 1) != 0:
        raise ValueError("--group-size must be a positive even integer")

    model_dir = resolve_model_dir(args)
    model_name = model_dir.name if args.model_dir else args.repo_id.strip().split("/")[-1]
    out_dir = Path(args.out_dir)

    mm2b_path = out_dir / f"model_{args.quant}.mm2b"
    tok_path = out_dir / "tokenizer_slim.json"

    print(f"[export] Variant: {args.variant} | Model: {model_name} | Source dir: {model_dir}")
    print(f"[export] Quant: {args.quant} | Group size: {args.group_size}")

    w_stats = export_mm2b(model_dir, mm2b_path, args.quant, args.group_size, model_name)
    t_stats = export_slim_tokenizer(model_dir, tok_path)

    est_b64 = math.ceil(w_stats["mm2b_bytes"] / 3) * 4
    est_overhead = t_stats["slim_tokenizer_bytes"] + 120_000
    est_html = est_b64 + est_overhead
    ratio = w_stats["raw_tensor_bytes"] / max(w_stats["mm2b_bytes"], 1)

    print("\n=== Export Size Report ===")
    print(f"Param count        : {w_stats['param_count']:,} ({w_stats['param_label']})")
    print(f"Tensors exported   : {w_stats['num_tensors']} (tie_word_embeddings={w_stats['config']['tie_word_embeddings']})")
    print(f"Quantized params   : {w_stats['quant_params']:,}")
    print(f"RMSNorm (FP32)     : {w_stats['norm_params']:,}")
    if w_stats["router_params"] > 0:
        print(f"MoE Gate (FP32)    : {w_stats['router_params']:,}")
    print("Module breakdown   :")
    for mod_name, ms in w_stats["module_stats"].items():
        print(f"  - {mod_name:<15}: {ms['tensors']:>3} tensors | {ms['params']:>12,} params | {fmt_mb(ms['bytes'])}")
    print(f"Raw tensor bytes   : {fmt_mb(w_stats['raw_tensor_bytes'])}")
    print(f"Output .mm2b       : {fmt_mb(w_stats['mm2b_bytes'])} -> {mm2b_path}")
    print(f"  - header (4B pad): {fmt_mb(w_stats['header_bytes'])}")
    print(f"  - payload        : {fmt_mb(w_stats['payload_bytes'])}")
    print(f"Compression ratio  : {ratio:.2f}x vs raw checkpoint tensors")
    print(f"Tokenizer (raw)    : {fmt_mb(t_stats['raw_tokenizer_bytes'])}")
    print(f"Tokenizer (slim)   : {fmt_mb(t_stats['slim_tokenizer_bytes'])} -> {tok_path}")
    print(f"  - vocab={t_stats['vocab_size']}, merges={t_stats['merges_count']}, added={t_stats['added_tokens_count']}")
    est_b122 = math.ceil(w_stats["mm2b_bytes"] * 1.20)
    print(f"Estimated Base64   : {fmt_mb(est_b64)} (HTML ~ {fmt_mb(est_html)})")
    print(f"Estimated Base122  : {fmt_mb(est_b122)} (HTML ~ {fmt_mb(est_b122 + est_overhead)})")
    print(f"Budget check       : {'PASS' if est_html < 100_000_000 else 'NEEDS GZIP/BASE122 (Base64 > 100MB)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
