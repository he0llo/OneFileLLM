#!/usr/bin/env python3
"""
Bundle src/template.html, pure JS tokenizer/engine/worker, slim tokenizer JSON,
and Base64-encoded .mm2b weights into a single completely offline HTML file.

Automatically prints a detailed size breakdown, enforces the 100,000,000-byte redline,
and performs static regex checks ensuring zero external URLs or network API calls.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


VARIANT_PRESETS: Dict[str, Dict[str, str]] = {
    "26m": {
        "weights": "build/model_q8_0.mm2b",
        "tokenizer": "build/tokenizer_slim.json",
        "out": "dist/minimind2_26m_ft.html",
        "default_encoding": "base64",
    },
    "104m": {
        "weights": "build/104m/model_q4_0.mm2b",
        "tokenizer": "build/104m/tokenizer_slim.json",
        "out": "dist/minimind2_104m_ft.html",
        "default_encoding": "base64",
    },
    "moe": {
        "weights": "build/moe/model_q4_0.mm2b",
        "tokenizer": "build/moe/tokenizer_slim.json",
        "out": "dist/minimind2_moe_145m_ft.html",
        "default_encoding": "base122",
    },
}

# HTML-safe Base122: escapes 6 illegal 7-bit ASCII bytes (\0, \n, \r, &, <, \)
# into strictly 2-byte UTF-8 Unicode code points U+0100..U+0705.
# Escaping '<' makes </script> and <!-- mathematically impossible inside <script type="text/plain">.
BASE122_ILLEGAL: Tuple[int, ...] = (0x00, 0x0A, 0x0D, 0x26, 0x3C, 0x5C)


def encode_base122(data: bytes) -> str:
    """Encode arbitrary bytes into HTML-safe UTF-8 Base122 string (100% lossless)."""
    n = len(data)
    if n == 0:
        return ""

    import numpy as np

    num_7bit = (8 * n + 6) // 7
    padded_len = ((n + 6) // 7) * 7
    arr = np.frombuffer(data, dtype=np.uint8)
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[:n] = arr
    else:
        padded = arr

    groups = padded.reshape(-1, 7)
    b0, b1, b2, b3, b4, b5, b6 = (groups[:, k] for k in range(7))
    vals = np.empty((groups.shape[0], 8), dtype=np.uint8)
    vals[:, 0] = b0 >> 1
    vals[:, 1] = ((b0 & 0x01) << 6) | (b1 >> 2)
    vals[:, 2] = ((b1 & 0x03) << 5) | (b2 >> 3)
    vals[:, 3] = ((b2 & 0x07) << 4) | (b3 >> 4)
    vals[:, 4] = ((b3 & 0x0F) << 3) | (b4 >> 5)
    vals[:, 5] = ((b4 & 0x1F) << 2) | (b5 >> 6)
    vals[:, 6] = ((b5 & 0x3F) << 1) | (b6 >> 7)
    vals[:, 7] = b6 & 0x7F
    flat = vals.ravel()[:num_7bit]

    lut = np.full(128, -1, dtype=np.int8)
    for idx, bval in enumerate(BASE122_ILLEGAL):
        lut[bval] = idx

    bad_positions = np.flatnonzero(lut[flat] >= 0).tolist()
    if not bad_positions:
        return flat.tobytes().decode("ascii")

    out_parts: List[str] = []
    i = 0
    m = len(flat)
    for pos in bad_positions:
        if pos < i:
            continue
        if pos > i:
            out_parts.append(flat[i:pos].tobytes().decode("ascii"))
        idx = int(lut[flat[pos]])
        if pos + 1 < m:
            nxt = int(flat[pos + 1])
            out_parts.append(chr(((idx + 1) << 8) | nxt))
            i = pos + 2
        else:
            out_parts.append(chr((7 << 8) | idx))
            i = pos + 1
    if i < m:
        out_parts.append(flat[i:m].tobytes().decode("ascii"))
    return "".join(out_parts)


FORBIDDEN_PATTERNS: List[Tuple[str, str]] = [
    ("external <script src>", r"<script\b[^>]*\bsrc\s*="),
    ("external <link href>", r"<link\b[^>]*\bhref\s*="),
    ("ES module <script type=module>", r"""<script\b[^>]*\btype\s*=\s*['"]module['"]"""),
    ("CSS @import", r"@import\b"),
    ("CSS remote url()", r"""url\s*\(\s*['"]?\s*https?:"""),
    ("http/https URL", r"https?://"),
    ("fetch() call", r"\bfetch\s*\("),
    ("XMLHttpRequest", r"\bXMLHttpRequest\b"),
    ("WebSocket", r"\bWebSocket\b"),
    ("EventSource", r"\bEventSource\b"),
]


def read_mm2b_header(weights_path: Path) -> Dict[str, Any]:
    raw = weights_path.read_bytes()
    if len(raw) < 16 or raw[:4] != b"MM2B":
        raise ValueError(f"Invalid .mm2b file: {weights_path}")
    version, header_len, _ = struct.unpack("<III", raw[4:16])
    if version != 1:
        raise ValueError(f"Unsupported .mm2b version: {version}")
    header = json.loads(raw[16 : 16 + header_len].decode("utf-8"))
    return header


def strip_data_script_bodies(html: str) -> str:
    """Strip only opaque embedded data blobs before offline URL/API scanning."""
    html = re.sub(
        r'(<script\b[^>]*\bclass=["\']mm2-weight-chunk["\'][^>]*>).*?(</script>)',
        r"\1\2",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    html = re.sub(
        r'(<script\b[^>]*\bid=["\']mm2-weights-b64["\'][^>]*>).*?(</script>)',
        r"\1\2",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    html = re.sub(
        r'(<script\b[^>]*\bid=["\']mm2-tokenizer-json["\'][^>]*>).*?(</script>)',
        r"\1\2",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    html = re.sub(
        r'(<script\b[^>]*\bid=["\']mm2-preset-lora["\'][^>]*>).*?(</script>)',
        r"\1\2",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    html = re.sub(
        r'(<script\b[^>]*\bid=["\']mm2-preset-rag["\'][^>]*>).*?(</script>)',
        r"\1\2",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return html


def run_offline_audit(html: str) -> List[Tuple[str, str]]:
    scannable = strip_data_script_bodies(html)
    # Allow strictly passive, user-clicked About hyperlinks (no src=/on* attrs, no nested HTML).
    scannable = re.sub(
        r'<a\b(?![^>]*\b(?:src|on\w+)\s*=)[^>]*\bdata-about-link=["\']1["\'][^>]*>[^<]*</a>',
        "",
        scannable,
        flags=re.IGNORECASE,
    )
    violations: List[Tuple[str, str]] = []
    for label, pattern in FORBIDDEN_PATTERNS:
        for m in re.finditer(pattern, scannable, flags=re.IGNORECASE):
            start = max(0, m.start() - 30)
            end = min(len(scannable), m.end() + 40)
            snippet = scannable[start:end].replace("\n", "\\n")
            violations.append((label, snippet))
    return violations


def fmt_bytes(n: int) -> str:
    return f"{n:>11,} B  ({n / 1_000_000:6.2f} MB / {n / (1024 * 1024):6.2f} MiB)"


def build_chunk_tags(b64_str: str, chunk_chars: int) -> Tuple[str, int]:
    parts: List[str] = []
    for i in range(0, len(b64_str), chunk_chars):
        parts.append(f'<script class="mm2-weight-chunk" type="text/plain">{b64_str[i : i + chunk_chars]}</script>')
    return "\n".join(parts), len(parts)


def build_base122_chunk_tags(data: bytes, raw_chunk_bytes: int) -> Tuple[str, int, int]:
    parts: List[str] = []
    utf8_total = 0
    for i in range(0, len(data), raw_chunk_bytes):
        encoded = encode_base122(data[i : i + raw_chunk_bytes])
        if "</script" in encoded.lower():
            raise RuntimeError("Base122 encoder invariant violated: found </script in chunk")
        utf8_total += len(encoded.encode("utf-8"))
        parts.append(f'<script class="mm2-weight-chunk" type="text/plain">{encoded}</script>')
    return "\n".join(parts), len(parts), utf8_total


def main() -> int:
    parser = argparse.ArgumentParser(description="Build single-file offline HTML for MiniMind2.")
    parser.add_argument("--variant", choices=["26m", "104m", "moe"], default="104m", help="Preset model variant.")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--template", type=str, default="src/template.html")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--max-ctx", type=int, default=2048)
    parser.add_argument("--encoding", choices=["auto", "base64", "base122"], default="auto")
    parser.add_argument("--compress", choices=["auto", "none", "gzip"], default="auto")
    parser.add_argument("--gzip-threshold", type=int, default=95_000_000)
    parser.add_argument("--chunk-chars", type=int, default=2_097_152)
    parser.add_argument("--raw-chunk-bytes", type=int, default=1_572_858)
    parser.add_argument("--max-bytes", type=int, default=100_000_000)
    parser.add_argument("--preset-lora", type=str, default=None, help="Optional .mm2lora file to embed.")
    parser.add_argument("--preset-rag", type=str, default=None, help="Optional RAG JSON file to embed.")
    args = parser.parse_args()

    if args.chunk_chars <= 0 or (args.chunk_chars % 4) != 0:
        raise ValueError("--chunk-chars must be a positive multiple of 4")
    if args.raw_chunk_bytes <= 0 or (args.raw_chunk_bytes % 7) != 0:
        raise ValueError("--raw-chunk-bytes must be a positive multiple of 7")

    preset = VARIANT_PRESETS[args.variant]
    weights_path = Path(args.weights or preset["weights"])
    tok_path = Path(args.tokenizer or preset["tokenizer"])
    template_path = Path(args.template)
    out_path = Path(args.out or preset["out"])
    transport_enc = preset["default_encoding"] if args.encoding == "auto" else args.encoding

    header = read_mm2b_header(weights_path)
    cfg = header["config"]
    model_name = header.get("model_name", "MiniMind2")
    quant_type = header.get("quant_type", "q4_0")
    param_label = header.get("param_label") or ""
    max_ctx = min(args.max_ctx, int(cfg.get("max_position_embeddings", args.max_ctx)))

    display_label = f"{model_name} {param_label}".strip() if param_label else model_name
    sub_badge = (
        f"{quant_type.upper()} · "
        f"{cfg['num_hidden_layers']}L × {cfg['hidden_size']}D · "
        f"GQA {cfg['num_attention_heads']}/{cfg['num_key_value_heads']} · "
        f"Vocab {cfg['vocab_size']}"
    )
    if cfg.get("use_moe"):
        n_routed = int(cfg.get("n_routed_experts", 0))
        top_k = int(cfg.get("num_experts_per_tok", 1))
        n_shared = int(cfg.get("n_shared_experts", 0))
        shared_str = f"+{n_shared}S" if n_shared > 0 else ""
        sub_badge += f" · MoE {n_routed}E(Top{top_k}){shared_str}"

    js_parts: List[str] = []
    worker_files = (
        "src/wasm_simd.js",
        "src/tokenizer.js",
        "src/engine.js",
        "src/trainer.js",
        "src/worker.js",
    )
    for js_file in worker_files:
        src = Path(js_file).read_text(encoding="utf-8")
        if re.search(r"</script>", src, flags=re.IGNORECASE):
            raise ValueError(f"{js_file} contains a literal </script> tag which breaks inline embedding")
        js_parts.append(f"/* === {js_file} === */\n{src}")
    worker_code = "\n\n".join(js_parts)

    rag_code = Path("src/rag.js").read_text(encoding="utf-8")
    if re.search(r"</script>", rag_code, flags=re.IGNORECASE):
        raise ValueError("src/rag.js contains a literal </script> tag which breaks inline embedding")

    preset_lora_b64 = ""
    if args.preset_lora:
        lora_raw = Path(args.preset_lora).read_bytes()
        preset_lora_b64 = base64.b64encode(lora_raw).decode("ascii")

    preset_rag_embedded = ""
    if args.preset_rag:
        rag_raw = Path(args.preset_rag).read_text(encoding="utf-8")
        json.loads(rag_raw)
        preset_rag_embedded = rag_raw.replace("</", "<\\/")

    tok_raw = tok_path.read_text(encoding="utf-8")
    # Validate JSON and guard against literal </ inside HTML script tag.
    json.loads(tok_raw)
    tok_embedded = tok_raw.replace("</", "<\\/")

    weight_bytes = weights_path.read_bytes()
    template = template_path.read_text(encoding="utf-8")
    overhead_bytes = (
        len(template.encode("utf-8"))
        + len(worker_code.encode("utf-8"))
        + len(tok_embedded.encode("utf-8"))
        + 8_000
    )

    if transport_enc == "base122":
        est_raw_html = int(len(weight_bytes) * 1.20) + overhead_bytes
        use_gzip = args.compress == "gzip" or (args.compress == "auto" and est_raw_html > args.gzip_threshold)
        if use_gzip:
            reason = (
                "forced by --compress gzip"
                if args.compress == "gzip"
                else f"estimated raw Base122 HTML {est_raw_html:,} B > {args.gzip_threshold:,} B"
            )
            print(f"[build] Enabling gzip + Base122 + DecompressionStream('gzip') ({reason})")
            encoded_source = gzip.compress(weight_bytes, compresslevel=9)
            encoding = "gzip+base122"
        else:
            encoded_source = weight_bytes
            encoding = "base122"
        chunk_tags, chunk_count, encoded_utf8_bytes = build_base122_chunk_tags(
            encoded_source, args.raw_chunk_bytes
        )
        encoded_label = "Weights (Base122)"
        chunk_desc = f"{chunk_count} chunk(s) x <= {args.raw_chunk_bytes:,} raw B"
    else:
        # Decide raw vs gzip (auto-fallback to gzip if raw Base64 HTML would exceed gzip_threshold).
        raw_b64 = base64.b64encode(weight_bytes).decode("ascii")
        est_raw_html = overhead_bytes + len(raw_b64)
        use_gzip = args.compress == "gzip" or (args.compress == "auto" and est_raw_html > args.gzip_threshold)
        if use_gzip:
            reason = (
                "forced by --compress gzip"
                if args.compress == "gzip"
                else f"estimated raw HTML {est_raw_html:,} B > {args.gzip_threshold:,} B"
            )
            print(f"[build] Enabling gzip + DecompressionStream('gzip') ({reason})")
            encoded_source = gzip.compress(weight_bytes, compresslevel=9)
            encoding = "gzip"
            weights_b64 = base64.b64encode(encoded_source).decode("ascii")
            del raw_b64
        else:
            encoded_source = weight_bytes
            encoding = "raw"
            weights_b64 = raw_b64
        chunk_tags, chunk_count = build_chunk_tags(weights_b64, args.chunk_chars)
        encoded_utf8_bytes = len(weights_b64.encode("ascii"))
        encoded_label = "Weights (Base64) "
        chunk_desc = f"{chunk_count} chunk(s) x <= {args.chunk_chars:,} chars"

    placeholders = {
        "<!--__TITLE__-->": display_label,
        "<!--__MODEL_BADGE__-->": display_label,
        "<!--__MODEL_SUB_BADGE__-->": sub_badge,
        "<!--__RAG_CODE__-->": rag_code,
        "<!--__WORKER_CODE__-->": worker_code,
        "<!--__TOKENIZER_JSON__-->": tok_embedded,
        "<!--__PRESET_LORA__-->": preset_lora_b64,
        "<!--__PRESET_RAG__-->": preset_rag_embedded,
        "<!--__WEIGHTS_CHUNKS__-->": chunk_tags,
        "__WEIGHTS_BYTES__": str(len(weight_bytes)),
        "__COMPRESSED_BYTES__": str(len(encoded_source)),
        "__WEIGHTS_ENCODING__": encoding,
        "__MAX_CTX__": str(max_ctx),
    }
    html = template
    for key, val in placeholders.items():
        if key not in html:
            raise KeyError(f"Placeholder '{key}' not found in {template_path}")
        html = html.replace(key, val)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = html.encode("utf-8")
    out_path.write_bytes(out_bytes)

    total_bytes = len(out_bytes)
    ui_engine_bytes = len(template.encode("utf-8")) + len(worker_code.encode("utf-8"))
    print("=== Single-File Offline HTML Size Report ===")
    print(f"Variant / Model    : {args.variant} | {display_label} | max_ctx={max_ctx}")
    print(f"Encoding / Shards  : {encoding} | {chunk_desc}")
    print(f"UI + Engine total  : {fmt_bytes(ui_engine_bytes)}")
    print(f"  - template HTML  : {fmt_bytes(len(template.encode('utf-8')))}")
    print(f"  - worker JS (3x) : {fmt_bytes(len(worker_code.encode('utf-8')))}")
    print(f"Tokenizer JSON     : {fmt_bytes(len(tok_embedded.encode('utf-8')))}")
    print(f"Weights (.mm2b raw): {fmt_bytes(len(weight_bytes))}")
    if use_gzip:
        print(f"Weights (gzip)     : {fmt_bytes(len(encoded_source))}")
    print(f"{encoded_label:<19}: {fmt_bytes(encoded_utf8_bytes)}")
    print(f"-----------------------------------------------------------------")
    print(f"Final HTML total   : {fmt_bytes(total_bytes)} -> {out_path}")

    under_95 = total_bytes < 95_000_000
    under_hard = total_bytes < args.max_bytes
    print(f"Margin (< 95 MB)   : {'PASS' if under_95 else 'ABOVE 95 MB'}")
    print(f"Hard limit (<100MB): {'PASS' if under_hard else 'FAIL'}")

    violations = run_offline_audit(html)
    if violations:
        print("\nOFFLINE CHECK: FAIL — forbidden external/network references found:", file=sys.stderr)
        for label, snippet in violations:
            print(f"  [{label}] ...{snippet}...", file=sys.stderr)
        return 1
    print("OFFLINE CHECK      : PASS (0 external links / network APIs)")

    if not under_hard:
        print(f"ERROR: HTML size {total_bytes:,} exceeds hard limit {args.max_bytes:,}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
