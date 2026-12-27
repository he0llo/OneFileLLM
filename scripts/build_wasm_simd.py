#!/usr/bin/env python3
"""
Zero-dependency pure-Python WebAssembly SIMD128 binary generator for OneFileLLM.

Generates a compact (~4-6 KB) WASM module implementing 10 quantized/FP32 matrix
kernels (forward & transpose, single-vector & 4-token batched) and emits the
UMD wrapper src/wasm_simd.js.

Built-in self-test validates the binary in Node.js, checks numerical accuracy
against a pure JS reference implementation (< 1e-4 max abs error), and prints
the measured speedup.
"""

from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

I32 = 0x7F
F32 = 0x7D
V128 = 0x7B
VOID = 0x40


def uleb(n: int) -> bytes:
    if n < 0:
        raise ValueError(f"uleb expects non-negative int, got {n}")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and (b & 0x40) == 0) or (n == -1 and (b & 0x40) != 0):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def vec_bytes(items: Sequence[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb(len(payload)) + payload


def enc_name(name: str) -> bytes:
    b = name.encode("utf-8")
    return uleb(len(b)) + b


class FuncBuilder:
    def __init__(self, params: Sequence[int], results: Sequence[int] = ()) -> None:
        self.params = list(params)
        self.results = list(results)
        self.locals: List[int] = []
        self.code = bytearray()

    def add_local(self, valtype: int) -> int:
        idx = len(self.params) + len(self.locals)
        self.locals.append(valtype)
        return idx

    def emit(self, *bs: int) -> None:
        self.code.extend(bs)

    def emit_bytes(self, data: bytes) -> None:
        self.code.extend(data)

    # Locals
    def local_get(self, i: int) -> None:
        self.code.append(0x20)
        self.code.extend(uleb(i))

    def local_set(self, i: int) -> None:
        self.code.append(0x21)
        self.code.extend(uleb(i))

    def local_tee(self, i: int) -> None:
        self.code.append(0x22)
        self.code.extend(uleb(i))

    # Constants
    def i32_const(self, v: int) -> None:
        self.code.append(0x41)
        self.code.extend(sleb(v))

    def f32_const(self, v: float) -> None:
        self.code.append(0x43)
        self.code.extend(struct.pack("<f", v))

    def v128_const_bytes(self, raw16: bytes) -> None:
        assert len(raw16) == 16
        self.code.extend((0xFD, 0x0C))
        self.code.extend(raw16)

    def v128_splat_i8_const(self, v: int) -> None:
        self.v128_const_bytes(bytes([v & 0xFF] * 16))

    def v128_zero(self) -> None:
        self.v128_const_bytes(b"\x00" * 16)

    # Control
    def block(self) -> None:
        self.code.extend((0x02, VOID))

    def loop(self) -> None:
        self.code.extend((0x03, VOID))

    def if_(self) -> None:
        self.code.extend((0x04, VOID))

    def else_(self) -> None:
        self.code.append(0x05)

    def end(self) -> None:
        self.code.append(0x0B)

    def br(self, depth: int) -> None:
        self.code.append(0x0C)
        self.code.extend(uleb(depth))

    def br_if(self, depth: int) -> None:
        self.code.append(0x0D)
        self.code.extend(uleb(depth))

    # Memory (align=0 for safety with arbitrary .mm2b offsets)
    def f32_load(self, off: int = 0) -> None:
        self.code.extend((0x2A, 0x00))
        self.code.extend(uleb(off))

    def f32_store(self, off: int = 0) -> None:
        self.code.extend((0x38, 0x00))
        self.code.extend(uleb(off))

    def i32_load16_u(self, off: int = 0) -> None:
        self.code.extend((0x2F, 0x00))
        self.code.extend(uleb(off))

    def v128_load(self, off: int = 0) -> None:
        self.code.extend((0xFD, 0x00, 0x00))
        self.code.extend(uleb(off))

    def v128_store(self, off: int = 0) -> None:
        self.code.extend((0xFD, 0x0B, 0x00))
        self.code.extend(uleb(off))

    # Scalar ops
    def i32_eq(self) -> None:
        self.code.append(0x46)

    def i32_lt_u(self) -> None:
        self.code.append(0x49)

    def i32_ge_u(self) -> None:
        self.code.append(0x4F)

    def i32_add(self) -> None:
        self.code.append(0x6A)

    def i32_sub(self) -> None:
        self.code.append(0x6B)

    def i32_mul(self) -> None:
        self.code.append(0x6C)

    def i32_and(self) -> None:
        self.code.append(0x71)

    def i32_shl(self) -> None:
        self.code.append(0x74)

    def i32_shr_u(self) -> None:
        self.code.append(0x76)

    def f32_eq(self) -> None:
        self.code.append(0x5B)

    def f32_ne(self) -> None:
        self.code.append(0x5C)

    def f32_add(self) -> None:
        self.code.append(0x92)

    def f32_mul(self) -> None:
        self.code.append(0x94)

    # SIMD ops
    def fd(self, opcode: int) -> None:
        self.code.append(0xFD)
        self.code.extend(uleb(opcode))

    def i8x16_shuffle(self, lanes: Sequence[int]) -> None:
        assert len(lanes) == 16
        self.fd(13)
        self.code.extend(bytes(lanes))

    def f32x4_splat(self) -> None:
        self.fd(19)

    def f32x4_extract_lane(self, lane: int) -> None:
        self.fd(31)
        self.code.append(lane)

    def v128_and(self) -> None:
        self.fd(78)

    def i8x16_shr_u(self) -> None:
        self.fd(109)

    def i8x16_sub(self) -> None:
        self.fd(113)

    def i16x8_extend_low_i8x16_s(self) -> None:
        self.fd(135)

    def i16x8_extend_high_i8x16_s(self) -> None:
        self.fd(136)

    def i32x4_extend_low_i16x8_s(self) -> None:
        self.fd(167)

    def i32x4_extend_high_i16x8_s(self) -> None:
        self.fd(168)

    def f32x4_add(self) -> None:
        self.fd(228)

    def f32x4_mul(self) -> None:
        self.fd(230)

    def f32x4_convert_i32x4_s(self) -> None:
        self.fd(250)

    # Helpers
    def emit_load_fp16_scale(self, s_ptr: int, fp16_ptr: int) -> None:
        """Push f32 scale read from uint16 at s_ptr via fp16 LUT at fp16_ptr."""
        self.local_get(s_ptr)
        self.i32_load16_u(0)
        self.i32_const(2)
        self.i32_shl()
        self.local_get(fp16_ptr)
        self.i32_add()
        self.f32_load(0)

    def emit_hsum_f32x4(self, vec_local: int) -> None:
        """Push horizontal sum of 4 lanes in vec_local as f32."""
        self.local_get(vec_local)
        self.f32x4_extract_lane(0)
        self.local_get(vec_local)
        self.f32x4_extract_lane(1)
        self.f32_add()
        self.local_get(vec_local)
        self.f32x4_extract_lane(2)
        self.f32_add()
        self.local_get(vec_local)
        self.f32x4_extract_lane(3)
        self.f32_add()

    def emit_unpack_i8x16_to_4f32x4(self, w_i8: int, lo16: int, hi16: int, dst4: Sequence[int]) -> None:
        """Convert signed i8x16 local w_i8 into 4 f32x4 locals dst4[0..3]."""
        self.local_get(w_i8)
        self.i16x8_extend_low_i8x16_s()
        self.local_tee(lo16)
        self.i32x4_extend_low_i16x8_s()
        self.f32x4_convert_i32x4_s()
        self.local_set(dst4[0])

        self.local_get(lo16)
        self.i32x4_extend_high_i16x8_s()
        self.f32x4_convert_i32x4_s()
        self.local_set(dst4[1])

        self.local_get(w_i8)
        self.i16x8_extend_high_i8x16_s()
        self.local_tee(hi16)
        self.i32x4_extend_low_i16x8_s()
        self.f32x4_convert_i32x4_s()
        self.local_set(dst4[2])

        self.local_get(hi16)
        self.i32x4_extend_high_i16x8_s()
        self.f32x4_convert_i32x4_s()
        self.local_set(dst4[3])

    def emit_zero_f32_array(self, ptr_param: int, count_local: int) -> None:
        """Zero count_local float32 values starting at ptr_param."""
        i = self.add_local(I32)
        end4 = self.add_local(I32)
        self.local_get(count_local)
        self.i32_const(~3)
        self.i32_and()
        self.local_set(end4)
        self.i32_const(0)
        self.local_set(i)

        self.block()
        self.loop()
        self.local_get(i)
        self.local_get(end4)
        self.i32_ge_u()
        self.br_if(1)
        self.local_get(ptr_param)
        self.local_get(i)
        self.i32_const(2)
        self.i32_shl()
        self.i32_add()
        self.v128_zero()
        self.v128_store(0)
        self.local_get(i)
        self.i32_const(4)
        self.i32_add()
        self.local_set(i)
        self.br(0)
        self.end()
        self.end()

        self.block()
        self.loop()
        self.local_get(i)
        self.local_get(count_local)
        self.i32_ge_u()
        self.br_if(1)
        self.local_get(ptr_param)
        self.local_get(i)
        self.i32_const(2)
        self.i32_shl()
        self.i32_add()
        self.f32_const(0.0)
        self.f32_store(0)
        self.local_get(i)
        self.i32_const(1)
        self.i32_add()
        self.local_set(i)
        self.br(0)
        self.end()
        self.end()

    def build_body(self) -> bytes:
        # Run-length encode locals
        groups: List[Tuple[int, int]] = []
        for vt in self.locals:
            if groups and groups[-1][0] == vt:
                groups[-1] = (vt, groups[-1][1] + 1)
            else:
                groups.append((vt, 1))
        body = bytearray()
        body.extend(uleb(len(groups)))
        for vt, cnt in groups:
            body.extend(uleb(cnt))
            body.append(vt)
        body.extend(self.code)
        body.append(0x0B)  # end of function
        return uleb(len(body)) + bytes(body)


SHUF_LO_HI_0_15 = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]
SHUF_LO_HI_16_31 = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31]


def emit_dot_i8x16(fb: FuncBuilder, acc: int, w_i8: int, x_ptr: int, x_off_base: int, lo16: int, hi16: int) -> None:
    """Accumulate dot product of signed i8x16 w_i8 with 16 floats at x_ptr + x_off_base into acc (f32x4)."""
    # low 8 bytes
    fb.local_get(w_i8)
    fb.i16x8_extend_low_i8x16_s()
    fb.local_tee(lo16)
    fb.i32x4_extend_low_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(x_ptr)
    fb.v128_load(x_off_base)
    fb.f32x4_mul()
    fb.local_get(acc)
    fb.f32x4_add()
    fb.local_set(acc)

    fb.local_get(lo16)
    fb.i32x4_extend_high_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(x_ptr)
    fb.v128_load(x_off_base + 16)
    fb.f32x4_mul()
    fb.local_get(acc)
    fb.f32x4_add()
    fb.local_set(acc)

    # high 8 bytes
    fb.local_get(w_i8)
    fb.i16x8_extend_high_i8x16_s()
    fb.local_tee(hi16)
    fb.i32x4_extend_low_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(x_ptr)
    fb.v128_load(x_off_base + 32)
    fb.f32x4_mul()
    fb.local_get(acc)
    fb.f32x4_add()
    fb.local_set(acc)

    fb.local_get(hi16)
    fb.i32x4_extend_high_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(x_ptr)
    fb.v128_load(x_off_base + 48)
    fb.f32x4_mul()
    fb.local_get(acc)
    fb.f32x4_add()
    fb.local_set(acc)


def emit_axpy_i8x16(fb: FuncBuilder, sv: int, w_i8: int, dx_ptr: int, off_base: int, lo16: int, hi16: int) -> None:
    """dx[off_base..+64] += sv * float32(w_i8)."""
    fb.local_get(w_i8)
    fb.i16x8_extend_low_i8x16_s()
    fb.local_tee(lo16)
    fb.i32x4_extend_low_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(sv)
    fb.f32x4_mul()
    fb.local_get(dx_ptr)
    fb.v128_load(off_base)
    fb.f32x4_add()
    fb.local_set(lo16)  # reuse? No, lo16 is v128! Wait we need store: push ptr BEFORE value!

    # Reset — use clean stack order below (caller passes a tmp v128)


def emit_axpy_i8x16_clean(
    fb: FuncBuilder, sv: int, w_i8: int, dx_ptr: int, off_base: int, lo16: int, hi16: int
) -> None:
    # 0..3
    fb.local_get(dx_ptr)
    fb.local_get(dx_ptr)
    fb.v128_load(off_base)
    fb.local_get(w_i8)
    fb.i16x8_extend_low_i8x16_s()
    fb.local_tee(lo16)
    fb.i32x4_extend_low_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(sv)
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.v128_store(off_base)
    # 4..7
    fb.local_get(dx_ptr)
    fb.local_get(dx_ptr)
    fb.v128_load(off_base + 16)
    fb.local_get(lo16)
    fb.i32x4_extend_high_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(sv)
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.v128_store(off_base + 16)
    # 8..11
    fb.local_get(dx_ptr)
    fb.local_get(dx_ptr)
    fb.v128_load(off_base + 32)
    fb.local_get(w_i8)
    fb.i16x8_extend_high_i8x16_s()
    fb.local_tee(hi16)
    fb.i32x4_extend_low_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(sv)
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.v128_store(off_base + 32)
    # 12..15
    fb.local_get(dx_ptr)
    fb.local_get(dx_ptr)
    fb.v128_load(off_base + 48)
    fb.local_get(hi16)
    fb.i32x4_extend_high_i16x8_s()
    fb.f32x4_convert_i32x4_s()
    fb.local_get(sv)
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.v128_store(off_base + 48)


def emit_unpack_q4_block(fb: FuncBuilder, q_ptr: int, w0: int, w1: int, tmp_lo: int, tmp_hi: int) -> None:
    """Load 16 packed bytes from q_ptr into signed i8x16 w0 (0..15) and w1 (16..31)."""
    fb.local_get(q_ptr)
    fb.v128_load(0)
    fb.local_tee(w0)
    fb.v128_splat_i8_const(0x0F)
    fb.v128_and()
    fb.v128_splat_i8_const(8)
    fb.i8x16_sub()
    fb.local_set(tmp_lo)

    fb.local_get(w0)
    fb.i32_const(4)
    fb.i8x16_shr_u()
    fb.v128_splat_i8_const(8)
    fb.i8x16_sub()
    fb.local_set(tmp_hi)

    fb.local_get(tmp_lo)
    fb.local_get(tmp_hi)
    fb.i8x16_shuffle(SHUF_LO_HI_0_15)
    fb.local_set(w0)

    fb.local_get(tmp_lo)
    fb.local_get(tmp_hi)
    fb.i8x16_shuffle(SHUF_LO_HI_16_31)
    fb.local_set(w1)


def build_matvec_q(is_q4: bool) -> FuncBuilder:
    # (out_ptr, x_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols)
    fb = FuncBuilder([I32, I32, I32, I32, I32, I32, I32])
    out_ptr, x_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols = range(7)
    r = fb.add_local(I32)
    g = fb.add_local(I32)
    bpr = fb.add_local(I32)
    xp = fb.add_local(I32)
    sum_v = fb.add_local(V128)
    acc = fb.add_local(V128)
    w0 = fb.add_local(V128)
    w1 = fb.add_local(V128)
    lo16 = fb.add_local(V128)
    hi16 = fb.add_local(V128)

    fb.local_get(cols)
    fb.i32_const(5)
    fb.i32_shr_u()
    fb.local_set(bpr)

    fb.i32_const(0)
    fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r)
    fb.local_get(rows)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.v128_zero()
    fb.local_set(sum_v)
    fb.local_get(x_ptr)
    fb.local_set(xp)
    fb.i32_const(0)
    fb.local_set(g)

    fb.block()
    fb.loop()
    fb.local_get(g)
    fb.local_get(bpr)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.v128_zero()
    fb.local_set(acc)
    if is_q4:
        emit_unpack_q4_block(fb, q_ptr, w0, w1, lo16, hi16)
        fb.local_get(q_ptr)
        fb.i32_const(16)
        fb.i32_add()
        fb.local_set(q_ptr)
    else:
        fb.local_get(q_ptr)
        fb.v128_load(0)
        fb.local_set(w0)
        fb.local_get(q_ptr)
        fb.v128_load(16)
        fb.local_set(w1)
        fb.local_get(q_ptr)
        fb.i32_const(32)
        fb.i32_add()
        fb.local_set(q_ptr)

    emit_dot_i8x16(fb, acc, w0, xp, 0, lo16, hi16)
    emit_dot_i8x16(fb, acc, w1, xp, 64, lo16, hi16)

    fb.local_get(sum_v)
    fb.local_get(acc)
    fb.emit_load_fp16_scale(s_ptr, fp16_ptr)
    fb.f32x4_splat()
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.local_set(sum_v)

    fb.local_get(s_ptr)
    fb.i32_const(2)
    fb.i32_add()
    fb.local_set(s_ptr)
    fb.local_get(xp)
    fb.i32_const(128)
    fb.i32_add()
    fb.local_set(xp)
    fb.local_get(g)
    fb.i32_const(1)
    fb.i32_add()
    fb.local_set(g)
    fb.br(0)
    fb.end()
    fb.end()

    fb.local_get(out_ptr)
    fb.emit_hsum_f32x4(sum_v)
    fb.f32_store(0)

    fb.local_get(out_ptr)
    fb.i32_const(4)
    fb.i32_add()
    fb.local_set(out_ptr)
    fb.local_get(r)
    fb.i32_const(1)
    fb.i32_add()
    fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def build_matvec_t_q(is_q4: bool) -> FuncBuilder:
    # (dx_ptr, dy_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols)
    fb = FuncBuilder([I32, I32, I32, I32, I32, I32, I32])
    dx_ptr, dy_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols = range(7)
    r = fb.add_local(I32)
    g = fb.add_local(I32)
    bpr = fb.add_local(I32)
    dxp = fb.add_local(I32)
    dy_val = fb.add_local(F32)
    sv = fb.add_local(V128)
    w0 = fb.add_local(V128)
    w1 = fb.add_local(V128)
    lo16 = fb.add_local(V128)
    hi16 = fb.add_local(V128)

    fb.emit_zero_f32_array(dx_ptr, cols)
    fb.local_get(cols)
    fb.i32_const(5)
    fb.i32_shr_u()
    fb.local_set(bpr)

    q_row_bytes = 16 if is_q4 else 32
    fb.i32_const(0)
    fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r)
    fb.local_get(rows)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.local_get(dy_ptr)
    fb.f32_load(0)
    fb.local_tee(dy_val)
    fb.f32_const(0.0)
    fb.f32_ne()
    fb.if_()
    fb.local_get(dx_ptr)
    fb.local_set(dxp)
    fb.i32_const(0)
    fb.local_set(g)

    fb.block()
    fb.loop()
    fb.local_get(g)
    fb.local_get(bpr)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.local_get(dy_val)
    fb.emit_load_fp16_scale(s_ptr, fp16_ptr)
    fb.f32_mul()
    fb.f32x4_splat()
    fb.local_set(sv)

    if is_q4:
        emit_unpack_q4_block(fb, q_ptr, w0, w1, lo16, hi16)
        fb.local_get(q_ptr)
        fb.i32_const(16)
        fb.i32_add()
        fb.local_set(q_ptr)
    else:
        fb.local_get(q_ptr)
        fb.v128_load(0)
        fb.local_set(w0)
        fb.local_get(q_ptr)
        fb.v128_load(16)
        fb.local_set(w1)
        fb.local_get(q_ptr)
        fb.i32_const(32)
        fb.i32_add()
        fb.local_set(q_ptr)

    emit_axpy_i8x16_clean(fb, sv, w0, dxp, 0, lo16, hi16)
    emit_axpy_i8x16_clean(fb, sv, w1, dxp, 64, lo16, hi16)

    fb.local_get(s_ptr)
    fb.i32_const(2)
    fb.i32_add()
    fb.local_set(s_ptr)
    fb.local_get(dxp)
    fb.i32_const(128)
    fb.i32_add()
    fb.local_set(dxp)
    fb.local_get(g)
    fb.i32_const(1)
    fb.i32_add()
    fb.local_set(g)
    fb.br(0)
    fb.end()
    fb.end()
    fb.else_()
    # Skip row when dy == 0
    fb.local_get(q_ptr)
    fb.local_get(bpr)
    fb.i32_const(q_row_bytes)
    fb.i32_mul()
    fb.i32_add()
    fb.local_set(q_ptr)
    fb.local_get(s_ptr)
    fb.local_get(bpr)
    fb.i32_const(1)
    fb.i32_shl()
    fb.i32_add()
    fb.local_set(s_ptr)
    fb.end()

    fb.local_get(dy_ptr)
    fb.i32_const(4)
    fb.i32_add()
    fb.local_set(dy_ptr)
    fb.local_get(r)
    fb.i32_const(1)
    fb.i32_add()
    fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def build_matmul4_q(is_q4: bool) -> FuncBuilder:
    # (out_ptr, x_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols)
    # x: [4, cols] row-major, out: [4, rows] row-major
    fb = FuncBuilder([I32, I32, I32, I32, I32, I32, I32])
    out_ptr, x_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols = range(7)
    r = fb.add_local(I32)
    g = fb.add_local(I32)
    bpr = fb.add_local(I32)
    cols_bytes = fb.add_local(I32)
    rows_bytes = fb.add_local(I32)
    xp0 = fb.add_local(I32)
    xp1 = fb.add_local(I32)
    xp2 = fb.add_local(I32)
    xp3 = fb.add_local(I32)
    sum0 = fb.add_local(V128)
    sum1 = fb.add_local(V128)
    sum2 = fb.add_local(V128)
    sum3 = fb.add_local(V128)
    acc0 = fb.add_local(V128)
    acc1 = fb.add_local(V128)
    acc2 = fb.add_local(V128)
    acc3 = fb.add_local(V128)
    sv = fb.add_local(V128)
    w0 = fb.add_local(V128)
    w1 = fb.add_local(V128)
    lo16 = fb.add_local(V128)
    hi16 = fb.add_local(V128)
    wf = [fb.add_local(V128) for _ in range(4)]

    fb.local_get(cols)
    fb.i32_const(5)
    fb.i32_shr_u()
    fb.local_set(bpr)

    fb.local_get(cols)
    fb.i32_const(2)
    fb.i32_shl()
    fb.local_set(cols_bytes)

    fb.local_get(rows)
    fb.i32_const(2)
    fb.i32_shl()
    fb.local_set(rows_bytes)

    fb.i32_const(0)
    fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r)
    fb.local_get(rows)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.v128_zero(); fb.local_set(sum0)
    fb.v128_zero(); fb.local_set(sum1)
    fb.v128_zero(); fb.local_set(sum2)
    fb.v128_zero(); fb.local_set(sum3)

    fb.local_get(x_ptr); fb.local_set(xp0)
    fb.local_get(x_ptr); fb.local_get(cols_bytes); fb.i32_add(); fb.local_tee(xp1)
    fb.local_get(cols_bytes); fb.i32_add(); fb.local_tee(xp2)
    fb.local_get(cols_bytes); fb.i32_add(); fb.local_set(xp3)

    fb.i32_const(0)
    fb.local_set(g)
    fb.block()
    fb.loop()
    fb.local_get(g)
    fb.local_get(bpr)
    fb.i32_ge_u()
    fb.br_if(1)

    fb.v128_zero(); fb.local_set(acc0)
    fb.v128_zero(); fb.local_set(acc1)
    fb.v128_zero(); fb.local_set(acc2)
    fb.v128_zero(); fb.local_set(acc3)

    if is_q4:
        emit_unpack_q4_block(fb, q_ptr, w0, w1, lo16, hi16)
        fb.local_get(q_ptr); fb.i32_const(16); fb.i32_add(); fb.local_set(q_ptr)
    else:
        fb.local_get(q_ptr); fb.v128_load(0); fb.local_set(w0)
        fb.local_get(q_ptr); fb.v128_load(16); fb.local_set(w1)
        fb.local_get(q_ptr); fb.i32_const(32); fb.i32_add(); fb.local_set(q_ptr)

    # First 16 weights -> unpack once, multiply by 4 tokens
    fb.emit_unpack_i8x16_to_4f32x4(w0, lo16, hi16, wf)
    for k in range(4):
        off = k * 16
        for xp, acc in ((xp0, acc0), (xp1, acc1), (xp2, acc2), (xp3, acc3)):
            fb.local_get(acc)
            fb.local_get(wf[k])
            fb.local_get(xp)
            fb.v128_load(off)
            fb.f32x4_mul()
            fb.f32x4_add()
            fb.local_set(acc)

    # Second 16 weights -> unpack once, multiply by 4 tokens
    fb.emit_unpack_i8x16_to_4f32x4(w1, lo16, hi16, wf)
    for k in range(4):
        off = 64 + k * 16
        for xp, acc in ((xp0, acc0), (xp1, acc1), (xp2, acc2), (xp3, acc3)):
            fb.local_get(acc)
            fb.local_get(wf[k])
            fb.local_get(xp)
            fb.v128_load(off)
            fb.f32x4_mul()
            fb.f32x4_add()
            fb.local_set(acc)

    fb.emit_load_fp16_scale(s_ptr, fp16_ptr)
    fb.f32x4_splat()
    fb.local_set(sv)
    for s_acc, acc in ((sum0, acc0), (sum1, acc1), (sum2, acc2), (sum3, acc3)):
        fb.local_get(s_acc)
        fb.local_get(acc)
        fb.local_get(sv)
        fb.f32x4_mul()
        fb.f32x4_add()
        fb.local_set(s_acc)

    fb.local_get(s_ptr); fb.i32_const(2); fb.i32_add(); fb.local_set(s_ptr)
    for xp in (xp0, xp1, xp2, xp3):
        fb.local_get(xp); fb.i32_const(128); fb.i32_add(); fb.local_set(xp)
    fb.local_get(g); fb.i32_const(1); fb.i32_add(); fb.local_set(g)
    fb.br(0)
    fb.end()
    fb.end()

    # Store out[t*rows + r]
    for t_idx, s_acc in enumerate((sum0, sum1, sum2, sum3)):
        fb.local_get(out_ptr)
        if t_idx > 0:
            fb.local_get(rows_bytes)
            if t_idx > 1:
                fb.i32_const(t_idx)
                fb.i32_mul()
            fb.i32_add()
        fb.emit_hsum_f32x4(s_acc)
        fb.f32_store(0)

    fb.local_get(out_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(out_ptr)
    fb.local_get(r); fb.i32_const(1); fb.i32_add(); fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def build_matmul4_t_q(is_q4: bool) -> FuncBuilder:
    # (dx_ptr, dy_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols)
    # dy: [4, rows] row-major, dx: [4, cols] row-major
    fb = FuncBuilder([I32, I32, I32, I32, I32, I32, I32])
    dx_ptr, dy_ptr, q_ptr, s_ptr, fp16_ptr, rows, cols = range(7)
    r = fb.add_local(I32)
    g = fb.add_local(I32)
    bpr = fb.add_local(I32)
    cols_bytes = fb.add_local(I32)
    rows_bytes = fb.add_local(I32)
    total_dx = fb.add_local(I32)
    dxp0 = fb.add_local(I32)
    dxp1 = fb.add_local(I32)
    dxp2 = fb.add_local(I32)
    dxp3 = fb.add_local(I32)
    d0 = fb.add_local(F32)
    d1 = fb.add_local(F32)
    d2 = fb.add_local(F32)
    d3 = fb.add_local(F32)
    scale_f = fb.add_local(F32)
    sv0 = fb.add_local(V128)
    sv1 = fb.add_local(V128)
    sv2 = fb.add_local(V128)
    sv3 = fb.add_local(V128)
    w0 = fb.add_local(V128)
    w1 = fb.add_local(V128)
    lo16 = fb.add_local(V128)
    hi16 = fb.add_local(V128)
    wf = [fb.add_local(V128) for _ in range(4)]

    fb.local_get(cols)
    fb.i32_const(2)
    fb.i32_shl()
    fb.local_tee(total_dx)
    fb.local_set(total_dx)
    fb.local_get(cols)
    fb.i32_const(4)
    fb.i32_mul()
    fb.local_set(total_dx)
    fb.emit_zero_f32_array(dx_ptr, total_dx)

    fb.local_get(cols); fb.i32_const(5); fb.i32_shr_u(); fb.local_set(bpr)
    fb.local_get(cols); fb.i32_const(2); fb.i32_shl(); fb.local_set(cols_bytes)
    fb.local_get(rows); fb.i32_const(2); fb.i32_shl(); fb.local_set(rows_bytes)
    q_row_bytes = 16 if is_q4 else 32

    fb.i32_const(0); fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r); fb.local_get(rows); fb.i32_ge_u(); fb.br_if(1)

    # Load dy[0..3, r]
    for t_idx, dloc in enumerate((d0, d1, d2, d3)):
        fb.local_get(dy_ptr)
        if t_idx > 0:
            fb.local_get(rows_bytes)
            if t_idx > 1:
                fb.i32_const(t_idx)
                fb.i32_mul()
            fb.i32_add()
        fb.f32_load(0)
        fb.local_set(dloc)

    # Skip row if all 4 dy are zero
    fb.local_get(d0); fb.f32_const(0.0); fb.f32_eq()
    fb.local_get(d1); fb.f32_const(0.0); fb.f32_eq()
    fb.i32_and()
    fb.local_get(d2); fb.f32_const(0.0); fb.f32_eq()
    fb.i32_and()
    fb.local_get(d3); fb.f32_const(0.0); fb.f32_eq()
    fb.i32_and()
    fb.if_()
    fb.local_get(q_ptr); fb.local_get(bpr); fb.i32_const(q_row_bytes); fb.i32_mul(); fb.i32_add(); fb.local_set(q_ptr)
    fb.local_get(s_ptr); fb.local_get(bpr); fb.i32_const(1); fb.i32_shl(); fb.i32_add(); fb.local_set(s_ptr)
    fb.else_()
    fb.local_get(dx_ptr); fb.local_set(dxp0)
    fb.local_get(dx_ptr); fb.local_get(cols_bytes); fb.i32_add(); fb.local_tee(dxp1)
    fb.local_get(cols_bytes); fb.i32_add(); fb.local_tee(dxp2)
    fb.local_get(cols_bytes); fb.i32_add(); fb.local_set(dxp3)
    fb.i32_const(0); fb.local_set(g)

    fb.block()
    fb.loop()
    fb.local_get(g); fb.local_get(bpr); fb.i32_ge_u(); fb.br_if(1)

    fb.emit_load_fp16_scale(s_ptr, fp16_ptr)
    fb.local_set(scale_f)
    for dloc, sv in ((d0, sv0), (d1, sv1), (d2, sv2), (d3, sv3)):
        fb.local_get(dloc); fb.local_get(scale_f); fb.f32_mul(); fb.f32x4_splat(); fb.local_set(sv)

    if is_q4:
        emit_unpack_q4_block(fb, q_ptr, w0, w1, lo16, hi16)
        fb.local_get(q_ptr); fb.i32_const(16); fb.i32_add(); fb.local_set(q_ptr)
    else:
        fb.local_get(q_ptr); fb.v128_load(0); fb.local_set(w0)
        fb.local_get(q_ptr); fb.v128_load(16); fb.local_set(w1)
        fb.local_get(q_ptr); fb.i32_const(32); fb.i32_add(); fb.local_set(q_ptr)

    fb.emit_unpack_i8x16_to_4f32x4(w0, lo16, hi16, wf)
    for k in range(4):
        off = k * 16
        for dxp, sv in ((dxp0, sv0), (dxp1, sv1), (dxp2, sv2), (dxp3, sv3)):
            fb.local_get(dxp)
            fb.local_get(dxp); fb.v128_load(off)
            fb.local_get(wf[k]); fb.local_get(sv); fb.f32x4_mul()
            fb.f32x4_add()
            fb.v128_store(off)

    fb.emit_unpack_i8x16_to_4f32x4(w1, lo16, hi16, wf)
    for k in range(4):
        off = 64 + k * 16
        for dxp, sv in ((dxp0, sv0), (dxp1, sv1), (dxp2, sv2), (dxp3, sv3)):
            fb.local_get(dxp)
            fb.local_get(dxp); fb.v128_load(off)
            fb.local_get(wf[k]); fb.local_get(sv); fb.f32x4_mul()
            fb.f32x4_add()
            fb.v128_store(off)

    fb.local_get(s_ptr); fb.i32_const(2); fb.i32_add(); fb.local_set(s_ptr)
    for dxp in (dxp0, dxp1, dxp2, dxp3):
        fb.local_get(dxp); fb.i32_const(128); fb.i32_add(); fb.local_set(dxp)
    fb.local_get(g); fb.i32_const(1); fb.i32_add(); fb.local_set(g)
    fb.br(0)
    fb.end()
    fb.end()
    fb.end()

    fb.local_get(dy_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(dy_ptr)
    fb.local_get(r); fb.i32_const(1); fb.i32_add(); fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def build_matvec_f32() -> FuncBuilder:
    # (out_ptr, x_ptr, w_ptr, rows, cols)
    fb = FuncBuilder([I32, I32, I32, I32, I32])
    out_ptr, x_ptr, w_ptr, rows, cols = range(5)
    r = fb.add_local(I32)
    c = fb.add_local(I32)
    cols4 = fb.add_local(I32)
    xp = fb.add_local(I32)
    acc = fb.add_local(V128)
    s = fb.add_local(F32)

    fb.local_get(cols); fb.i32_const(~3); fb.i32_and(); fb.local_set(cols4)
    fb.i32_const(0); fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r); fb.local_get(rows); fb.i32_ge_u(); fb.br_if(1)

    fb.v128_zero(); fb.local_set(acc)
    fb.local_get(x_ptr); fb.local_set(xp)
    fb.i32_const(0); fb.local_set(c)

    fb.block()
    fb.loop()
    fb.local_get(c); fb.local_get(cols4); fb.i32_ge_u(); fb.br_if(1)
    fb.local_get(acc)
    fb.local_get(w_ptr); fb.v128_load(0)
    fb.local_get(xp); fb.v128_load(0)
    fb.f32x4_mul()
    fb.f32x4_add()
    fb.local_set(acc)
    fb.local_get(w_ptr); fb.i32_const(16); fb.i32_add(); fb.local_set(w_ptr)
    fb.local_get(xp); fb.i32_const(16); fb.i32_add(); fb.local_set(xp)
    fb.local_get(c); fb.i32_const(4); fb.i32_add(); fb.local_set(c)
    fb.br(0)
    fb.end()
    fb.end()

    fb.emit_hsum_f32x4(acc)
    fb.local_set(s)

    fb.block()
    fb.loop()
    fb.local_get(c); fb.local_get(cols); fb.i32_ge_u(); fb.br_if(1)
    fb.local_get(s)
    fb.local_get(w_ptr); fb.f32_load(0)
    fb.local_get(xp); fb.f32_load(0)
    fb.f32_mul()
    fb.f32_add()
    fb.local_set(s)
    fb.local_get(w_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(w_ptr)
    fb.local_get(xp); fb.i32_const(4); fb.i32_add(); fb.local_set(xp)
    fb.local_get(c); fb.i32_const(1); fb.i32_add(); fb.local_set(c)
    fb.br(0)
    fb.end()
    fb.end()

    fb.local_get(out_ptr); fb.local_get(s); fb.f32_store(0)
    fb.local_get(out_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(out_ptr)
    fb.local_get(r); fb.i32_const(1); fb.i32_add(); fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def build_matvec_t_f32() -> FuncBuilder:
    # (dx_ptr, dy_ptr, w_ptr, rows, cols)
    fb = FuncBuilder([I32, I32, I32, I32, I32])
    dx_ptr, dy_ptr, w_ptr, rows, cols = range(5)
    r = fb.add_local(I32)
    c = fb.add_local(I32)
    cols4 = fb.add_local(I32)
    dxp = fb.add_local(I32)
    dv = fb.add_local(F32)
    sv = fb.add_local(V128)

    fb.emit_zero_f32_array(dx_ptr, cols)
    fb.local_get(cols); fb.i32_const(~3); fb.i32_and(); fb.local_set(cols4)
    fb.i32_const(0); fb.local_set(r)
    fb.block()
    fb.loop()
    fb.local_get(r); fb.local_get(rows); fb.i32_ge_u(); fb.br_if(1)

    fb.local_get(dy_ptr); fb.f32_load(0); fb.local_tee(dv); fb.f32_const(0.0); fb.f32_ne()
    fb.if_()
    fb.local_get(dv); fb.f32x4_splat(); fb.local_set(sv)
    fb.local_get(dx_ptr); fb.local_set(dxp)
    fb.i32_const(0); fb.local_set(c)

    fb.block()
    fb.loop()
    fb.local_get(c); fb.local_get(cols4); fb.i32_ge_u(); fb.br_if(1)
    fb.local_get(dxp)
    fb.local_get(dxp); fb.v128_load(0)
    fb.local_get(w_ptr); fb.v128_load(0)
    fb.local_get(sv); fb.f32x4_mul()
    fb.f32x4_add()
    fb.v128_store(0)
    fb.local_get(w_ptr); fb.i32_const(16); fb.i32_add(); fb.local_set(w_ptr)
    fb.local_get(dxp); fb.i32_const(16); fb.i32_add(); fb.local_set(dxp)
    fb.local_get(c); fb.i32_const(4); fb.i32_add(); fb.local_set(c)
    fb.br(0)
    fb.end()
    fb.end()

    fb.block()
    fb.loop()
    fb.local_get(c); fb.local_get(cols); fb.i32_ge_u(); fb.br_if(1)
    fb.local_get(dxp)
    fb.local_get(dxp); fb.f32_load(0)
    fb.local_get(w_ptr); fb.f32_load(0)
    fb.local_get(dv); fb.f32_mul()
    fb.f32_add()
    fb.f32_store(0)
    fb.local_get(w_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(w_ptr)
    fb.local_get(dxp); fb.i32_const(4); fb.i32_add(); fb.local_set(dxp)
    fb.local_get(c); fb.i32_const(1); fb.i32_add(); fb.local_set(c)
    fb.br(0)
    fb.end()
    fb.end()
    fb.else_()
    fb.local_get(w_ptr); fb.local_get(cols); fb.i32_const(2); fb.i32_shl(); fb.i32_add(); fb.local_set(w_ptr)
    fb.end()

    fb.local_get(dy_ptr); fb.i32_const(4); fb.i32_add(); fb.local_set(dy_ptr)
    fb.local_get(r); fb.i32_const(1); fb.i32_add(); fb.local_set(r)
    fb.br(0)
    fb.end()
    fb.end()
    return fb


def assemble_module() -> bytes:
    funcs: List[Tuple[str, FuncBuilder]] = [
        ("matvec_q8", build_matvec_q(False)),
        ("matvec_q4", build_matvec_q(True)),
        ("matvec_t_q8", build_matvec_t_q(False)),
        ("matvec_t_q4", build_matvec_t_q(True)),
        ("matmul4_q8", build_matmul4_q(False)),
        ("matmul4_q4", build_matmul4_q(True)),
        ("matmul4_t_q8", build_matmul4_t_q(False)),
        ("matmul4_t_q4", build_matmul4_t_q(True)),
        ("matvec_f32", build_matvec_f32()),
        ("matvec_t_f32", build_matvec_t_f32()),
    ]

    # Deduplicate function signatures
    sigs: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    func_type_indices: List[int] = []
    for _, fb in funcs:
        sig = (tuple(fb.params), tuple(fb.results))
        if sig not in sigs:
            sigs.append(sig)
        func_type_indices.append(sigs.index(sig))

    type_items = [
        bytes([0x60]) + uleb(len(p)) + bytes(p) + uleb(len(r)) + bytes(r)
        for p, r in sigs
    ]
    type_sec = section(1, vec_bytes(type_items))

    # Import env.memory (min 16 pages = 1 MiB)
    imp_entry = enc_name("env") + enc_name("memory") + bytes([0x02, 0x00]) + uleb(16)
    import_sec = section(2, vec_bytes([imp_entry]))

    func_sec = section(3, vec_bytes([uleb(ti) for ti in func_type_indices]))

    export_items = [enc_name(name) + bytes([0x00]) + uleb(idx) for idx, (name, _) in enumerate(funcs)]
    export_sec = section(7, vec_bytes(export_items))

    code_sec = section(10, vec_bytes([fb.build_body() for _, fb in funcs]))

    return b"\x00asm\x01\x00\x00\x00" + type_sec + import_sec + func_sec + export_sec + code_sec


def emit_js_wrapper(wasm_bytes: bytes, out_path: Path) -> None:
    b64 = base64.b64encode(wasm_bytes).decode("ascii")
    # Minimal 39-byte SIMD128 probe: () -> v128 { return v128.const 0; }
    probe_bytes = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7B,
        0x03, 0x02, 0x01, 0x00,
        0x0A, 0x16, 0x01, 0x14, 0x00, 0xFD, 0x0C,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0x0B,
    ]
    js = f"""/* Auto-generated by scripts/build_wasm_simd.py — DO NOT EDIT MANUALLY.
 * Compact zero-dependency WebAssembly SIMD128 kernel module ({len(wasm_bytes)} bytes).
 * Supports single-vector & 4-token batched Q8_0 / Q4_0 / F32 forward & transpose matmul.
 * Works offline under file:// with zero network calls; gracefully falls back to pure JS.
 * No ESM import/export; UMD-style global + CommonJS export.
 */
(function (root) {{
  'use strict';

  var WASM_B64 = '{b64}';
  var SIMD_PROBE = new Uint8Array({json.dumps(probe_bytes)});
  var WASM_LAYOUT = {{
    FP16_OFFSET: 0,
    SCRATCH_X_OFFSET: 0x40000,
    SCRATCH_OUT_OFFSET: 0x60000,
    SCRATCH_DY_OFFSET: 0x80000,
    SCRATCH_EXTRA_OFFSET: 0xA0000,
    WEIGHT_BASE_OFFSET: 0x100000
  }};

  var _cachedModule = null;
  var _simdSupport = null;

  function decodeBase64ToBytes(str) {{
    var LUT = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    var map = new Int8Array(128);
    map.fill(-1);
    for (var i = 0; i < LUT.length; i++) map[LUT.charCodeAt(i)] = i;
    var len = str.length;
    var pads = 0;
    if (len > 0 && str.charCodeAt(len - 1) === 61) pads++;
    if (len > 1 && str.charCodeAt(len - 2) === 61) pads++;
    var outLen = ((len * 3) >>> 2) - pads;
    var out = new Uint8Array(outLen);
    var pos = 0;
    var buf = 0;
    var bits = 0;
    for (var j = 0; j < len; j++) {{
      var code = str.charCodeAt(j);
      if (code === 61) break;
      var val = code < 128 ? map[code] : -1;
      if (val < 0) continue;
      buf = (buf << 6) | val;
      bits += 6;
      if (bits >= 8) {{
        bits -= 8;
        if (pos < outLen) out[pos++] = (buf >>> bits) & 0xFF;
      }}
    }}
    return out;
  }}

  function isWasmSimdSupported() {{
    if (_simdSupport !== null) return _simdSupport;
    try {{
      _simdSupport =
        typeof WebAssembly === 'object' &&
        typeof WebAssembly.validate === 'function' &&
        typeof WebAssembly.Memory === 'function' &&
        typeof WebAssembly.Module === 'function' &&
        typeof WebAssembly.Instance === 'function' &&
        WebAssembly.validate(SIMD_PROBE);
    }} catch (_) {{
      _simdSupport = false;
    }}
    return _simdSupport;
  }}

  function createWasmMemory(totalWeightBytes) {{
    if (!isWasmSimdSupported()) return null;
    try {{
      var needed = WASM_LAYOUT.WEIGHT_BASE_OFFSET + totalWeightBytes;
      var totalPages = Math.max(16, Math.ceil(needed / 65536));
      var memory = new WebAssembly.Memory({{ initial: totalPages }});
      return {{
        memory: memory,
        weightBaseOffset: WASM_LAYOUT.WEIGHT_BASE_OFFSET,
        totalPages: totalPages
      }};
    }} catch (_) {{
      return null;
    }}
  }}

  function instantiateWasmKernels(memory) {{
    if (!isWasmSimdSupported() || !memory) return null;
    try {{
      if (!_cachedModule) {{
        var bytes = decodeBase64ToBytes(WASM_B64);
        _cachedModule = new WebAssembly.Module(bytes);
      }}
      var inst = new WebAssembly.Instance(_cachedModule, {{ env: {{ memory: memory }} }});
      return inst.exports;
    }} catch (_) {{
      return null;
    }}
  }}

  var api = {{
    WASM_LAYOUT: WASM_LAYOUT,
    WASM_BYTE_LENGTH: {len(wasm_bytes)},
    isWasmSimdSupported: isWasmSimdSupported,
    createWasmMemory: createWasmMemory,
    instantiateWasmKernels: instantiateWasmKernels
  }};

  if (root) {{
    root.WASM_LAYOUT = WASM_LAYOUT;
    root.isWasmSimdSupported = isWasmSimdSupported;
    root.createWasmMemory = createWasmMemory;
    root.instantiateWasmKernels = instantiateWasmKernels;
    root.MiniMindWasmSimd = api;
  }}
  if (typeof module !== 'undefined' && module.exports) {{
    module.exports = api;
  }}
}})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this));
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(js, encoding="utf-8")


NODE_SELFTEST = r"""
const path = require('path');
const wasmApi = require(path.resolve('src/wasm_simd.js'));

function mulberry32(a) {
  return function () {
    let t = a += 0x6D2B79F5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(123456);
const randn = () => (rng() * 2 - 1);

function buildFp16Table() {
  const table = new Float32Array(65536);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      if (frac === 0) u32[0] = sign;
      else {
        let e = -1, m = frac;
        while ((m & 0x0400) === 0) { m <<= 1; e--; }
        m &= 0x03ff;
        u32[0] = sign | ((127 - 15 + 1 + e) << 23) | (m << 13);
      }
    } else if (exp === 31) u32[0] = sign | 0x7f800000 | (frac << 13);
    else u32[0] = sign | ((exp + 112) << 23) | (frac << 13);
    table[h] = f32[0];
  }
  return table;
}
function f32ToF16(val) {
  const f = new Float32Array([val]);
  const x = new Uint32Array(f.buffer)[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

const fp16 = buildFp16Table();
const supported = wasmApi.isWasmSimdSupported();
if (!supported) { console.error('WASM SIMD128 not supported!'); process.exit(1); }

const rows = 96, cols = 128, bpr = cols / 32;
const L = wasmApi.WASM_LAYOUT;
const memInfo = wasmApi.createWasmMemory(1024 * 1024);
const mem = memInfo.memory;
const k = wasmApi.instantiateWasmKernels(mem);
if (!k) { console.error('Failed to instantiate WASM kernels'); process.exit(1); }

const f32View = new Float32Array(mem.buffer);
const u8View = new Uint8Array(mem.buffer);
const i8View = new Int8Array(mem.buffer);
const u16View = new Uint16Array(mem.buffer);

// Copy fp16 LUT
f32View.set(fp16, L.FP16_OFFSET >>> 2);

const wOff = L.WEIGHT_BASE_OFFSET;
const q8Ptr = wOff;
const q8Bytes = rows * cols;
const s8Ptr = q8Ptr + q8Bytes;
const q4Ptr = s8Ptr + rows * bpr * 2 + 16;
const q4Bytes = rows * (cols / 2);
const s4Ptr = q4Ptr + q4Bytes;
const wf32Ptr = s4Ptr + rows * bpr * 2 + 16;
const fCols = 73, fRows = 31; // non-multiple-of-4 test for F32

const q8Ref = new Int8Array(rows * cols);
const s8Ref = new Uint16Array(rows * bpr);
const q4Ref = new Uint8Array(rows * (cols / 2));
const s4Ref = new Uint16Array(rows * bpr);
const wf32Ref = new Float32Array(fRows * fCols);

for (let i = 0; i < q8Ref.length; i++) q8Ref[i] = Math.floor(rng() * 255) - 127;
for (let i = 0; i < s8Ref.length; i++) s8Ref[i] = f32ToF16(0.01 + rng() * 0.05);
for (let i = 0; i < q4Ref.length; i++) q4Ref[i] = Math.floor(rng() * 256);
for (let i = 0; i < s4Ref.length; i++) s4Ref[i] = f32ToF16(0.02 + rng() * 0.08);
for (let i = 0; i < wf32Ref.length; i++) wf32Ref[i] = randn();

i8View.set(q8Ref, q8Ptr);
u16View.set(s8Ref, s8Ptr >>> 1);
u8View.set(q4Ref, q4Ptr);
u16View.set(s4Ref, s4Ptr >>> 1);
f32View.set(wf32Ref, wf32Ptr >>> 2);

const x4 = new Float32Array(4 * cols);
const dy4 = new Float32Array(4 * rows);
for (let i = 0; i < x4.length; i++) x4[i] = randn();
for (let i = 0; i < dy4.length; i++) dy4[i] = (i % 7 === 0) ? 0.0 : randn();
// Force one row to be all zeros across 4 tokens to test skip-zero path
for (let t = 0; t < 4; t++) dy4[t * rows + 13] = 0.0;

const xf = new Float32Array(fCols);
const dyf = new Float32Array(fRows);
for (let i = 0; i < xf.length; i++) xf[i] = randn();
for (let i = 0; i < dyf.length; i++) dyf[i] = (i % 5 === 0) ? 0.0 : randn();

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

// JS references
function refMvQ8(x) {
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let g = 0; g < bpr; g++) {
      const sc = fp16[s8Ref[r * bpr + g]];
      let acc = 0;
      for (let j = 0; j < 32; j++) acc += q8Ref[r * cols + g * 32 + j] * x[g * 32 + j];
      s += acc * sc;
    }
    out[r] = s;
  }
  return out;
}
function refMvQ4(x) {
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let g = 0; g < bpr; g++) {
      const sc = fp16[s4Ref[r * bpr + g]];
      let acc = 0;
      for (let j = 0; j < 16; j++) {
        const b = q4Ref[r * (cols / 2) + g * 16 + j];
        acc += ((b & 0x0f) - 8) * x[g * 32 + j * 2] + ((b >>> 4) - 8) * x[g * 32 + j * 2 + 1];
      }
      s += acc * sc;
    }
    out[r] = s;
  }
  return out;
}
function refMvTQ8(dy) {
  const dx = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    const d = dy[r]; if (d === 0) continue;
    for (let g = 0; g < bpr; g++) {
      const ds = d * fp16[s8Ref[r * bpr + g]];
      for (let j = 0; j < 32; j++) dx[g * 32 + j] += q8Ref[r * cols + g * 32 + j] * ds;
    }
  }
  return dx;
}
function refMvTQ4(dy) {
  const dx = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    const d = dy[r]; if (d === 0) continue;
    for (let g = 0; g < bpr; g++) {
      const ds = d * fp16[s4Ref[r * bpr + g]];
      for (let j = 0; j < 16; j++) {
        const b = q4Ref[r * (cols / 2) + g * 16 + j];
        dx[g * 32 + j * 2] += ((b & 0x0f) - 8) * ds;
        dx[g * 32 + j * 2 + 1] += ((b >>> 4) - 8) * ds;
      }
    }
  }
  return dx;
}
function refMvF32(x) {
  const out = new Float32Array(fRows);
  for (let r = 0; r < fRows; r++) {
    let s = 0;
    for (let c = 0; c < fCols; c++) s += wf32Ref[r * fCols + c] * x[c];
    out[r] = s;
  }
  return out;
}
function refMvTF32(dy) {
  const dx = new Float32Array(fCols);
  for (let r = 0; r < fRows; r++) {
    const d = dy[r]; if (d === 0) continue;
    for (let c = 0; c < fCols; c++) dx[c] += wf32Ref[r * fCols + c] * d;
  }
  return dx;
}

const checks = [];
function check(name, actual, expected) {
  const err = maxAbsDiff(actual, expected);
  const ok = err < 1e-4 && Number.isFinite(err);
  checks.push({ name, err, ok });
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name.padEnd(16)} maxAbsErr=${err.toExponential(3)}`);
}

// 1-2. matvec_q8 / q4
f32View.set(x4.subarray(0, cols), L.SCRATCH_X_OFFSET >>> 2);
k.matvec_q8(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, q8Ptr, s8Ptr, L.FP16_OFFSET, rows, cols);
check('matvec_q8', f32View.subarray(L.SCRATCH_OUT_OFFSET >>> 2, (L.SCRATCH_OUT_OFFSET >>> 2) + rows).slice(), refMvQ8(x4.subarray(0, cols)));

k.matvec_q4(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, q4Ptr, s4Ptr, L.FP16_OFFSET, rows, cols);
check('matvec_q4', f32View.subarray(L.SCRATCH_OUT_OFFSET >>> 2, (L.SCRATCH_OUT_OFFSET >>> 2) + rows).slice(), refMvQ4(x4.subarray(0, cols)));

// 3-4. matvec_t_q8 / q4
f32View.set(dy4.subarray(0, rows), L.SCRATCH_DY_OFFSET >>> 2);
k.matvec_t_q8(L.SCRATCH_X_OFFSET, L.SCRATCH_DY_OFFSET, q8Ptr, s8Ptr, L.FP16_OFFSET, rows, cols);
check('matvec_t_q8', f32View.subarray(L.SCRATCH_X_OFFSET >>> 2, (L.SCRATCH_X_OFFSET >>> 2) + cols).slice(), refMvTQ8(dy4.subarray(0, rows)));

k.matvec_t_q4(L.SCRATCH_X_OFFSET, L.SCRATCH_DY_OFFSET, q4Ptr, s4Ptr, L.FP16_OFFSET, rows, cols);
check('matvec_t_q4', f32View.subarray(L.SCRATCH_X_OFFSET >>> 2, (L.SCRATCH_X_OFFSET >>> 2) + cols).slice(), refMvTQ4(dy4.subarray(0, rows)));

// 5-6. matmul4_q8 / q4
f32View.set(x4, L.SCRATCH_X_OFFSET >>> 2);
k.matmul4_q8(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, q8Ptr, s8Ptr, L.FP16_OFFSET, rows, cols);
const expM4Q8 = new Float32Array(4 * rows);
for (let t = 0; t < 4; t++) expM4Q8.set(refMvQ8(x4.subarray(t * cols, (t + 1) * cols)), t * rows);
check('matmul4_q8', f32View.subarray(L.SCRATCH_OUT_OFFSET >>> 2, (L.SCRATCH_OUT_OFFSET >>> 2) + 4 * rows).slice(), expM4Q8);

k.matmul4_q4(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, q4Ptr, s4Ptr, L.FP16_OFFSET, rows, cols);
const expM4Q4 = new Float32Array(4 * rows);
for (let t = 0; t < 4; t++) expM4Q4.set(refMvQ4(x4.subarray(t * cols, (t + 1) * cols)), t * rows);
check('matmul4_q4', f32View.subarray(L.SCRATCH_OUT_OFFSET >>> 2, (L.SCRATCH_OUT_OFFSET >>> 2) + 4 * rows).slice(), expM4Q4);

// 7-8. matmul4_t_q8 / q4
f32View.set(dy4, L.SCRATCH_DY_OFFSET >>> 2);
k.matmul4_t_q8(L.SCRATCH_X_OFFSET, L.SCRATCH_DY_OFFSET, q8Ptr, s8Ptr, L.FP16_OFFSET, rows, cols);
const expM4TQ8 = new Float32Array(4 * cols);
for (let t = 0; t < 4; t++) expM4TQ8.set(refMvTQ8(dy4.subarray(t * rows, (t + 1) * rows)), t * cols);
check('matmul4_t_q8', f32View.subarray(L.SCRATCH_X_OFFSET >>> 2, (L.SCRATCH_X_OFFSET >>> 2) + 4 * cols).slice(), expM4TQ8);

k.matmul4_t_q4(L.SCRATCH_X_OFFSET, L.SCRATCH_DY_OFFSET, q4Ptr, s4Ptr, L.FP16_OFFSET, rows, cols);
const expM4TQ4 = new Float32Array(4 * cols);
for (let t = 0; t < 4; t++) expM4TQ4.set(refMvTQ4(dy4.subarray(t * rows, (t + 1) * rows)), t * cols);
check('matmul4_t_q4', f32View.subarray(L.SCRATCH_X_OFFSET >>> 2, (L.SCRATCH_X_OFFSET >>> 2) + 4 * cols).slice(), expM4TQ4);

// 9-10. matvec_f32 / matvec_t_f32
f32View.set(xf, L.SCRATCH_X_OFFSET >>> 2);
k.matvec_f32(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, wf32Ptr, fRows, fCols);
check('matvec_f32', f32View.subarray(L.SCRATCH_OUT_OFFSET >>> 2, (L.SCRATCH_OUT_OFFSET >>> 2) + fRows).slice(), refMvF32(xf));

f32View.set(dyf, L.SCRATCH_DY_OFFSET >>> 2);
k.matvec_t_f32(L.SCRATCH_X_OFFSET, L.SCRATCH_DY_OFFSET, wf32Ptr, fRows, fCols);
check('matvec_t_f32', f32View.subarray(L.SCRATCH_X_OFFSET >>> 2, (L.SCRATCH_X_OFFSET >>> 2) + fCols).slice(), refMvTF32(dyf));

// Quick benchmark: matmul4_q4 vs 4x refMvQ4
const iters = 200;
const x0 = x4.subarray(0, cols);
const tJs0 = performance.now();
for (let i = 0; i < iters; i++) { refMvQ4(x0); refMvQ4(x0); refMvQ4(x0); refMvQ4(x0); }
const jsMs = performance.now() - tJs0;

f32View.set(x4, L.SCRATCH_X_OFFSET >>> 2);
const tW0 = performance.now();
for (let i = 0; i < iters; i++) k.matmul4_q4(L.SCRATCH_OUT_OFFSET, L.SCRATCH_X_OFFSET, q4Ptr, s4Ptr, L.FP16_OFFSET, rows, cols);
const wasmMs = performance.now() - tW0;
console.log(`  [BENCH] 4-token Q4 (${rows}x${cols}) x${iters}: JS=${jsMs.toFixed(1)}ms, WASM_SIMD=${wasmMs.toFixed(1)}ms (${(jsMs / Math.max(0.01, wasmMs)).toFixed(2)}x speedup)`);

if (!checks.every(c => c.ok)) process.exit(1);
console.log(`  ALL ${checks.length} WASM SIMD128 KERNELS PASSED (wasm=${wasmApi.WASM_BYTE_LENGTH} B)`);
"""


def main() -> int:
    wasm_bytes = assemble_module()
    out_js = Path("src/wasm_simd.js")
    emit_js_wrapper(wasm_bytes, out_js)
    print(f"[wasm] Generated {out_js} (raw .wasm = {len(wasm_bytes):,} bytes, JS file = {out_js.stat().st_size:,} bytes)")

    with tempfile.TemporaryDirectory() as tmp:
        test_js = Path(tmp) / "test_wasm_simd.js"
        test_js.write_text(NODE_SELFTEST, encoding="utf-8")
        proc = subprocess.run(["node", str(test_js)], capture_output=True, text=True, encoding="utf-8")
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
