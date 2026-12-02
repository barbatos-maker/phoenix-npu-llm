#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""phoenix-npu-llm prefill GEMM over the decode engine's weight buffers.


Derived from mlir-aie's programming_examples/basic/matrix_multiplication/whole_array (via a tuned v4: 4 x 4 cores,
64 x 64 output tile per core, k = 64 per step, A in 16-row bands, B pre-tiled). Four changes:
  * B is not its own buffer: the GEMM reads a weight matrix where the decode engine keeps it (gen_spec.Plan:
    the WA / WB buffers), at element offset BOFF, in the engine's layout -- so prompts and decode share one copy of
    the weights. The output columns come in the engine's row order; the caller maps them back.
  * q8 = 1: the engine's int8 layout (per 64 x 64 tile 2 x [32 rows x 64 int8 | 32 bf16 row scales], 4224 bytes).
    The tile reaches each core as raw bytes (no layout change on the way: the DMA moves 4-byte words, the scales sit
    between the rows) and q8_dequant.cc turns it into the bf16 tile w = q * s, blocked the way the matmul kernel
    reads B, once per k step; the 64 x 64 x 64 matmul then runs as in v4. bf16 activations, f32 accumulation.
  * prefill_gemm_w4 (an engine with int4 matrices, gen_spec.Plan.w4): one design for both weight formats, chosen
    per call by the dispatch-time FMT. FMT = 0 is the int8 path above; FMT = 1 reads the engine's int4 g128 layout,
    whose 4224-byte object is one 128-k group of a 64-row panel (2 x [32 rows x 128 packed int4 | 32 bf16 row
    scales]); q4_dequant.cc turns its first and then its second 64 k into the bf16 tile, each followed by the same
    64 x 64 x 64 matmul.
  * M is any multiple of 64, from one compiled design. Rows go in blocks of 256 (one 64 x 64 tile per core, core
    row r taking rows 64 r .. 64 r + 63 of the block, as in v4) and, when M % 256 != 0, one last block of
    64 nb rows, nb = (M % 256) / 64 in 1..3, in which every core computes nb 16-row bands instead of 4 (zero, k loop
    and rounding for those bands only). Its rows are interleaved over the core rows -- core row r takes rows
    r + 4 j, j < 16 nb -- so A still reaches each core row in one 4-dimensional shim transfer and C leaves through
    the unchanged 256 x 64 join: the core's unused bands (slots nb..3 of its output tile) land in rows
    M .. roundup(M, 256) - 1 of C, which the caller's C buffer must hold (scratch, contents undefined). The
    runtime parameters give each core its count of 4-, 1-, 2- and 3-band tiles; one of the last three is non-zero.
Epilogue: mm_epi_bf16.cc, one rounding to bf16 per band (no activation).
"""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Buffer, CompileTime, DispatchTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker,
                      WorkerRuntimeBarrier, require)
from aie.iron.controlflow import if_, range_
from aie.iron.kernels._common import _make_extern
from aie.iron.kernels.linalg import mm_stream_dims
from aie.utils import config as _cfg
from ml_dtypes import bfloat16

N_ROWS = 4
N_COLS = 4
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
Q8_TILE = 2112  # bf16 elements (4224 bytes) per int8 64 x 64 tile with its scales
_NB_ORDER = (4, 1, 2, 3)  # bands per core of the tile loops each core runs, in this order (runtime parameters 1..4)
# kernel sources in this folder and the mlir-aie kernel file they include (relative to the mlir-aie kernels directory)
_FP_LOCAL = ("q8_dequant.cc", "q4_dequant.cc", "mm_epi_bf16.cc")
_FP_KERN = ("aie_kernel_utils.h",)
# known transitive includes and the mlir-aie matmul / zero kernels the design compiles (hashed when present). None of
# them, nor the local sources, include the LUT operations (lut_based_ops): nothing LUT-based is hashed any more.
_FP_KERN_TRANSITIVE = ("aie_arch.h", "linalg/mm.cc", "linalg/mm_aie2.h", "zero/zero.cc", "common/zero.h")
_FP_TOOLS = ("mlir-aie", "llvm-aie")


def _hasher():
    h = hashlib.sha256()

    def part(tag, data):
        if isinstance(data, str):
            data = data.encode()
        h.update(f"{tag}\0{len(data)}\0".encode())
        h.update(data)

    return h, part


def _part_local(part, names):
    for name in names:
        part("file:" + name, (HERE / name).read_bytes())


def _part_kern(part, names, required=True):
    kdir = Path(_cfg.aie_kernels_dir())
    for name in names:
        if required or (kdir / name).is_file():
            part("file:" + name, (kdir / name).read_bytes())


def _part_tools(part):
    tools = {}
    for pkg in _FP_TOOLS:
        try:
            tools[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            tools[pkg] = "unknown"
    part("tools", json.dumps(tools, sort_keys=True))


def prefill_fp():
    """Build fingerprint of the prefill design: 16 hex digits of a SHA-256 over the local kernel sources, the mlir-aie
    kernel file they include directly, the known transitive includes and the mlir-aie matmul / zero kernels, and the
    toolchain versions. Pass it as `src` so the compiled design is never reused across such a change."""
    h, part = _hasher()
    _part_local(part, _FP_LOCAL)
    _part_kern(part, _FP_KERN)
    _part_kern(part, _FP_KERN_TRANSITIVE, required=False)
    _part_tools(part)
    return h.hexdigest()[:16]


def _obj_fp(name):
    """Fingerprint of a local kernel object (q8_dequant.cc, q4_dequant.cc, mm_epi_bf16.cc): its source, the kernel header it includes
    (and the known transitive one), toolchain versions."""
    h, part = _hasher()
    _part_local(part, (name,))
    _part_kern(part, _FP_KERN)
    _part_kern(part, ("aie_arch.h",), required=False)
    _part_tools(part)
    return h.hexdigest()[:16]


def _local_extern(sym, name, arg_types, tag):
    return _make_extern(sym, HERE / name, arg_types, compile_flags=[f"-I{_cfg.aie_kernels_dir()}"],
                        object_file_name=f"{tag}_{_obj_fp(name)[:12]}.o")


def _prefill_program(A, B, C, M, K, N, BOFF, q8, FMT=None):
    """the design of prefill_gemm (FMT None: bf16 when q8 = 0, int8 when q8 = 1) and of prefill_gemm_w4 (FMT a
    dispatch-time value: int8 weights when FMT = 0, int4 g128 weights when FMT = 1, from one compiled design)"""
    w4 = FMT is not None
    if w4:
        q8 = 1  # both formats reach the cores as raw 4224-byte objects (the same DMA as int8)
    m = k = n = 64
    ma = 16
    bands = m // ma
    depth = 2
    dtype_acc = np.float32

    matmul = kernels.mm(dim_m=ma, dim_k=k, dim_n=n, input_dtype=bfloat16, output_dtype=dtype_acc, b_col_maj=True)
    zero = kernels.zero(ma * n, dtype_acc)
    r, s, t = matmul.mac_dims
    assert (r, s, t) == (4, 8, 4), matmul.mac_dims  # q8_dequant.cc and q4_dequant.cc write (4 x 8) blocks
    band_dims = matmul.stream_dims
    tile_dims = mm_stream_dims(m, k, n, (r, s, t), b_col_maj=True)

    A_ty = np.ndarray[(ma * k,), np.dtype[bfloat16]]
    A1_ty = np.ndarray[(ma, k), np.dtype[bfloat16]]
    B_ty = np.ndarray[(Q8_TILE if q8 else k * n,), np.dtype[bfloat16]]
    B1_ty = np.ndarray[(k, n), np.dtype[bfloat16]]
    Bt_ty = np.ndarray[(k * n,), np.dtype[bfloat16]]  # the dequantized tile (the matmul kernel's flat B type)
    C2_ty = np.ndarray[(m * n * N_ROWS,), np.dtype[bfloat16]]
    C1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(ma * n,), np.dtype[dtype_acc]]
    # int8 k steps, then the tile count per band count; w4 adds the int4 k steps (128-k groups) at the end
    rtp_ty = np.ndarray[((2 if w4 else 1) + len(_NB_ORDER),), np.dtype[np.int32]]
    epilogue = _local_extern("mm_epi_band_bf16", "mm_epi_bf16.cc", [acc_ty, C1_ty, np.int32, np.int32], "mm_epi")
    dequant = _local_extern("q8_dequant", "q8_dequant.cc", [B_ty, Bt_ty], "q8_dq") if q8 else None
    dequant4 = _local_extern("q4_dequant", "q4_dequant.cc", [B_ty, Bt_ty, np.int32], "q4_dq") if w4 else None

    A_l3, A_l1 = [], []
    for i in range(N_ROWS):
        f = ObjectFifo(A_ty, name=f"A_L3L2_{i}", depth=depth)
        A_l3.append(f)
        A_l1.append(f.cons().forward(obj_type=A1_ty, name=f"A_L2L1_{i}", to_stream=band_dims.A))
    B_l3, B_l1, C_l3 = [], [], []
    C_l1 = [[] for _ in range(N_ROWS)]
    for col in range(N_COLS):
        f = ObjectFifo(B_ty, name=f"B_L3L2_{col}", depth=depth)
        B_l3.append(f)
        if q8:
            B_l1.append(f.cons().forward(obj_type=B_ty, name=f"B_L2L1_{col}"))
        else:
            B_l1.append(f.cons().forward(obj_type=B1_ty, name=f"B_L2L1_{col}", to_stream=band_dims.B))
        c = ObjectFifo(C2_ty, name=f"C_L2L3_{col}", depth=depth, to_stream=tile_dims.C)
        C_l3.append(c)
        parts = c.prod().join([m * n * i for i in range(N_ROWS)], obj_types=[C1_ty] * N_ROWS,
                              names=[f"C_L1L2_{col}_{row}" for row in range(N_ROWS)], depths=[depth] * N_ROWS)
        for row in range(N_ROWS):
            C_l1[row].append(parts[row])

    accs = [[[Buffer(acc_ty, name=f"acc_{row}_{col}_{b}") for b in range(bands)] for col in range(N_COLS)]
            for row in range(N_ROWS)]
    bts = [[Buffer(Bt_ty, name=f"bt_{row}_{col}") for col in range(N_COLS)] for row in range(N_ROWS)] if q8 else None
    rtps = [[Buffer(rtp_ty, name=f"rtp_{row}_{col}", use_write_rtp=True) for col in range(N_COLS)] for row in range(N_ROWS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(N_COLS)] for _ in range(N_ROWS)]

    def tiles(count, nb, k_iters, in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, bt, acc, k4_iters=None, dq4_k=None):
        # count output tiles of nb 16-row bands (accumulators acc[:nb]); slots nb..3 of the C object are not written.
        # k_iters 64-k steps of bf16 or int8 objects; with dq4_k, then k4_iters int4 objects (128-k groups) of two
        # 64-k steps each (one of the two counts is zero in prefill_gemm_w4)
        use = acc[:nb]
        for _ in range_(count):
            for a_ in use:
                zero_k(a_)
            for _ in range_(k_iters):
                eb = in_b.acquire(1)
                if dq_k is not None:
                    dq_k(eb, bt)
                    in_b.release(1)
                    eb = bt
                for a_ in use:
                    ea = in_a.acquire(1)
                    mm_k(ea, eb, a_)
                    in_a.release(1)
                if dq_k is None:
                    in_b.release(1)
            if dq4_k is not None:
                for _ in range_(k4_iters):
                    eb = in_b.acquire(1)
                    for half in (0, 1):  # k 0..63, then 64..127 of the group, each into the bf16 tile
                        dq4_k(eb, bt, half)
                        for a_ in use:
                            ea = in_a.acquire(1)
                            mm_k(ea, bt, a_)
                            in_a.release(1)
                    in_b.release(1)
            ec = out_c.acquire(1)
            for bi, a_ in enumerate(use):
                ep_k(a_, ec, ma * n, bi * ma * n)
            out_c.release(1)

    def run(in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, bt, rtp, barrier, acc, dq4_k=None):
        barrier.wait_for_value(1)
        k_iters = rtp[0]
        counts = [rtp[1 + i] for i in range(len(_NB_ORDER))]
        k4_iters = rtp[1 + len(_NB_ORDER)] if dq4_k is not None else None
        barrier.release_with_value(1)
        # the 256-row blocks first (4 bands), then the last partial block: at most one of the other counts is non-zero
        for count, nb in zip(counts, _NB_ORDER):
            tiles(count, nb, k_iters, in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, bt, acc, k4_iters, dq4_k)

    def core_bf16(in_a, in_b, out_c, zero_k, mm_k, ep_k, rtp, barrier, *acc):
        run(in_a, in_b, out_c, zero_k, mm_k, ep_k, None, None, rtp, barrier, acc)

    def core_q8(in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, rtp, barrier, bt, *acc):
        run(in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, bt, rtp, barrier, acc)

    def core_w4(in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, dq4_k, rtp, barrier, bt, *acc):
        run(in_a, in_b, out_c, zero_k, mm_k, ep_k, dq_k, bt, rtp, barrier, acc, dq4_k)

    workers = []
    for row in range(N_ROWS):
        for col in range(N_COLS):
            if w4:
                fn, extra = core_w4, [dequant, dequant4, rtps[row][col], barriers[row][col], bts[row][col]]
            elif q8:
                fn, extra = core_q8, [dequant, rtps[row][col], barriers[row][col], bts[row][col]]
            else:
                fn, extra = core_bf16, [rtps[row][col], barriers[row][col]]
            workers.append(Worker(fn, [A_l1[row].cons(), B_l1[col].cons(), C_l1[row][col].prod(), zero, matmul,
                                       epilogue, *extra, *accs[row][col]], stack_size=0xD00))

    A_prods = [f.prod() for f in A_l3]
    B_prods = [f.prod() for f in B_l3]
    C_conses = [f.cons() for f in C_l3]
    from aie.helpers.npdtypes import np_ndarray_type_get_shape
    BN = int(np.prod(np_ndarray_type_get_shape(B)))
    CN = int(np.prod(np_ndarray_type_get_shape(C)))
    TL = Q8_TILE if q8 else k * n  # elements per weight object in the engine's layout (int4: one 128-k group)
    SB = m * N_ROWS  # rows per full block

    def body(A, B, C, M, K, N, BOFF, FMT, A_hs, B_hs, C_hs):
        # A_hs[i] feeds core row i, B_hs[i] and C_hs[i] serve core column i
        require(M % (ma * N_ROWS) == 0, "M must be a multiple of 64")
        require(M > 0, "M must be a positive multiple of 64")
        require(K % k == 0, "K must be a multiple of 64")
        require(N % (n * N_COLS) == 0, "N must be a multiple of 256")
        if w4:
            require(FMT >= 0, "FMT must be 0 (int8) or 1 (int4)")
            require(FMT <= 1, "FMT must be 0 (int8) or 1 (int4)")
            require((FMT * K) % 128 == 0, "W4 K must be a multiple of 128")
        full = M // SB  # 256-row blocks
        tail = (M % SB) // (ma * N_ROWS)  # bands per core in the last partial block, 0..3
        Mpad = (M + SB - 1) // SB * SB
        require(Mpad * N <= CN, "C must hold M rounded up to a multiple of 256 rows")
        T = N // (n * N_COLS)  # output tiles per core per block
        # one-hot of tail over 1, 2, 3 in integer arithmetic (tail <= 3), the same on Python ints and staged values
        e3 = tail // 3
        e2 = tail // 2 - e3
        e1 = tail % 2 - e3
        counts = {4: full * T, 1: e1 * T, 2: e2 * T, 3: e3 * T}
        if w4:
            # the weight objects of one 64-row panel: K / 64 int8 tiles (FMT = 0) or K / 128 int4 groups (FMT = 1);
            # written as differences of staged values, (1 - FMT) * (K / 64) and FMT * (K / 128)
            k8_iters = K // k - FMT * (K // k)
            k4_iters = FMT * (K // 128)
            GB = K // k - FMT * (K // 128)
        else:
            k8_iters = K // k
            GB = K // k
        for row in range(N_ROWS):
            for col in range(N_COLS):
                rtps[row][col][0] = k8_iters
                for i, nb in enumerate(_NB_ORDER):
                    rtps[row][col][1 + i] = counts[nb]
                if w4:
                    rtps[row][col][1 + len(_NB_ORDER)] = k4_iters
                barriers[row][col].set(1)
        A_tiles = (TensorAccessPattern.full((M, K)).tile((m, k)).repeat(T).permute((1, 0, 2, 3, 4)))

        def B_tap(col):  # column panel j (64 rows x K) of the engine matrix: GB weight objects of TL elements
            if q8:
                return TensorAccessPattern((BN,), BOFF + col * GB * TL, [T, GB, 33, 64], [N_COLS * GB * TL, TL, 64, 1])
            return TensorAccessPattern((BN,), BOFF + col * GB * TL, [T, GB, n, k], [N_COLS * GB * TL, TL, k, 1])

        for blk, tg in TaskGroup.pipelined(full, depth=4):
            # built here, where full >= 1: [block, column panel, 256 rows, 64 columns] over the first full * 256 rows
            C_tiles = TensorAccessPattern((M, N), 0, [full, N // n, SB, n], [SB * N, n, N, 1])
            for i in range(N_COLS):
                # rows blk * 256 + 0..255, column panels i, i + 4, ...: core row r's tile is rows 64 r .. 64 r + 63
                C_hs[i].drain(C, tap=C_tiles[blk, i::N_COLS], wait=True, group=tg)
                A_hs[i].fill(A, tap=A_tiles[blk * N_ROWS + i], group=tg)
                B_hs[i].fill(B, tap=B_tap(i), group=tg)

        # the last partial block (rows full * 256 .. M - 1, 64 tail rows): core row r computes rows base + r + 4 j,
        # j < 16 tail, as tail bands of 16; the join still sends whole 64 x 64 core tiles, row j of core row r's tile
        # going to row base + r + 4 j, so its unwritten slots (j >= 16 tail) land in rows M .. Mpad - 1
        with if_(tail > 0):
            tg = TaskGroup()
            base = full * SB
            for i in range(N_COLS):
                C_hs[i].drain(C, tap=TensorAccessPattern((Mpad, N), base * N + i * n, [T, N_ROWS, m, n],
                                                         [n * N_COLS, N, N_ROWS * N, 1]), wait=True, group=tg)
                A_hs[i].fill(A, tap=TensorAccessPattern((M, K), (base + i) * K, [T, K // k, ma * tail, k],
                                                        [0, k, N_ROWS * K, 1]), group=tg)
                B_hs[i].fill(B, tap=B_tap(i), group=tg)
            tg.finish()

    if w4:
        def sequence(A, B, C, M, K, N, BOFF, FMT, A_hs, B_hs, C_hs):
            body(A, B, C, M, K, N, BOFF, FMT, A_hs, B_hs, C_hs)

        rt = Runtime(sequence, [A, B, C, M, K, N, BOFF, FMT, A_prods, B_prods, C_conses])
    else:
        def sequence(A, B, C, M, K, N, BOFF, A_hs, B_hs, C_hs):
            body(A, B, C, M, K, N, BOFF, None, A_hs, B_hs, C_hs)

        rt = Runtime(sequence, [A, B, C, M, K, N, BOFF, A_prods, B_prods, C_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit
def prefill_gemm(
    A: In,
    B: In,
    C: Out,
    *,
    M: DispatchTime[np.int32],
    K: DispatchTime[np.int32],
    N: DispatchTime[np.int32],
    BOFF: DispatchTime[np.int32],
    q8: CompileTime[int] = 0,
    src: CompileTime[str] = "",
):
    # src: build fingerprint (prefill_fp()); as a compile-time argument it keys the compiled design on the sources.
    # The kernel objects are keyed by their own narrower fingerprints.
    return _prefill_program(A, B, C, M, K, N, BOFF, q8)


@iron.jit
def prefill_gemm_w4(
    A: In,
    B: In,
    C: Out,
    *,
    M: DispatchTime[np.int32],
    K: DispatchTime[np.int32],
    N: DispatchTime[np.int32],
    BOFF: DispatchTime[np.int32],
    FMT: DispatchTime[np.int32],
    src: CompileTime[str] = "",
):
    # one design for an engine with int4 matrices (Plan.w4): FMT = 0 reads an int8 matrix (64-k tiles, q8_dequant.cc),
    # FMT = 1 an int4 g128 matrix (128-k groups, q4_dequant.cc twice per group); src as in prefill_gemm
    return _prefill_program(A, B, C, M, K, N, BOFF, 1, FMT)
