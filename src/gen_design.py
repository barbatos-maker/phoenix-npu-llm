# phoenix-npu-llm decode engine: the NPU design (one runtime sequence per token, IRON / mlir-aie).
# Derived from a model-specific first version (LFM3-1.7B, one run per token): what was fixed for
# LFM3 now comes from gen_spec.Plan (sizes, layer kinds, per-lane rows of every matrix, attention lane mapping,
# buffer layouts, FIFO depths), and the core program is gen_kern.cc compiled with the plan's constants.
#
# One runtime sequence feeds a whole token from five buffers: WA / WB (first / second half of the layers' weights),
# LM (final norms + LM head), ACT (activations), ST (conv states, then KV caches). Per token only the position T and
# the cache geometry change: for full and sliding attention the first block (BSF / BSS) and the blocks of each of
# the KV head's splits (NF0.. / NS0.., up to 8 splits; unused ones ignored).
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, DispatchTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernels._common import _make_extern
from aie.utils import config as _cfg
from ml_dtypes import bfloat16

import gen_spec as gs

I32 = DispatchTime[np.int32]


def plan_from_json(js):
    d = json.loads(js)
    return gs.Plan(gs.Spec(d["model"]), gs.Tune(**d["tune"]))


def plan_json(model_dir, tune):
    # building the Plan also resolves an auto res32 (written into the tune) before the tune becomes a key
    PL = gs.Plan(gs.Spec(model_dir), tune)
    return json.dumps(dict(model=model_dir, tune=tune.as_dict(), fp=build_fp(PL)), sort_keys=True)


# kernel headers gen_kern.cc includes directly (required) and the known headers those include (hashed when present),
# relative to the mlir-aie kernels directory
_KERN_HEADERS = ("aie_kernel_utils.h", "common/bf16_limbs.h", "common/exp_f32.h")
_KERN_HEADERS_TRANSITIVE = ("aie_arch.h", "common/f32_split.h")
# Plan attributes that shape the design (buffer layouts, offsets, per-lane panels, batch and precision choices)
_FP_LAYOUT = ("A", "A_PAR_S", "ACTS", "ACTN", "ST_KV", "STS", "STN", "WAN", "WBN", "woff", "W_NORM_IN", "W_NORM_FFN",
              "W_MISC", "W_W13", "W_W2", "W_MAT1", "W_MAT2_CONV", "W_MAT2_ATT", "W_LM", "W_SIZE_LM", "NORM_IN",
              "P_CONV1", "P_QKVG", "P_OUT", "P_W13", "P_W2", "P_LM", "XLN", "XRN", "SCRN", "XL_V", "XL_AP", "SCR_STG",
              "SCR_PA", "OBJ", "KPO", "KB", "B", "W2S", "W2KT", "XS_D", "XS_QD", "XS_FF", "S", "BP", "APL", "AP", "NAP",
              "AP_LAST", "NCOPY2", "Vp", "SPLIT", "res32", "w8", "PARTN", "GMAX", "w4", "W4M", "W4_ALL", "HDRAIN",
              "FF_W2", "SHKV")
_FP_TOOLS = ("mlir-aie", "llvm-aie")


def _hasher():
    h = hashlib.sha256()

    def part(tag, data):
        if isinstance(data, str):
            data = data.encode()
        h.update(f"{tag}\0{len(data)}\0".encode())
        h.update(data)

    return h, part


def kern_fp(PL):
    """Fingerprint of the compiled core object: 16 hex digits of a SHA-256 over the core program source, the kernel
    headers it includes directly, the known headers those include, the compile-time macros and the toolchain
    versions. Only what changes the object goes in, so plans that differ elsewhere (e.g. tmax) share one object."""
    h, part = _hasher()
    part("file:gen_kern.cc", (Path(os.path.dirname(os.path.abspath(__file__))) / "gen_kern.cc").read_bytes())
    kdir = Path(_cfg.aie_kernels_dir())
    for name in _KERN_HEADERS:
        part("file:" + name, (kdir / name).read_bytes())
    for name in _KERN_HEADERS_TRANSITIVE:
        if (kdir / name).is_file():
            part("file:" + name, (kdir / name).read_bytes())
    part("macros", json.dumps(PL.macros(), sort_keys=True))
    tools = {}
    for pkg in _FP_TOOLS:
        try:
            tools[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            tools[pkg] = "unknown"
    part("tools", json.dumps(tools, sort_keys=True))
    return h.hexdigest()[:16]


def kern_obj_name(PL):
    """File name of the compiled core object, keyed by kern_fp."""
    return f"gen_{kern_fp(PL)[:12]}.o"


def build_fp(PL):
    """Build fingerprint of a plan: 16 hex digits of a SHA-256 over kern_fp (core program source, direct and known
    transitive kernel headers, compile-time macros, toolchain versions), this design generator's own source
    (gen_design.py) and the plan's layout. Any change to one of these gives a different fingerprint, so designs keyed
    by it are never reused across such a change."""
    h, part = _hasher()
    part("kern", kern_fp(PL))
    part("file:gen_design.py", Path(os.path.abspath(__file__)).read_bytes())
    part("layout", json.dumps({k: getattr(PL, k) for k in _FP_LAYOUT}, sort_keys=True))
    return h.hexdigest()[:16]


def _outs(n_elems, off, n64):
    """n64 consecutive 64-value output objects (a linear phase, B = 1)"""
    return TensorAccessPattern((n_elems,), off, [1, 1, n64, 64], [0, 0, 64, 1])


def _outs128(n_elems, off, n128):
    """a non-GEMV phase's outputs (attention, conv): each core sends a 64-value unit as two 32-value halves, so the
    joined stream is [c0[0:32] c1[0:32] c0[32:64] c1[32:64]] per 128 values; this puts every block back as
    [c0[0:64] c1[0:64]] in DDR (the layout combine() and conv_st() read)"""
    return TensorAccessPattern((n_elems,), off, [n128, 2, 2, 32], [128, 32, 64, 1])


def taps(PL, n_elems, off, nobj):
    """weight objects (OBJ apart)"""
    if PL.w8:
        return TensorAccessPattern((n_elems,), off, [1, nobj, 33, 128], [0, PL.OBJ, 128, 1])
    return TensorAccessPattern((n_elems,), off, [1, nobj, 8, 512], [0, PL.OBJ, 512, 1])


def kv_taps(PL, n_elems, off, nblk):
    """vectors and KV blocks: 4096 values apart; an object takes 4096 of them (int8 objects: +128 of padding)"""
    if PL.w8:
        return TensorAccessPattern((n_elems,), off, [1, nblk, 33, 128], [0, 4096, 128, 1])
    return TensorAccessPattern((n_elems,), off, [1, nblk, 8, 512], [0, 4096, 512, 1])


# ---------------------------------------------------------------------------------------------------------------
# Two sequences per run (tune batch=2). Same buffers and weights; ACT and ST hold one
# region per sequence (Plan.ACTS / Plan.STS apart, sequence 0 = the batch-1 layout, so the batch-1 program can run
# sequence 0 alone on the same buffers). Per layer: the linear phases read both sequences' inputs and every weight
# object is used for both; each sequence's mixer (attention or conv) is its own phase; the down projection reads its
# weights in two K halves. Per sequence: position T, first blocks BSF / BSS and the splits' blocks NF / NS (full and
# sliding-window layers), as in the batch-1 program.
#
# Shared KV (tune shared_kv=1, gen_spec.Plan.SHKV): row 0 is token t0 at position T0 = t and row 1 the draft token at
# T1 = t + 1 of the SAME sequence; Plan.kv_off gives both rows sequence 0's cache, the program is otherwise the
# batch-2 one (same core program and macros). Why row 1 sees exactly positions 0..t, per attention layer:
#  - row 0's attention task group drains row 0's new key / value to ST slot T0 (block T0 // BP, position T0 % BP)
#    with wait=True and ends with tg.finish(), so that write has completed in DDR before row 1's task group issues
#    its first ST fill (the same DDR write-then-read every phase already relies on for ACT);
#  - row 1 reads the blocks of positions 0..T1-1 = 0..t (Engine.geometry(T1): ceil(T1 / BP) blocks, the params
#    object's hi word = T1; att_blk / softmax_fold mask every position at or past hi), so slot t, written just before,
#    is visible and the slots past it (stale, or another draft's) are masked;
#  - row 1's own key / value at T1 never comes from DDR: att_cur takes it from the q|k|v object in the core (position
#    0 of a one-position block in xl), then row 1 drains it to slot T1.
#  Same block (t % BP < BP - 1, e.g. t = 30 -> 31): row 1 reads block t // BP with slots 0..t % BP valid. Block
#  boundary (t % BP == BP - 1, e.g. t = 31 -> 32): ceil(32 / BP) = 1 block, all of block 0 (slot 31 from row 0); block
#  1 is not read, its slot 0 (position 32) is row 1's own key / value from the core. A rejected draft leaves its key
#  / value in slot t + 1, which the next step at position t + 1 overwrites before anything reads it (a step at
#  position p reads only positions below p).


def xtaps(PL, n_elems, off, nx, B):
    """B sequences' input objects (ACTS apart), nx 4096-value objects each"""
    if PL.w8:
        return TensorAccessPattern((n_elems,), off, [B, nx, 33, 128], [PL.ACTS, 4096, 128, 1])
    return TensorAccessPattern((n_elems,), off, [B, nx, 8, 512], [PL.ACTS, 4096, 512, 1])


def outs_b(PL, n_elems, off, n64, B):
    """n64 64-value output objects per sequence, interleaved by sequence in the stream, to each sequence's region"""
    return TensorAccessPattern((n_elems,), off, [1, n64, B, 64], [0, 64, PL.ACTS, 1])


def wtaps_half(PL, n_elems, off, npan, kth, K, mat=None):
    """kth consecutive K tiles of each of npan panels (mat: the gen_spec matrix name, for its panel size)"""
    if PL.w8:
        return TensorAccessPattern((n_elems,), off, [npan, kth, 33, 128], [PL.panel(K, mat), PL.OBJ, 128, 1])
    return TensorAccessPattern((n_elems,), off, [npan, kth, 8, 512], [PL.panel(K, mat), PL.OBJ, 512, 1])


def _design(PL, B, WA, WB, LM, ACT, ST):
    """The decode design for B sequences per run (1: gen_token, 2: gen_token2) on buffers of types WA .. ST.

    Returns the shim producers, the shim consumers, the workers and the sequence body
    phases(WA, WB, LM, ACT, ST, Ts, BSFs, BSSs, NFs, NSs, ins, outs), which takes each dispatch value as a list with
    one entry per sequence (NFs / NSs: one list of 8 split block counts per sequence). The caller's runtime sequence
    function must name its parameters itself: IRON names the runtime buffers after them."""
    S_ = PL.spec
    tmax = PL.tune.tmax
    W2S = PL.W2S if B > 1 else 1  # the down projection's K slices (B = 1: one pass)
    obj_ty = np.ndarray[(PL.OBJ,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(64,), np.dtype[bfloat16]]
    outh_ty = np.ndarray[(32,), np.dtype[bfloat16]]
    xl_ty = np.ndarray[(PL.XLN,), np.dtype[bfloat16]]
    xres_ty = np.ndarray[(PL.XRN,), np.dtype[bfloat16]]
    part_ty = np.ndarray[(PL.PARTN,), np.dtype[np.float32]]
    scr_ty = np.ndarray[(PL.SCRN,), np.dtype[bfloat16]]
    st_ty = np.ndarray[(32,), np.dtype[np.int32]]

    src = Path(os.path.dirname(os.path.abspath(__file__))) / "gen_kern.cc"
    macros = PL.macros()
    flags = [f"-I{_cfg.aie_kernels_dir()}"] + [f"-D{k}={v}" for k, v in macros.items()]
    obj_name = kern_obj_name(PL)

    def ext(name, types):
        return _make_extern(name, src, types, compile_flags=flags, object_file_name=obj_name)

    i32 = np.int32
    # a panel group's row sums: B = 1 sends them out (d_fin; the LM head's second unit waits in scr for d_out), B = 2
    # stages each sequence's units in scr (d_fin2). HDRAIN (int4 LM head with host top-K rescoring): d_out also takes
    # xl, and one more phase after the LM head (gen_kern K_HD) sends lane 0's kept hidden states
    hdrain = bool(PL.HDRAIN)
    kernels = [ext("d_phase", [st_ty, i32, i32]), ext("d_in", [obj_ty, xl_ty, xres_ty, scr_ty, st_ty]),
               ext("d_mid", [xl_ty, scr_ty, part_ty, st_ty]), ext("d_zero", [part_ty, st_ty]),
               ext("d_tile", [obj_ty, xl_ty, part_ty, st_ty]),
               ext("d_fin", [part_ty, outh_ty, scr_ty, st_ty]) if B == 1 else ext("d_fin2", [part_ty, scr_ty, st_ty]),
               ext("d_out", ([xl_ty] if hdrain else []) + [scr_ty, outh_ty, st_ty])]
    NPH = S_.NL * (3 + B + W2S) + 1 + (1 if hdrain else 0)

    def make_core(l, hh):
        def core_fn(fin, fout, kph, kin, kmid, kzero, ktile, kfin, kout, xl, xres, part, scr, st):
            def out1(o):  # one d_out call (HDRAIN: with xl)
                if hdrain:
                    kout(xl, scr, o, st)
                else:
                    kout(scr, o, st)

            for _ in range_(NPH):
                kph(st, l, hh)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, xl, xres, scr, st)
                    fin.release(1)
                for _ in range_(st[1]):
                    e = fin.acquire(1)
                    kin(e, xl, xres, scr, st)
                    fin.release(1)
                kmid(xl, scr, part, st)
                for _ in range_(st[2]):  # panel groups
                    dst = fout.acquire(1) if B == 1 else scr
                    for _ in range_(st[3]):
                        kzero(part, st)
                        for _ in range_(st[4]):
                            e = fin.acquire(1)
                            ktile(e, xl, part, st)
                            fin.release(1)
                        if B == 1:
                            kfin(part, dst, scr, st)
                        else:
                            kfin(part, dst, st)
                    if B == 1:
                        fout.release(1)
                    # st[23] (S_NEMIT) units from scr through d_out: B = 1: the LM head's second unit (0 elsewhere);
                    # B = 2: the staged units (GK_B, the LM head 2 GK_B, none before the down projection's last slice)
                    for _ in range_(st[23]):
                        o = fout.acquire(1)
                        out1(o)
                        fout.release(1)
                # st[5] (S_NOUT) units after the panel groups: attention / conv outputs; HDRAIN's K_HD phase: lane 0's
                # hidden-state units (B D / 64 per core, 0 on the other lanes)
                for _ in range_(st[5]):
                    o = fout.acquire(1)
                    out1(o)
                    fout.release(1)

        return core_fn

    prods, conses, workers = [], [], []
    for l in range(gs.LANES):
        col = l // 2
        rows = (2, 3) if l % 2 == 0 else (4, 5)
        f = ObjectFifo(obj_ty, name=f"I{l}", depth=PL.tune.in_depth)
        prods.append(f.prod(tile=Tile(col, 0)))
        fw = f.cons().forward(tile=Tile(col, 1), obj_type=obj_ty, name=f"I{l}c", depth=PL.tune.core_depth)
        ins = [fw.cons(), fw.cons()]
        o = ObjectFifo(out_ty, name=f"O{l}", depth=2)
        conses.append(o.cons(tile=Tile(col, 0)))
        halves = o.prod().join([0, 32], tile=Tile(col, 1), obj_types=[outh_ty, outh_ty], names=[f"O{l}a", f"O{l}b"],
                               depths=[2, 2])
        for hh in range(2):
            bufs = [Buffer(xl_ty, name=f"xl{l}_{hh}"), Buffer(xres_ty, name=f"xr{l}_{hh}"),
                    Buffer(part_ty, name=f"pt{l}_{hh}"), Buffer(scr_ty, name=f"sc{l}_{hh}"),
                    Buffer(st_ty, initial_value=np.zeros(32, dtype=np.int32), name=f"st{l}_{hh}")]
            workers.append(Worker(make_core(l, hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                  tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

    from aie.helpers.npdtypes import np_ndarray_type_get_shape

    def n_of(a):
        return int(np.prod(np_ndarray_type_get_shape(a)))

    WAN, WBN, LMN, AN, SN = n_of(WA), n_of(WB), n_of(LM), n_of(ACT), n_of(ST)
    A = PL.A
    D, FF, S = S_.D, S_.FF, PL.S

    def phases(WA, WB, LM, ACT, ST, Ts, BSFs, BSSs, NFs, NSs, ins, outs):
        O = PL.OBJ
        NFs = [nf[:S] for nf in NFs]
        NSs = [ns[:S] for ns in NSs]

        def xin(off, nx):  # the linear phases' inputs: B = 1 reads sequence 0 alone
            return kv_taps(PL, AN, off, nx) if B == 1 else xtaps(PL, AN, off, nx, B)

        def xout(off, nobj):  # and their outputs
            return _outs(AN, off, nobj) if B == 1 else outs_b(PL, AN, off, nobj, B)

        def hout():
            # HDRAIN: lane 0's B x D / 64 hidden-state objects (each [core 0's 32 | core 1's 32], so D values in order
            # per sequence), sequence by sequence in the stream, into each sequence's H region
            n64 = D // 64
            if B == 1:
                return _outs(AN, A["H"], n64)
            return TensorAccessPattern((AN,), A["H"], [1, B, n64, 64], [0, PL.ACTS, 64, 1])

        def gemv(W, WN, x_off, nx, norm_off, mat_off, pl, K, out_off, per_panel=64, mat=None, hdrain=False):
            # mat: the gen_spec matrix name (qkv o w13 w2 conv1 conv2 lm), which gives its panel size (int4 or not).
            # hdrain (the LM head with HDRAIN): lane 0's hidden-state objects follow its logits on the same channel,
            # in the same task group (the cores send them in the phase after the LM head). Shim BDs: a Shim tile
            # serves lanes 2c and 2c + 1, 3 fills and 1 drain each, plus this 1 on tile 0: 9 of 16
            st_ = gs.starts(pl)
            tg = TaskGroup()
            for l in range(gs.LANES):
                ins[l].fill(ACT, tap=xin(x_off, nx), group=tg)
                if norm_off is not None:
                    ins[l].fill(W, tap=taps(PL, WN, norm_off, 1), group=tg)
                ins[l].fill(W, tap=taps(PL, WN, mat_off + st_[l] * PL.panel(K, mat), pl[l] * PL.kt(K, mat)), group=tg)
            for l in range(gs.LANES):
                nobj = pl[l] * per_panel // 64
                outs[l].drain(ACT, tap=xout(out_off + st_[l] * per_panel, nobj), wait=True, group=tg)
            if hdrain:
                outs[0].drain(ACT, tap=hout(), wait=True, group=tg)
            tg.finish()

        def down_b(W, WN, w_off):  # B = 2: W2S K slices; the outputs come after the last
            st_ = gs.starts(PL.P_W2)
            # slice h takes PL.W2KT[h] K tiles; with a bias, the last slice's count includes its object (the 1 sits
            # right behind the activations and their zero padding, at A["M"] + FF_W2), so the slices cover all of K2's
            # tiles
            K2 = PL.K_W2
            kpo_w2 = PL.kpo("w2")  # k per w2 object (256 when w2 is int4)
            slices = []  # (k_off, nk) per slice
            k_off = 0
            for h in range(W2S):
                slices.append((k_off, PL.W2KT[h]))
                k_off += PL.W2KT[h]
            assert k_off == PL.kt(K2, "w2")
            # a Shim tile serves 2 lanes and holds at most 16 active BDs; each slice takes 2 per lane (ACT and W
            # fills) and the drain 1, so up to 3 slices fit one task group (14 BDs). With 4 slices (18 BDs), slices 0
            # and 1 go first in their own group (8 BDs), and waiting on each lane's last W fill frees them before the
            # rest. This cannot deadlock: the outputs only come after the last slice, so the cores drain nothing
            # while the first group runs
            chunks = [slices] if W2S <= 3 else [slices[:2], slices[2:]]
            for c, chunk in enumerate(chunks):
                final = c == len(chunks) - 1
                tg = TaskGroup()
                for l in range(gs.LANES):
                    for j, (k_off, nk) in enumerate(chunk):
                        ins[l].fill(ACT, tap=xtaps(PL, AN, A["M"] + k_off * kpo_w2, 1, B), group=tg)
                        wtap = wtaps_half(PL, WN, w_off + st_[l] * PL.panel(K2, "w2") + k_off * O, PL.P_W2[l], nk, K2,
                                         mat="w2")
                        if not final and j == len(chunk) - 1:
                            ins[l].fill(W, tap=wtap, wait=True, group=tg)
                        else:
                            ins[l].fill(W, tap=wtap, group=tg)
                if final:
                    for l in range(gs.LANES):
                        nobj = PL.P_W2[l]
                        outs[l].drain(ACT, tap=outs_b(PL, AN, A["F"] + st_[l] * 64, nobj, B), wait=True, group=tg)
                tg.finish()

        for i, kind in enumerate(S_.kinds):
            W, WN = (WA, WAN) if PL.wbuf(i) == 0 else (WB, WBN)
            b = PL.woff[i]
            if kind == "conv":
                lch3 = 3 * D // gs.LANES
                gemv(W, WN, A["F"], 1, b + PL.W_NORM_IN, b + PL.W_MAT1, PL.P_CONV1, D, A["BCX"], mat="conv1")
                ny = (D // 16 // 64) * 2 // 2  # 128-value y blocks per lane (YU)
                nst = (D // 16 // 64) * (S_.conv_L - 1)  # and state blocks (NSL * YU)
                for q in range(B):  # each sequence's conv: its own phase
                    cs = PL.conv_off(i, q)
                    tg = TaskGroup()
                    for l in range(gs.LANES):
                        ins[l].fill(ACT, tap=kv_taps(PL, AN, PL.act("BCX", q) + lch3 * l, 1), group=tg)
                        ins[l].fill(ST, tap=taps(PL, SN, cs + O * l, 1), group=tg)
                        ins[l].fill(W, tap=taps(PL, WN, b + PL.W_MISC + O * l, 1), group=tg)
                    for l in range(gs.LANES):
                        outs[l].drain(ACT, tap=_outs128(AN, PL.act("Y", q) + (D // gs.LANES) * l, ny), wait=True,
                                      group=tg)
                        outs[l].drain(ST, tap=_outs128(SN, cs + O * l, nst), wait=True, group=tg)
                    tg.finish()
                gemv(W, WN, A["Y"], 1, None, b + PL.W_MAT2_CONV, PL.P_OUT, D, A["O"], mat="conv2")
            else:
                gemv(W, WN, A["F"], 1, b + PL.W_NORM_IN, b + PL.W_MAT1, PL.P_QKVG, PL.K_QKV, A["QKV"], mat="qkv")
                slide = kind == "sliding"
                for q in range(B):  # each sequence's attention: its own phase
                    NBs, BS, T = (NSs[q], BSSs[q], Ts[q]) if slide else (NFs[q], BSFs[q], Ts[q])
                    kv = PL.kv_off(i, q)
                    par = PL.act("PAR_S" if slide else "PAR", q)
                    tg = TaskGroup()
                    for l in range(gs.LANES):
                        h, sp = l // S, l % S
                        ins[l].fill(ACT, tap=kv_taps(PL, AN, par, 1), group=tg)
                        ins[l].fill(ACT, tap=kv_taps(PL, AN, PL.act("QKV", q) + PL.GRP * h, 1), group=tg)
                        # the q/k norm weights: a third object only with q/k norm (without it the kernel takes two
                        # objects before the cache blocks, gen_kern d_phase S_NIN)
                        if S_.qknorm:
                            ins[l].fill(W, tap=taps(PL, WN, b + PL.W_MISC, 1), group=tg)
                        b0 = BS
                        for z in range(sp):
                            b0 = b0 + NBs[z]
                        ins[l].fill(ST, tap=kv_taps(PL, SN, kv + (h * tmax) * 2 * S_.HD + b0 * PL.BP * 2 * S_.HD, NBs[sp]),
                                    group=tg)
                    for l in range(gs.LANES):
                        h, sp = l // S, l % S
                        outs[l].drain(ACT, tap=_outs128(AN, PL.act("AP", q) + PL.APL * l, PL.APL // 128), wait=True,
                                      group=tg)
                        if sp == S - 1:
                            outs[l].drain(ST, tap=_outs128(SN, kv + (h * tmax + T) * 2 * S_.HD, PL.HC), wait=True,
                                          group=tg)
                    tg.finish()
                gemv(W, WN, A["AP"], PL.NAP, None, b + PL.W_MAT2_ATT, PL.P_OUT, PL.K_O, A["O"], mat="o")
            # K_* = the input width plus, for a matrix with a bias, its bias object's columns (gen_spec.Plan.KB)
            gemv(W, WN, A["O"], 1, b + PL.W_NORM_FFN, b + PL.W_W13, PL.P_W13, PL.K_W13, A["M"], per_panel=32, mat="w13")
            if B == 1:
                gemv(W, WN, A["M"], PL.NCOPY2, None, b + PL.W_W2, PL.P_W2, PL.K_W2, A["F"], mat="w2")
            else:
                down_b(W, WN, b + PL.W_W2)
        gemv(LM, LMN, A["F"], 1, 0, PL.W_LM, PL.P_LM, D, A["LOG"], per_panel=128, mat="lm",  # f32: 128 bf16 per panel
             hdrain=bool(PL.HDRAIN))

    return prods, conses, workers, phases


@iron.jit
def gen_token(WA: In, WB: In, LM: In, ACT: InOut, ST: InOut, *, T: I32, BSF: I32, BSS: I32,
              NF0: I32, NF1: I32, NF2: I32, NF3: I32, NF4: I32, NF5: I32, NF6: I32, NF7: I32,
              NS0: I32, NS1: I32, NS2: I32, NS3: I32, NS4: I32, NS5: I32, NS6: I32, NS7: I32,
              plan: CompileTime[str] = ""):
    PL = plan_from_json(plan)
    prods, conses, workers, phases = _design(PL, 1, WA, WB, LM, ACT, ST)

    # the parameter names name the runtime buffers (and the transfers that move them): keep them
    def seq(WA, WB, LM, ACT, ST, T, BSF, BSS, NF0, NF1, NF2, NF3, NF4, NF5, NF6, NF7,
            NS0, NS1, NS2, NS3, NS4, NS5, NS6, NS7, ins, outs):
        phases(WA, WB, LM, ACT, ST, [T], [BSF], [BSS], [[NF0, NF1, NF2, NF3, NF4, NF5, NF6, NF7]],
               [[NS0, NS1, NS2, NS3, NS4, NS5, NS6, NS7]], ins, outs)

    rt = Runtime(seq, [WA, WB, LM, ACT, ST, T, BSF, BSS, NF0, NF1, NF2, NF3, NF4, NF5, NF6, NF7,
                       NS0, NS1, NS2, NS3, NS4, NS5, NS6, NS7, prods, conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


@iron.jit
def gen_token2(WA: In, WB: In, LM: In, ACT: InOut, ST: InOut, *, T0: I32, T1: I32, BSF0: I32, BSF1: I32,
               BSS0: I32, BSS1: I32,
               NF0_0: I32, NF1_0: I32, NF2_0: I32, NF3_0: I32, NF4_0: I32, NF5_0: I32, NF6_0: I32, NF7_0: I32,
               NF0_1: I32, NF1_1: I32, NF2_1: I32, NF3_1: I32, NF4_1: I32, NF5_1: I32, NF6_1: I32, NF7_1: I32,
               NS0_0: I32, NS1_0: I32, NS2_0: I32, NS3_0: I32, NS4_0: I32, NS5_0: I32, NS6_0: I32, NS7_0: I32,
               NS0_1: I32, NS1_1: I32, NS2_1: I32, NS3_1: I32, NS4_1: I32, NS5_1: I32, NS6_1: I32, NS7_1: I32,
               plan: CompileTime[str] = ""):
    PL = plan_from_json(plan)
    assert PL.B == 2
    prods, conses, workers, phases = _design(PL, 2, WA, WB, LM, ACT, ST)

    def seq(WA, WB, LM, ACT, ST, T0, T1, BSF0, BSF1, BSS0, BSS1, NF0_0, NF1_0, NF2_0, NF3_0, NF4_0, NF5_0, NF6_0, NF7_0,
            NF0_1, NF1_1, NF2_1, NF3_1, NF4_1, NF5_1, NF6_1, NF7_1, NS0_0, NS1_0, NS2_0, NS3_0, NS4_0, NS5_0, NS6_0, NS7_0,
            NS0_1, NS1_1, NS2_1, NS3_1, NS4_1, NS5_1, NS6_1, NS7_1, ins, outs):
        phases(WA, WB, LM, ACT, ST, [T0, T1], [BSF0, BSF1], [BSS0, BSS1],
               [[NF0_0, NF1_0, NF2_0, NF3_0, NF4_0, NF5_0, NF6_0, NF7_0], [NF0_1, NF1_1, NF2_1, NF3_1, NF4_1, NF5_1, NF6_1, NF7_1]],
               [[NS0_0, NS1_0, NS2_0, NS3_0, NS4_0, NS5_0, NS6_0, NS7_0], [NS0_1, NS1_1, NS2_1, NS3_1, NS4_1, NS5_1, NS6_1, NS7_1]],
               ins, outs)

    rt = Runtime(seq, [WA, WB, LM, ACT, ST, T0, T1, BSF0, BSF1, BSS0, BSS1,
                       NF0_0, NF1_0, NF2_0, NF3_0, NF4_0, NF5_0, NF6_0, NF7_0, NF0_1, NF1_1, NF2_1, NF3_1, NF4_1, NF5_1, NF6_1, NF7_1,
                       NS0_0, NS1_0, NS2_0, NS3_0, NS4_0, NS5_0, NS6_0, NS7_0, NS0_1, NS1_1, NS2_1, NS3_1, NS4_1, NS5_1, NS6_1, NS7_1,
                       prods, conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()
