# phoenix-npu-llm decode engine, host side. Derived from a model-specific first version (LFM3-1.7B only, Engine
# and Prefill): weights are found by role in the checkpoint (gen_spec.Spec.names), packed in the order gen_spec.Plan
# chooses, and the per-token geometry / prefill follow the model's head layout, layer kinds and small-op set.
#
#   eng = Engine(model_dir, Tune(...), log)   # packs the weights, compiles gen_design.gen_token, warms up
#   logits = eng.step(token, position)        # one token on the NPU (one run)
#   logits = eng.feed(prompt_ids)             # prompt: prefill (NPU GEMMs + CPU small ops) + the last token
#   lg0, lg1 = eng.step_verify(tok, draft, t) # tune batch=2 shared_kv=1: tok at t and a draft token at t + 1 in one
#                                             # run on one sequence's KV cache (2-token speculative verify; a miss
#                                             # without a draft runs eng.step, the batch-1 program, at no extra cost)
# Start-up order: the NPU programs are compiled first (from the plan alone, as gen_fit.py does), then the buffers are
# allocated and the weights packed, so the compiler's memory peak never sits on top of the pinned weight buffers.
# Packed-weight cache: the packed buffers are kept on disk (<NPU_CACHE_HOME or ~/.npu/cache>/packed, or the folder
# NPU_PACK_CACHE names; NPU_PACK_CACHE=0 turns it off) under a SHA-256 key over the checkpoint headers, the plan's
# weight layout, the packing code and the int4 recipe, and read straight into the NPU buffers on the next start.
# int4 recipes are looked up in the order PACK_RECIPES_W4 (offline ones first; NPU_W4_RECIPE=a,b overrides the
# order and the set); only rtn_v1 (q4_into) can be packed here, the others come from an offline packer's cache file.
import ctypes
import hashlib
import inspect
import json
import os
import shutil
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
import aie.iron as iron
import aie.utils as aie_utils
import pyxrt
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
from ml_dtypes import bfloat16

import gen_design as gd
import gen_family as gf
import gen_spec as gs
import prefill_gemm as pg
from gen_spec import NPUFault  # noqa: F401  (re-exported: ge.NPUFault)
from spec_draft import PromptLookup, spec_generate  # noqa: F401  (re-exported: ge.PromptLookup, ge.spec_generate)

TO_DEV = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM_DEV = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
SW = [0, 2, 1, 3]  # logits(): the 4 blocks of 16 f32 of a 64-row LM panel back in vocabulary order
COMPLETED = pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_gb():
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def bfv(t):
    return torch.from_numpy(t.data.view(np.uint16)).view(torch.bfloat16)


class STReader:
    """safetensors (one or several files) without mmap: a mapped checkpoint stays in the working set next to the NPU
    buffers"""

    def __init__(self, model_dir):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        self.where = {}
        self.fhs = []
        self.files = []  # per file: name, size, modification time (ns), SHA-256 of its header (the pack cache key)
        for fn in files:
            fh = open(os.path.join(model_dir, fn), "rb", buffering=0)
            n = struct.unpack("<Q", fh.read(8))[0]
            raw = fh.read(n)
            hdr = json.loads(raw)
            for k, m in hdr.items():
                if k != "__metadata__":
                    self.where[k] = (fh, 8 + n, m)
            self.fhs.append(fh)
            st = os.fstat(fh.fileno())
            self.files.append((fn, st.st_size, st.st_mtime_ns, hashlib.sha256(raw).hexdigest()))

    def keys(self):
        return list(self.where)

    def get(self, k):
        fh, base, m = self.where[k]
        s, e = m["data_offsets"]
        dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[m["dtype"]]
        fh.seek(base + s)
        buf = bytearray(e - s)
        fh.readinto(buf)
        return torch.frombuffer(buf, dtype=dt).view(*m["shape"]).to(torch.bfloat16)

    def get_rows(self, k, r0, r1):
        """rows r0..r1-1 of a 2-D tensor (bf16), read from the file without the rest of it"""
        fh, base, m = self.where[k]
        dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[m["dtype"]]
        n, cols = m["shape"]
        assert 0 <= r0 <= r1 <= n, (k, r0, r1, n)
        row = cols * dt.itemsize
        fh.seek(base + m["data_offsets"][0] + r0 * row)
        buf = bytearray((r1 - r0) * row)
        fh.readinto(buf)
        return torch.frombuffer(buf, dtype=dt).view(r1 - r0, cols).to(torch.bfloat16)

    def memmap_u16(self, k):
        """a bf16 tensor as a read-only uint16 memory map of its bytes in the file (only the rows read become resident),
        or None for other dtypes"""
        fh, base, m = self.where[k]
        if m["dtype"] != "BF16":
            return None
        return np.memmap(fh.name, dtype=np.uint16, mode="r", offset=base + m["data_offsets"][0], shape=tuple(m["shape"]))

    def close(self):
        for fh in self.fhs:
            fh.close()


def rows_map(f, k):
    """a read-only memory map of a 2-D checkpoint tensor in its own dtype (bf16 as its uint16 bits, f16, f32) and
    whether it is bf16: reading some rows makes only those resident (the LM head rows of the int4 LM head's top-K
    rescoring). Outside STReader, whose source is part of the pack cache key"""
    fh, base, m = f.where[k]
    dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[m["dtype"]]
    mm = np.memmap(fh.name, dtype=dt, mode="r", offset=base + m["data_offsets"][0], shape=tuple(m["shape"]))
    return mm, m["dtype"] == "BF16"


# ---- the engine's row orders (applied to a weight matrix, or to an index column to get the stored order) ----

def w13_rows(w1, w3):
    # per 64 channels, two panels: [w1 0-15 | w3 0-15 | w1 32-47 | w3 32-47], [w1 16-31 | w3 16-31 | w1 48-63 |
    # w3 48-63]. Core 0 emits the gated channels of each panel's first 32 rows (0-15, then 16-31), core 1 those of
    # the last 32 (32-47, 48-63), so the memtile's [core 0 | core 1] join gives channels 0-63 in natural order
    FF, K = w1.shape
    a = w1.reshape(FF // 64, 2, 2, 16, K)
    b = w3.reshape(FF // 64, 2, 2, 16, K)
    return torch.stack([a[:, 0], b[:, 0], a[:, 1], b[:, 1]], dim=2).reshape(2 * FF, K)


def inproj_rows(w, D):
    return w.reshape(3, gs.LANES, D // gs.LANES, -1).permute(1, 0, 2, 3).reshape(3 * D, -1)


def qkvg_rows(PL, q, k, v, g):
    s = PL.spec
    K = q.shape[1]
    HD, QPK = s.HD, PL.QPK
    grp = torch.zeros(s.NKV * PL.GRP, K, dtype=q.dtype)
    for h in range(s.NKV):
        b = PL.GRP * h
        grp[b:b + QPK * HD] = q[QPK * HD * h:QPK * HD * (h + 1)]
        grp[b + QPK * HD:b + QPK * HD + HD] = k[HD * h:HD * (h + 1)]
        grp[b + QPK * HD + HD:b + QPK * HD + 2 * HD] = v[HD * h:HD * (h + 1)]
        if g is not None:
            grp[b + QPK * HD + 2 * HD:b + QPK * HD + 2 * HD + QPK] = g[QPK * h:QPK * (h + 1)]
    return grp


def y_perm(D):
    lch, cpc = D // gs.LANES, D // 16
    return np.array([lch * l + cpc * hh + 64 * k + i for l in range(gs.LANES) for k in range(cpc // 64)
                     for hh in range(2) for i in range(64)])


def inverse(perm):
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    return inv


def tile_into(dst, W):
    N, K = W.shape
    dst.view(N // 64, K // 64, 64, 64).copy_(W.reshape(N // 64, 64, K // 64, 64).permute(0, 2, 1, 3))


PACK_BLOCK_ELEMS = 1 << 21  # q8_into / q4_into: weight elements per row block (8 MB per f32 temporary)


def _block_rows(K, block, elems=PACK_BLOCK_ELEMS):
    """rows per packing step: whole 64-row panels, at most `block`, and at most about `elems` elements of K columns
    (at least one panel), so the f32 temporaries stay a few MB whatever the input width"""
    return max(64, min(block, elems // max(K, 1)) // 64 * 64)


def q8_into(dst, W, block=4096, kb=0):
    """int8 with one bf16 scale per row per 64 k; per panel and k-tile two halves [32 rows x 64 int8 | 32 scales].
    Each half's 2,048 int8 bytes are in mmul<2,8,8> tile order (4 nb, 8 kb, 8 k, 8 n): row 8 nb + n, k 8 kb + k at
    byte ((nb * 8 + kb) * 8 + k) * 8 + n, one 64-byte [8 k][8 n] tile per (nb, kb); the 32 bf16 scales at bytes
    2048 .. 2111 stay in row order.
    kb: the last kb columns of W are a bias object (the bias in the first of them, zeros in the rest). A bias is
    stored exactly: int8 1 in its column and the bias itself, a bf16, as the row's scale (the prompt GEMM computes
    1 x scale; the decode cores compute 16384 x 2^-14 x scale, the bias column's activation 1 being quantized to
    16384 with the power-of-two scale 2^-14, both exact); the general rule would make it 127 x bf16(|b| / 127), one
    more rounding"""
    N, K = W.shape
    if kb:
        K -= kb
        dall = dst.view(torch.uint8).view(N // 64, (K + kb) // 64, 2, 2112)
        dall[:, K // 64:] = 0
        bt = dall[:, K // 64]                                        # (panels, 2 halves, 2112): the bias's k-tile
        bt[:, :, :2048].view(N // 64, 2, 4, 8, 8, 8)[:, :, :, 0, 0, :] = 1  # k 0 (kb 0, k 0) of each of the 32 rows
        bt[:, :, 2048:] = W[:, K].contiguous().view(torch.uint8).view(N // 64, 2, 64)
        db = dall[:, :K // 64]
    G = K // 64
    if not kb:
        db = dst.view(torch.uint8).view(N // 64, G, 2, 2112)
    # row blocks by element count; two f32 scratch buffers reused across blocks (the input block and one temporary)
    block = _block_rows(K, block)
    wbuf = torch.empty(min(block, N) * K, dtype=torch.float32)
    tbuf = torch.empty_like(wbuf)
    for r0 in range(0, N, block):
        n = min(block, N - r0)
        wf = wbuf[:n * K].view(n, K)
        wf.copy_(W[r0:r0 + n, :K])  # bf16 -> f32 is exact (a bias column behind K is left out)
        wf = wf.view(n, G, 64)
        t = tbuf[:n * K].view(n, G, 64)
        s_ = (torch.abs(wf, out=t).amax(2).clamp_min(1e-12) / 127.0).to(torch.bfloat16)
        q = torch.div(wf, s_.float()[..., None], out=t).round_().clamp_(-127, 127).to(torch.int8)
        P0, P1 = r0 // 64, (r0 + n) // 64
        # (p, hh, nb, n, g, kb, k) -> (p, g, hh, nb, kb, k, n): W[p*64 + hh*32 + nb*8 + n, g*64 + kb*8 + k]
        qt = q.view(P1 - P0, 2, 4, 8, G, 8, 8).permute(0, 4, 1, 2, 5, 6, 3).reshape(P1 - P0, G, 2, 2048)
        db[P0:P1, :, :, :2048] = qt.view(torch.uint8)
        db[P0:P1, :, :, 2048:] = s_.view(P1 - P0, 2, 32, G).permute(0, 3, 1, 2).contiguous().view(torch.uint8).view(P1 - P0, G, 2, 64)


Q4_ALPHAS = (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)  # q4_into's scale shrink factors (x amax / 7.5)


def q4_into(dst, W, block=1024, kb=0):
    """signed int4 ([-8, 7]) with one bf16 scale per row per 128 k (W4A16 g128). Per panel and 128-k group two halves
    [32 rows x 128 int4 | 32 scales] of 2,112 bytes, so a 256-k weight object (8,448 bytes) holds two groups. Each
    half's 2,048 bytes are 64 tiles in mmul<2,8,8> tile order (4 nb, 16 kb, 8 k, 8 n), 32 bytes a tile: row 8 nb + n,
    k 8 kb + k is element ((nb * 16 + kb) * 8 + k) * 8 + n of the half, element 2i in the low nibble of byte i and
    element 2i + 1 in the high nibble (two's complement, the order aie::unpack reads); the 32 bf16 scales at bytes
    2048 .. 2111 stay in row order, as in q8_into.
    Scale per row and group: of s = bf16(amax x alpha / 7.5) over the alphas Q4_ALPHAS, the one whose rounding
    q = clamp(round(w / s), -8, 7) has the least squared error sum (w - q s)^2 over the group's 128 values.
    block: at most this many rows per step (whole 64-row panels), and at most about PACK_BLOCK_ELEMS elements, so the
    two reused f32 scratch buffers stay a few MB for a wide matrix too. The search keeps only the best error and scale
    per row and group; the int4 values are rounded once from the chosen scale afterwards, with the same expression,
    so the bytes are those of keeping each candidate's rounding.
    kb: the last kb columns of W are a bias object (the bias in the first of them, zeros in the rest; kb = 256, two
    groups). As in q8_into the bias is stored exactly: int4 1 at k 0 of the first group, the bias as the row's scale,
    the second group all zeros"""
    N, K = W.shape
    if kb:
        K -= kb
        dall = dst.view(torch.uint8).view(N // 64, (K + kb) // 128, 2, 2112)
        dall[:, K // 128:] = 0
        bt = dall[:, K // 128]                                       # (panels, 2 halves, 2112): the bias's group
        # k 0 (kb 0, k 0) of each of the 32 rows: bytes (nb, kb = 0, k = 0, 0..3) each hold two int4 1s
        bt[:, :, :2048].view(N // 64, 2, 4, 16, 8, 4)[:, :, :, 0, 0, :] = 0x11
        bt[:, :, 2048:] = W[:, K].contiguous().view(torch.uint8).view(N // 64, 2, 64)
        db = dall[:, :K // 128]
    G = K // 128
    if not kb:
        db = dst.view(torch.uint8).view(N // 64, G, 2, 2112)
    block = _block_rows(K, block)
    wbuf = torch.empty(min(block, N) * K, dtype=torch.float32)
    tbuf = torch.empty_like(wbuf)
    for r0 in range(0, N, block):
        n = min(block, N - r0)
        wf = wbuf[:n * K].view(n, K)
        wf.copy_(W[r0:r0 + n, :K])  # bf16 -> f32 is exact (a bias object behind K is left out)
        wf = wf.view(n, G, 128)
        t = tbuf[:n * K].view(n, G, 128)
        amax = torch.abs(wf, out=t).amax(2).clamp_min(1e-12)
        best_err = torch.full_like(amax, float("inf"))
        best_s = torch.zeros(amax.shape, dtype=torch.bfloat16)
        for alpha in Q4_ALPHAS:
            s = (amax * (alpha / 7.5)).clamp_min(1e-12).to(torch.bfloat16)
            sf = s.float().clamp_min(1e-12)[..., None]
            torch.div(wf, sf, out=t).round_().clamp_(-8, 7)       # q = clamp(round(w / s), -8, 7)
            torch.sub(wf, t.mul_(sf), out=t)                      # w - q s
            err = t.pow_(2).sum(2)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
            del s, sf, err, better
        # the chosen scale's rounding, the same expression as in the search
        q = torch.div(wf, best_s.float().clamp_min(1e-12)[..., None], out=t).round_().clamp_(-8, 7).to(torch.int8)
        P0, P1 = r0 // 64, (r0 + n) // 64
        # (p, hh, nb, n, g, kb, k) -> (p, g, hh, nb, kb, k, n): W[p*64 + hh*32 + nb*8 + n, g*128 + kb*8 + k], then
        # adjacent n (2i, 2i + 1) as the low / high nibble of one byte
        qt = q.view(P1 - P0, 2, 4, 8, G, 16, 8).permute(0, 4, 1, 2, 5, 6, 3).reshape(P1 - P0, G, 2, 2048, 2)
        qu = qt.view(torch.uint8)  # two's complement bytes; the low nibble is the int4 value
        db[P0:P1, :, :, :2048] = (qu[..., 0] & 0x0F) | ((qu[..., 1] & 0x0F) << 4)
        db[P0:P1, :, :, 2048:] = best_s.view(P1 - P0, 2, 32, G).permute(0, 3, 1, 2).contiguous().view(torch.uint8).view(P1 - P0, G, 2, 64)
        del wf, t, amax, best_err, best_s, q, qt, qu


def rms(x, w, eps, rb=2048, n=None):
    """HF-style RMSNorm on bf16: normalize in f32, back to bf16, times the bf16 weight (row blocks of rb). n: the
    mean runs over n values (a model run wider than its hidden size: the rest of x is zero channels)"""
    if x.dim() >= 2 and x.shape[0] > rb:
        return torch.cat([rms(x[r:r + rb], w, eps, rb, n) for r in range(0, x.shape[0], rb)])
    xf = x.float()
    ms = xf.pow(2).mean(-1, keepdim=True) if n is None else xf.pow(2).sum(-1, keepdim=True) / n
    return w * (xf * torch.rsqrt(ms + eps)).to(torch.bfloat16)


# ---- packed-weight disk cache ----
# File: PACK_MAGIC, the JSON header's length (u64), the JSON header (key, recipe, sections with offset and bytes,
# the small tensors), then each section at a PACK_ALIGN boundary (WA, WB, LM: the NPU buffers' bytes as packed;
# SMALL: the bf16 vectors the prefill keeps, Engine.small and final_norm), then PACK_END. Written to a temporary
# name and renamed, so a file under its final name is complete.
PACK_FORMAT = 1
PACK_MAGIC = b"NPUPACK1"
PACK_END = b"NPUPEND1"
PACK_ALIGN = 4096
PACK_RECIPE_ONLINE = "rtn_v1"                        # what Engine packs itself: q4_into (int4), q8_into, tile_into
PACK_RECIPES_W4 = ("gptq_v1", "awq_v1", "rtn_v1")    # int4 lookup order: offline packers' recipes first
PACK_CHUNK = 64 << 20                                # bytes per read / write call (Windows caps one call at 2 GB)
PACK_KEEP = 2                                        # rtn_v1 files kept per model and format (most recently used)
# Plan attributes that place or shape packed bytes (the lane splits do not: weights are stored panel by panel)
_PACK_PLAN = ("w8", "w4", "OBJ", "KPO", "KB", "W4M", "GRP", "QPK", "QD", "Vp", "NORM_IN", "W_NORM_IN", "W_NORM_FFN",
              "W_MISC", "W_W13", "W_W2", "W_MAT1", "W_MAT2_CONV", "W_MAT2_ATT", "W_SIZE", "W_LM", "W_SIZE_LM", "SPLIT",
              "woff", "WAN", "WBN", "FF_W2")
_PACK_SPEC = ("arch", "D", "D_ckpt", "FF", "NL", "NH", "NH_ckpt", "NKV", "HD", "V", "eps", "tied", "act", "kinds",
              "window", "conv_L", "postnorm", "gate", "qknorm", "embed_scale")


def pack_cache_dir(opt=None):
    """the packed-weight cache folder, or None when off. opt (Engine's pack_cache): False = off, a string = that
    folder, None / True = the environment: NPU_PACK_CACHE=0 (or off / no / false) off, NPU_PACK_CACHE=<folder>, else
    <NPU_CACHE_HOME, default ~/.npu/cache, as IRON's compile cache>/packed"""
    if opt is False:
        return None
    if isinstance(opt, str) and opt:
        return opt
    v = os.environ.get("NPU_PACK_CACHE", "").strip()
    if v.lower() in ("0", "off", "no", "false"):
        return None
    if v and v.lower() not in ("1", "on", "yes", "true"):
        return v
    home = os.environ.get("NPU_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".npu", "cache")
    return os.path.join(home, "packed")


def pack_recipes(PL):
    """recipes to look up, in order: int4 PACK_RECIPES_W4 or NPU_W4_RECIPE=a,b (its order, only those); else the
    online one"""
    if not PL.w4:
        return (PACK_RECIPE_ONLINE,)
    v = os.environ.get("NPU_W4_RECIPE", "").strip()
    return tuple(r.strip() for r in v.split(",") if r.strip()) if v else PACK_RECIPES_W4


def _pack_sources(recipe):
    """the source of the code that decides the packed bytes. An offline recipe owns its int4 rounding, so q4_into
    (and its candidate scales) is left out of its key: a change to the online search does not void offline files"""
    fns = [STReader, tile_into, q8_into, _block_rows, w13_rows, inproj_rows, qkvg_rows, y_perm, bfv,
           Engine.put_mat, Engine.biased, Engine.pack_lm, Engine.pack_layer]  # STReader: F16 / F32 -> bf16
    if recipe == PACK_RECIPE_ONLINE:
        fns.append(q4_into)
    src = [inspect.getsource(f) for f in fns]
    src.append(f"PACK_BLOCK_ELEMS={PACK_BLOCK_ELEMS} LM_ROWS={Engine.LM_ROWS}")
    if recipe == PACK_RECIPE_ONLINE:
        src.append(f"Q4_ALPHAS={Q4_ALPHAS!r}")
    src.append(open(os.path.abspath(gf.__file__), "rb").read().decode("utf-8", "replace"))  # Weights, family table
    src.append(open(os.path.abspath(gs.__file__), "rb").read().decode("utf-8", "replace"))  # roles, matrix sizes
    return src


def pack_key(f, spec, PL, recipe):
    """SHA-256 (hex) over everything that decides the packed bytes: the checkpoint (each safetensors file's name,
    size, modification time and header bytes; config.json), the model as the engine sees it, the plan's weight
    layout, the packing code and the recipe. An offline packer computes the same key for the file it writes"""
    h = hashlib.sha256()

    def part(tag, data):
        data = data if isinstance(data, bytes) else str(data).encode()
        h.update(f"{tag}\0{len(data)}\0".encode())
        h.update(data)

    part("format", PACK_FORMAT)
    part("recipe", recipe)
    part("files", json.dumps(f.files))
    part("config", open(os.path.join(spec.dir, "config.json"), "rb").read())
    part("describe", spec.describe())
    part("spec", json.dumps({k: getattr(spec, k, None) for k in _PACK_SPEC}, sort_keys=True, default=str))
    part("spec_more", json.dumps(dict(bias=sorted(spec.bias), bias_mats=sorted(spec.bias_mats),
                                      scale=getattr(spec, "scale", None), rope_perm=getattr(spec, "rope_perm", None)),
                                 sort_keys=True, default=str))
    part("plan", json.dumps({k: getattr(PL, k) for k in _PACK_PLAN}, sort_keys=True, default=str))
    for i, s in enumerate(_pack_sources(recipe)):
        part(f"src{i}", s)
    return h.hexdigest()


def pack_path(cache_dir, spec, PL, recipe, key):
    fmt = "w4" if PL.w4 else ("w8" if PL.w8 else "bf16")
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in os.path.basename(spec.dir.rstrip("\\/")))
    return os.path.join(cache_dir, f"{name}-{fmt}-{recipe}-{key[:16]}.npk")


def _u8(buf):
    """a writable uint8 numpy view of an NPU buffer's host memory (or of an array)"""
    a = buf.data if hasattr(buf, "data") and not isinstance(buf, np.ndarray) else buf
    return a.view(np.uint8).reshape(-1)


def _io_all(fn, mv):
    """fn (readinto / write) over all of the memoryview mv in PACK_CHUNK pieces; False if the file ended early"""
    pos, n = 0, len(mv)
    while pos < n:
        k = fn(mv[pos:min(n, pos + PACK_CHUNK)])
        if not k:
            return False
        pos += k
    return True


def write_pack(path, meta, big, small, log=print):
    """write a pack file: meta (dict: key, recipe, ...; the sections are added), big: [(name, uint8 array)] (WA, WB,
    LM), small: {name: bf16 tensor}. Atomic (a temporary file in the same folder, then os.replace). Returns True when
    written; on any failure (no space, I/O error) logs, removes the temporary file and returns False"""
    d = os.path.dirname(path) or "."
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        os.makedirs(d, exist_ok=True)
        sm, so = [], 0
        sbytes = []
        for name, t in small.items():
            if t.dtype != torch.bfloat16:
                raise ValueError(f"small tensor {name} is {t.dtype}, not bfloat16")
            b = t.contiguous().view(torch.int16).numpy().tobytes()
            sm.append(dict(name=name, shape=list(t.shape), offset=so, nbytes=len(b)))
            sbytes.append(b)
            so += len(b)
        hlen = 0
        for _ in range(4):  # the header's own length places the first section: room for it plus 1 KB of slack
            off = -(-(16 + hlen + 1024) // PACK_ALIGN) * PACK_ALIGN
            secs = []
            for name, a in list(big) + [("SMALL", None)]:
                nb = so if a is None else int(a.nbytes)
                secs.append(dict(name=name, offset=off, nbytes=nb))
                off = -(-(off + nb) // PACK_ALIGN) * PACK_ALIGN
            m = dict(meta, format=PACK_FORMAT, sections=secs, small=sm, file_bytes=off + len(PACK_END))
            hdr = json.dumps(m, sort_keys=True).encode()
            if 16 + len(hdr) <= secs[0]["offset"]:
                break
            hlen = len(hdr)
        else:
            raise ValueError("pack header does not settle")
        total = off + len(PACK_END)
        free = shutil.disk_usage(d).free
        if free < total + (1 << 30):
            log(f"pack cache: not written ({total / 2**30:.2f} GB needed + 1 GB margin, {free / 2**30:.2f} GB free in {d})")
            return False
        with open(tmp, "wb", buffering=0) as fh:
            fh.write(PACK_MAGIC + struct.pack("<Q", len(hdr)) + hdr)
            for s, (name, a) in zip(secs, list(big) + [("SMALL", None)]):
                fh.seek(s["offset"])
                if a is None:
                    for b in sbytes:
                        if not _io_all(fh.write, memoryview(b)):
                            raise OSError("short write")
                elif not _io_all(fh.write, memoryview(a)):
                    raise OSError("short write")
            fh.seek(total - len(PACK_END))
            fh.write(PACK_END)
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return True
    except Exception as e:
        log(f"pack cache: not written ({type(e).__name__}: {e})")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def read_pack_header(path):
    """the JSON header of a pack file, checked for magic, format, length and end marker; None if it is not one"""
    try:
        with open(path, "rb", buffering=0) as fh:
            head = fh.read(16)
            if len(head) != 16 or head[:8] != PACK_MAGIC:
                return None
            n = struct.unpack("<Q", head[8:])[0]
            if n > (16 << 20):
                return None
            m = json.loads(fh.read(n))
            if m.get("format") != PACK_FORMAT or os.fstat(fh.fileno()).st_size != m.get("file_bytes"):
                return None
            fh.seek(m["file_bytes"] - len(PACK_END))
            if fh.read(len(PACK_END)) != PACK_END:
                return None
            return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _pack_prune(cache_dir, keep_path, log=print):
    """keep the PACK_KEEP most recently used rtn_v1 files of keep_path's model and format (other keys: older packing
    code, a changed checkpoint); remove temporary files older than a day. Offline recipes' files are never removed"""
    try:
        base = os.path.basename(keep_path)
        stem = base.rsplit("-", 1)[0] + "-"  # <model>-<fmt>-<recipe>-
        if not stem.endswith(f"-{PACK_RECIPE_ONLINE}-"):
            return
        now = time.time()
        mine = []
        for fn in os.listdir(cache_dir):
            p = os.path.join(cache_dir, fn)
            if ".npk.tmp." in fn and now - os.path.getmtime(p) > 86400:
                os.remove(p)
            elif fn.startswith(stem) and fn.endswith(".npk"):
                mine.append((os.path.getmtime(p), p))
        for _, p in sorted(mine, reverse=True)[PACK_KEEP:]:
            if p != keep_path:
                os.remove(p)
                log(f"pack cache: removed old {os.path.basename(p)}")
    except OSError:
        pass


class Engine:
    def __init__(self, model_dir, tune, log=print, pack_cache=None):
        """pack_cache: the packed-weight disk cache (pack_cache_dir): None = as the environment says (on by
        default), False = off, a folder name = that folder"""
        t0 = time.perf_counter()
        self.log = log
        f = STReader(model_dir)
        self.spec = spec = gs.Spec(model_dir, f.keys())
        self.tune = tune
        self.PL = PL = gs.Plan(spec, tune)
        bad = gf.check_checkpoint(spec, {k: tuple(m[2]["shape"]) for k, m in f.where.items()})
        if bad:
            raise ValueError("the checkpoint does not match the family description: " + "; ".join(bad[:8]))
        self.tmax = tune.tmax
        self.B = PL.B          # rows per batch-2 run (ACT regions)
        # sequences of state (KV caches): B, or 1 with shared_kv (both rows of a batch-2 run are one sequence, so the
        # batch-1 program on sequence 0 and the batch-2 verify step share one KV cache and the same weights)
        self.shared_kv = bool(PL.SHKV)
        self.nseq = PL.NSEQ
        log(f"model {os.path.basename(model_dir)}: {spec.describe()}")
        log(f"plan: {json.dumps(PL.summary())}")
        tys = dict(WA=np.ndarray[(PL.WAN,), np.dtype[bfloat16]], WB=np.ndarray[(PL.WBN,), np.dtype[bfloat16]],
                   LM=np.ndarray[(PL.W_SIZE_LM,), np.dtype[bfloat16]], ACT=np.ndarray[(PL.ACTN,), np.dtype[bfloat16]],
                   ST=np.ndarray[(PL.STN,), np.dtype[bfloat16]])
        # sequence 0 alone: the batch-1 program, same buffers (the batch-2 plan's res32 decision included, so both
        # programs compute the residual stream the same way; shared_kv is a batch-2 option, not passed on)
        tune1 = gs.Tune(**{**{k: v for k, v in tune.as_dict().items() if k != "shared_kv"}, "batch": 1})
        # build fingerprints (gen_design.build_fp): the plan string carries them, results record them
        p1 = gd.plan_json(model_dir, tune1)
        self.fp1 = json.loads(p1)["fp"]
        d = gd.gen_token.specialize(**tys, plan=p1)
        d2 = None
        if self.B == 2:  # both sequences per run (tune batch=2; shared_kv: one sequence at two positions)
            p2 = gd.plan_json(model_dir, tune)
            self.fp2 = json.loads(p2)["fp"]
            d2 = gd.gen_token2.specialize(**tys, plan=p2)
        else:
            self.fp2 = None
        # compile from the plan alone (the buffer types), before any NPU buffer exists: the compiler's memory peak
        # does not sit on top of 1-2 GB of pinned weights, and a failed compile does not throw packing work away.
        # The calls below then find the builds in IRON's disk cache
        self._precompile([("decode", d)] + ([("batch-2 verify" if self.shared_kv else "batch-2 decode", d2)]
                                            if d2 is not None else []))
        self.act = iron.zeros((PL.ACTN,), dtype=bfloat16, device="npu")
        self.st = iron.zeros((PL.STN,), dtype=bfloat16, device="npu")
        self.wab = [iron.zeros((PL.WAN,), dtype=bfloat16, device="npu"), iron.zeros((PL.WBN,), dtype=bfloat16, device="npu")]
        self.lm = None
        self.small = {}
        self.pack = self._load_or_pack(f, pack_cache)
        gn = spec.global_names()
        self.lm_u16 = self.lm.data.view(np.uint16)
        # the token rows for the embedding input: from the bf16 LM tiles when tied, else (int8 tiles, or untied) a memory
        # map of the checkpoint's embedding (instead of a 0.3-0.6 GB copy in RAM; same values)
        self.emb = None
        if not (spec.tied and not PL.w8):
            self.emb = f.memmap_u16(gn["embed"])
            if self.emb is None:  # not stored as bf16: a converted copy in RAM
                self.emb = f.get(gn["embed"]).view(torch.int16).numpy().view(np.uint16)
        # int4 LM head (Plan.LM_TOPK > 0): the bf16 rows the top-K rescoring reads (logits), the embedding's (tied)
        # or a memory map of the checkpoint's LM head (untied), so K rows cost K x D x 2 bytes of reads and no RAM
        self.lm_topk = PL.LM_TOPK
        self.lm_rows, self.lm_rows_bf16 = None, True
        if self.lm_topk:
            if spec.tied:
                self.lm_rows = self.emb
            else:
                self.lm_rows, self.lm_rows_bf16 = rows_map(f, gn["lm_head"])
            log(f"LM head int4: the top {self.lm_topk} logits of every step recomputed from the checkpoint's rows")
        f.close()
        fmt = "int4" if PL.w4 else ("int8" if PL.w8 else "bf16")
        how = "loaded from the pack cache" if self.pack["cache"] == "hit" else "packed"
        log(f"weights {how} in {self.pack['seconds']:.1f}s ({fmt}, recipe {self.pack['recipe']}; start-up so far "
            f"{time.perf_counter() - t0:.1f}s), available {avail_gb():.2f} GB")
        self.rot = gf.Rotary(model_dir, spec)
        self.act_u16 = self.act.data.view(np.uint16)
        self.act_i32 = self.act.data.view(np.int32)
        self.act_f32 = self.act.data.view(np.float32)
        # the down projection's input past each sequence's FF MLP activations: zeros up to Plan.FF_W2 (zero-padded K;
        # no NPU transfer writes there), then the input of its bias object, a 1 (and zeros)
        if PL.K_W2 != spec.FF:
            for q in range(PL.B):
                m0 = PL.act("M", q)
                self.act_u16[m0 + spec.FF:m0 + PL.K_W2] = 0
                if PL.KB["w2"]:
                    self.act_u16[m0 + PL.FF_W2] = 0x3F80
            self.act.buffer_object().sync(TO_DEV)
        self.st_u16 = self.st.data.view(np.uint16)
        self.actbo = self.act.buffer_object()
        self.stbo = self.st.buffer_object()
        # batch 2: sub-BOs over each sequence's ACT / ST region, so the batch-1 program can run on either sequence
        # (set up and self-tested after the warm-up; sub_ok stays False when unsupported or when the test differs)
        self.sub_ok = False
        self.act_sub = None
        self.st_sub = None
        self._run_q = 0
        self.cs = {k: self.rope_table(1, k) for k in ("full", "sliding")}
        self.nfed = [0] * self.nseq  # per sequence: positions held in the state (conv state: after the last one)
        # the cache positions reset() clears. ST comes from iron.zeros (zero on the device too), and until the first
        # reset only the warm-up runs below write to it, at position 0 (and the conv states, which reset() always
        # clears): so 1, not tmax, which made the first reset() zero and sync the whole KV cache (64-470 MB) again
        self.usedq = [1] * self.nseq
        self.write_token(0, 0)
        t1 = time.perf_counter()
        d(self.wab[0], self.wab[1], self.lm, self.act, self.st, **self.sc_of(0))
        log(f"decode xclbin (fp {self.fp1}): compiled + first token {time.perf_counter() - t1:.1f}s")
        self.kern = list(d._kernel_cache.values())[-1]
        self.rt = aie_utils.DefaultNPURuntime
        self.h = self.rt.load(self.kern)
        if self.B == 2:  # both sequences per run (tune batch=2)
            self.write_token(0, 0, 1)
            t1 = time.perf_counter()
            d2(self.wab[0], self.wab[1], self.lm, self.act, self.st, **self.sc2_of((0, 0)))
            log(f"batch-2 {'verify (shared KV)' if self.shared_kv else 'decode'} xclbin (fp {self.fp2}): compiled + "
                f"first step {time.perf_counter() - t1:.1f}s")
            self.kern2 = list(d2._kernel_cache.values())[-1]
            self.h2 = self.rt.load(self.kern2)
            self.ins2 = [None, None]
            self.pref2 = None
            self.ib2 = 0
        self.pref_x = None  # shared_kv: a second prefetched batch-1 stream (step_verify prefetches t + 1 and t + 2)
        self.fp = self.fp2 if self.B == 2 else self.fp1  # the fingerprint of the program that runs the engine's batch
        self.ins = [None, None]
        self.pref = None
        self.ib = 0
        self.cs = {k: self.rope_table(self.tmax, k) for k in ("full", "sliding")}
        self.run = pyxrt.run(self.h.kernel)
        self.run.set_arg(0, 3)
        for j, t in enumerate([self.wab[0], self.wab[1], self.lm, self.act, self.st]):
            self.run.set_arg(3 + j, t.buffer_object())
        if self.B == 2:
            self.run2 = pyxrt.run(self.h2.kernel)
            self.run2.set_arg(0, 3)
            for j, t in enumerate([self.wab[0], self.wab[1], self.lm, self.act, self.st]):
                self.run2.set_arg(3 + j, t.buffer_object())
        self.t_insts = []
        for q in range(self.nseq):
            self.reset(q)
        self.step(0, 0)
        if self.shared_kv:
            self.step_verify(0, 0, 0)
        elif self.B == 2:
            self.step2((0, 0), (0, 0))
        for q in range(self.nseq):
            self.reset(q)
        if self.B == 2 and not self.shared_kv:  # shared_kv: one sequence, nothing to share between slots
            self._sub_bo_setup()
        self.pre = None
        log(f"engine ready, available {avail_gb():.2f} GB")

    def _sub_bo_setup(self):
        """sub-BOs over sequence q's ACT / ST region (q * ACTS, q * STS; each OBJ longer, the margin the int8 kv_taps
        over-read needs, which ACTN / STN already allocate behind the last sequence) for the batch-1 run, checked by a
        2-step self-test: the same two tokens on q = 0 and q = 1 must give bit-identical logits (step 2 reads back
        step 1's KV / conv state, so both the ACT and the ST sub-BO are exercised), and q = 0's step 2 must not change
        when a step with a different token on q = 1 runs between its two steps (catches q = 1 writing into q = 0's
        ACT or ST region). NPUFault propagates; any other failure or a mismatch leaves sub_ok False with the parent BOs
        bound. NPU_NO_SUB_BO set (e.g. 1) skips the setup: batch-1 steps then run on sequence 0 only"""
        PL, spec = self.PL, self.spec
        if os.environ.get("NPU_NO_SUB_BO"):
            self.sub_ok = False
            self.act_sub = None
            self.st_sub = None
            self.log("sub-BO slot sharing: disabled (NPU_NO_SUB_BO)")
            return
        why = None
        try:
            self.act_sub = [pyxrt.bo(self.actbo, (PL.ACTS + PL.OBJ) * 2, q * PL.ACTS * 2) for q in range(2)]
            self.st_sub = [pyxrt.bo(self.stbo, (PL.STS + PL.OBJ) * 2, q * PL.STS * 2) for q in range(2)]
            self._bind_q(0)
            self.sub_ok = True
            V = spec.V
            t0, t1, t2 = 1 % V, 2 % V, 3 % V
            self.reset(0)
            self.reset(1)
            a0 = self.step(t0, 0, q=0)  # clean reference on q = 0
            a1 = self.step(t1, 1, q=0)
            self.reset(0)
            self.reset(1)
            c0 = self.step(t0, 0, q=0)  # q = 0 again, with a different token on q = 1 between its two steps
            self.step(t2, 0, q=1)
            c1 = self.step(t1, 1, q=0)
            self.reset(1)
            b0 = self.step(t0, 0, q=1)  # the reference tokens on q = 1
            b1 = self.step(t1, 1, q=1)
            ok = bool(torch.equal(a0, b0) and torch.equal(a1, b1) and torch.equal(a0, c0) and torch.equal(a1, c1))
            if not ok:
                d = lambda x, y: float((x - y).abs().max())  # noqa: E731
                why = (f"2-step self-test differs (max |diff| q=1 vs q=0 step 0 {d(a0, b0):.3g}, step 1 "
                       f"{d(a1, b1):.3g}; q=0 with q=1 interleaved step 0 {d(a0, c0):.3g}, step 1 {d(a1, c1):.3g})")
        except NPUFault:
            raise
        except Exception as e:
            why = f"setup failed: {type(e).__name__}: {e}"
        if why is None:
            self._bind_q(0)
            self.log("sub-BO slot sharing: enabled (q=0/q=1 2-step self-test bit-identical)")
        else:
            self.sub_ok = False
            self.act_sub = None
            self.st_sub = None
            self.run.set_arg(6, self.actbo)
            self.run.set_arg(7, self.stbo)
            self._run_q = 0
            self.log(f"sub-BO slot sharing: disabled ({why}); batch-1 steps run on sequence 0 only")
        self.reset(0)
        self.reset(1)
        self.pref = None
        self.t_insts.clear()

    # ---- start-up ----
    def _precompile(self, designs):
        """compile the decode design(s) (CallableDesign.compile: built, or found in IRON's disk cache) and the prompt
        GEMM before the buffers are allocated. The prompt GEMM is only compiled ahead: if that fails, the first prompt
        compiles it again (Prefill) and reports the error there"""
        ens = getattr(aie_utils, "ensure_current_device", None)
        if ens is not None:  # the same device binding the first call makes, so the builds hash the same
            ens()
        t1 = time.perf_counter()
        for name, d in designs:
            d.compile()
        try:
            prefill_design(self.spec, self.PL, self.tune)[0].compile()
        except NPUFault:
            raise
        except Exception as e:
            self.log(f"prefill GEMM: not compiled ahead ({type(e).__name__}: {str(e)[:200]})")
        self.log(f"NPU programs compiled (or found in the compile cache) before packing: "
                 f"{time.perf_counter() - t1:.1f}s, available {avail_gb():.2f} GB")

    # ---- weights ----
    def _load_or_pack(self, f, pack_cache):
        """the weights into wab / lm / small / final_norm: from the pack cache when it holds this key (recipes in
        pack_recipes order), else packed here (rtn_v1) and written to the cache. Returns what happened (results record
        it): recipe, cache (off / hit / miss / written / write failed), path, seconds"""
        spec, PL, log = self.spec, self.PL, self.log
        t0 = time.perf_counter()
        cdir = pack_cache_dir(pack_cache)
        recipes = pack_recipes(PL)
        info = dict(recipe=PACK_RECIPE_ONLINE, cache="off" if cdir is None else "miss", path=None)
        key = None
        if cdir is not None:
            for r in recipes:
                try:
                    k = pack_key(f, spec, PL, r)
                except Exception as e:  # the key needs the packing code's source: without it no cache
                    log(f"pack cache: off (no key: {type(e).__name__}: {e})")
                    cdir, info["cache"] = None, "off"
                    break
                if r == PACK_RECIPE_ONLINE:
                    key = k
                path = pack_path(cdir, spec, PL, r, k)
                if not os.path.exists(path):
                    continue
                m = read_pack_header(path)
                if m is None or m.get("key") != k or m.get("recipe") != r:
                    log(f"pack cache: {os.path.basename(path)} is not a complete pack file for this key, ignored")
                    continue
                try:
                    self._pack_load(path, m)
                except NPUFault:
                    raise
                except Exception as e:
                    log(f"pack cache: reading {os.path.basename(path)} failed ({type(e).__name__}: {e}), packing instead")
                    self._pack_clear()
                    continue
                try:
                    os.utime(path)  # most recently used (_pack_prune keeps those)
                except OSError:
                    pass
                info.update(recipe=r, cache="hit", path=path, seconds=round(time.perf_counter() - t0, 2))
                log(f"pack cache: {os.path.basename(path)} ({os.path.getsize(path) / 2**30:.2f} GB, recipe {r}) read "
                    f"in {info['seconds']:.1f}s")
                return info
        if PACK_RECIPE_ONLINE not in recipes:
            raise ValueError(f"int4 recipe(s) {', '.join(recipes)} (NPU_W4_RECIPE) not in the pack cache "
                             f"({cdir or 'off'}), and only {PACK_RECIPE_ONLINE} can be packed here")
        self._pack_online(f)
        info["seconds"] = round(time.perf_counter() - t0, 2)
        if cdir is not None and key is not None:
            path = pack_path(cdir, spec, PL, PACK_RECIPE_ONLINE, key)
            t1 = time.perf_counter()
            if self._pack_save(path, key):
                info.update(cache="written", path=path)
                log(f"pack cache: wrote {os.path.basename(path)} ({os.path.getsize(path) / 2**30:.2f} GB) in "
                    f"{time.perf_counter() - t1:.1f}s to {cdir}")
                _pack_prune(cdir, path, log)
            else:
                info["cache"] = "write failed"
        return info

    def _pack_online(self, f):
        """pack the checkpoint's weights here (layers into wab, then the LM head into lm, allocated after the layers so
        the layers' transient tensors are gone first)"""
        spec, PL = self.spec, self.PL
        W = gf.Weights(spec, f.get)
        views = [bfv(t) for t in self.wab]
        self.small = {}
        for i in range(spec.NL):
            b = PL.wbuf(i)
            off, n = PL.woff[i], PL.W_SIZE[spec.kinds[i]]
            self.pack_layer(views[b][off:off + n], i, W)
            self.wab[b].buffer_object().sync(TO_DEV, n * 2, off * 2)
        gn = spec.global_names()
        self.final_norm = W.final_norm()
        W.done()
        if self.lm is None:
            self.lm = iron.zeros((PL.W_SIZE_LM,), dtype=bfloat16, device="npu")
        v = bfv(self.lm)
        last = self.small[spec.NL - 1]
        if spec.postnorm:
            v[0:spec.D] = last["post_mlp"]
        v[PL.NORM_IN:PL.NORM_IN + spec.D] = self.final_norm
        self.pack_lm(v, f, gn["embed"] if spec.tied else gn["lm_head"])
        self.lm.buffer_object().sync(TO_DEV)

    def _pack_clear(self):
        """back to the freshly allocated state after a failed cache read (packing writes only the packed regions)"""
        for t in self.wab + ([self.lm] if self.lm is not None else []):
            _u8(t)[:] = 0
        self.small = {}

    def _pack_load(self, path, m):
        """a pack file's sections straight into the NPU buffers' host memory (no intermediate copy), its small tensors
        into small / final_norm; then the buffers to the device"""
        spec, PL = self.spec, self.PL
        if self.lm is None:
            self.lm = iron.zeros((PL.W_SIZE_LM,), dtype=bfloat16, device="npu")
        bufs = (("WA", self.wab[0]), ("WB", self.wab[1]), ("LM", self.lm))
        secs = {s["name"]: s for s in m["sections"]}
        for name, t in bufs:
            if secs.get(name, {}).get("nbytes") != _u8(t).nbytes:
                raise ValueError(f"section {name}: {secs.get(name, {}).get('nbytes')} bytes, the buffer has {_u8(t).nbytes}")
        if "SMALL" not in secs:
            raise ValueError("no SMALL section")
        with open(path, "rb", buffering=0) as fh:
            for name, t in bufs:
                fh.seek(secs[name]["offset"])
                if not _io_all(fh.readinto, memoryview(_u8(t))):
                    raise OSError(f"short read in section {name}")
            s = secs["SMALL"]
            raw = bytearray(s["nbytes"])
            fh.seek(s["offset"])
            if not _io_all(fh.readinto, memoryview(raw)):
                raise OSError("short read in section SMALL")
        small, final_norm = {}, None
        for e in m["small"]:
            n = e["nbytes"] // 2
            t = (torch.frombuffer(raw, dtype=torch.bfloat16, offset=e["offset"], count=n).clone() if n
                 else torch.zeros(0, dtype=torch.bfloat16)).view(e["shape"])
            if e["name"] == "final_norm":
                final_norm = t
            else:
                i, k = e["name"][1:].split(".", 1)  # L<layer>.<name>
                small.setdefault(int(i), {})[k] = t
        if final_norm is None or sorted(small) != list(range(spec.NL)):
            raise ValueError("small tensors incomplete")
        self.small, self.final_norm = small, final_norm
        for _, t in bufs:
            t.buffer_object().sync(TO_DEV)

    def _pack_save(self, path, key):
        spec, PL = self.spec, self.PL
        small = {f"L{i}.{k}": v for i in sorted(self.small) for k, v in self.small[i].items()}
        small["final_norm"] = self.final_norm
        meta = dict(key=key, recipe=PACK_RECIPE_ONLINE, model=os.path.basename(spec.dir.rstrip("\\/")),
                    fmt="w4" if PL.w4 else ("w8" if PL.w8 else "bf16"), describe=spec.describe(), packer="gen_engine",
                    created=time.strftime("%Y-%m-%d %H:%M:%S"))
        return write_pack(path, meta, [("WA", _u8(self.wab[0])), ("WB", _u8(self.wab[1])), ("LM", _u8(self.lm))],
                          small, self.log)

    def put_mat(self, v, off, W, kb=0, mat=None):
        """a matrix (rows in the engine's order) as tiles at off; kb: its last kb columns are a bias object; mat: its
        gen_spec matrix name (qkv o w13 w2 conv1 conv2 lm), which decides int4 (Plan.W4M) or int8 / bf16"""
        PL = self.PL
        N, K = W.shape
        n = PL.mat(N, K, mat)
        if mat and PL.W4M.get(mat):
            q4_into(v[off:off + n], W, kb=kb)
        elif PL.w8:
            q8_into(v[off:off + n], W, kb=kb)
        else:
            tile_into(v[off:off + n], W)

    def biased(self, W, b, mat):
        """W with the columns of its bias object appended (the bias b, or zeros for a role without one, in the first
        of them) when the engine matrix it goes into has a bias; else W itself"""
        kb = self.PL.KB[mat]
        if not kb:
            return W
        Z = torch.zeros(W.shape[0], W.shape[1] + kb, dtype=W.dtype)
        Z[:, :W.shape[1]] = W
        if b is not None:
            Z[:, W.shape[1]] = b
        return Z

    LM_ROWS = 8192  # vocabulary rows per packing block (whole 128-row groups: the row order stays block-local)

    def pack_lm(self, v, f, key):
        """the LM head (the embedding matrix when tied), vocabulary zero-padded to Plan.Vp rows, into the LM buffer in
        row blocks read straight from the checkpoint. The whole matrix at once meant three transient copies of it
        (the tensor, the padded copy, the row order) next to the layers that are already in NPU buffers: 2 GB for a
        128k x 2560 matrix, more than a 3B model leaves free on this PC"""
        s, PL = self.spec, self.PL
        for r0 in range(0, PL.Vp, self.LM_ROWS):
            r1 = min(PL.Vp, r0 + self.LM_ROWS)
            blk = torch.zeros(r1 - r0, s.D, dtype=torch.bfloat16)
            if r0 < s.V:
                blk[:min(r1, s.V) - r0, :s.D_ckpt] = f.get_rows(key, r0, min(r1, s.V))
            self.put_mat(v, PL.W_LM + PL.mat(r0, s.D, "lm"), blk, mat="lm")

    def pack_layer(self, v, i, W):
        """layer i's weights (W: gen_family.Weights, by role and already in the engine's shapes) into its region v"""
        s, PL = self.spec, self.PL
        D, O = s.D, PL.OBJ
        sm = {k: W.layer(i, k) for k in ("in_norm", "mlp_norm")}
        if s.postnorm:
            sm["post_mix"], sm["post_mlp"] = W.layer(i, "post_mix"), W.layer(i, "post_mlp")
        if s.postnorm and i > 0:
            v[PL.W_NORM_IN:PL.W_NORM_IN + D] = W.layer(i - 1, "post_mlp")
        v[PL.W_NORM_IN + PL.NORM_IN:PL.W_NORM_IN + PL.NORM_IN + D] = sm["in_norm"]
        if s.postnorm:
            v[PL.W_NORM_FFN:PL.W_NORM_FFN + D] = sm["post_mix"]
        v[PL.W_NORM_FFN + PL.NORM_IN:PL.W_NORM_FFN + PL.NORM_IN + D] = sm["mlp_norm"]
        KB = PL.KB
        w1, w3 = (self.biased(W.layer(i, r), W.bias(i, r), "w13") for r in ("w1", "w3"))
        self.put_mat(v, PL.W_W13, w13_rows(w1, w3), KB["w13"], mat="w13")
        del w1, w3
        w2 = W.layer(i, "w2")
        if PL.FF_W2 != s.FF:  # zero input columns up to Plan.FF_W2 (before the bias object, if any)
            w2 = F.pad(w2, (0, PL.FF_W2 - s.FF))
        self.put_mat(v, PL.W_W2, self.biased(w2, W.bias(i, "w2"), "w2"), KB["w2"], mat="w2")
        del w2
        if s.kinds[i] == "conv":
            cw = W.layer(i, "conv_w")[:, 0, :]  # (D, L)
            sm["conv"] = cw.clone()
            lch = D // gs.LANES
            for l in range(gs.LANES):
                v[PL.W_MISC + O * l:PL.W_MISC + O * l + s.conv_L * lch] = cw[lch * l:lch * (l + 1)].t().reshape(-1)
            self.put_mat(v, PL.W_MAT1, inproj_rows(W.layer(i, "conv_in"), D), mat="conv1")
            wout = W.layer(i, "conv_out")
            self.put_mat(v, PL.W_MAT2_CONV, wout[:, torch.from_numpy(y_perm(D))].contiguous(), mat="conv2")
        else:
            if s.qknorm:
                sm["q_norm"], sm["k_norm"] = W.layer(i, "q_norm"), W.layer(i, "k_norm")
                v[PL.W_MISC:PL.W_MISC + s.HD] = sm["q_norm"]
                v[PL.W_MISC + s.HD:PL.W_MISC + 2 * s.HD] = sm["k_norm"]
            q, k, v_, g = (self.biased(W.layer(i, r), W.bias(i, r), "qkv") if r != "g" or s.gate else None
                           for r in ("q", "k", "v", "g"))
            grp = qkvg_rows(PL, q, k, v_, g)
            del q, k, v_, g
            self.put_mat(v, PL.W_MAT1, grp, KB["qkv"], mat="qkv")
            self.put_mat(v, PL.W_MAT2_ATT, self.biased(W.layer(i, "o"), W.bias(i, "o"), "o"), KB["o"], mat="o")
        self.small[i] = sm

    # ---- per token ----
    def rope_table(self, n, kind):
        tab = np.empty((n, 2 * self.spec.HD), dtype=np.uint16)
        for p0 in range(0, n, 4096):
            p1 = min(n, p0 + 4096)
            c, s = self.rot(torch.arange(p0, p1), kind)
            limbs = []
            hd2 = self.spec.HD // 2
            for vv in (c[:, :hd2], s[:, :hd2]):
                hi = vv.to(torch.bfloat16)
                limbs += [hi, (vv - hi.float()).to(torch.bfloat16)]
            tab[p0:p1] = torch.cat(limbs, dim=1).view(torch.int16).numpy().view(np.uint16)
        return tab

    def geometry(self, t, kind):
        S = self.PL.S
        W = self.spec.window
        BP = self.PL.BP
        lo = max(0, t - (W - 1)) if kind == "sliding" and W else 0
        bs = lo // BP
        nbt = -(-t // BP) - bs
        nb = [max(1, (nbt * (s + 1)) // S - (nbt * s) // S) for s in range(S)]
        p0 = [BP * (bs + sum(nb[:s])) for s in range(S)]
        assert (bs + sum(nb)) * BP <= self.tmax and max(nb) <= 1023, "KV cache full"
        return bs, nb, nb + p0 + [lo, t]

    def sc_of(self, t):
        sc = dict(T=t)
        for kind, sfx in (("full", "F"), ("sliding", "S")):
            bs, nb, _ = self.geometry(t, kind)
            sc["BS" + sfx] = bs
            for s in range(8):
                sc[f"N{sfx}{s}"] = nb[s] if s < len(nb) else 1
        return sc

    def write_token(self, tok, t, q=0):
        """sequence q's input row and position words (its ACT region)"""
        PL = self.PL
        D = self.spec.D
        f = PL.act("F", q)
        if self.emb is not None:
            row = self.emb[tok]
        else:  # tied bf16: the row from the LM head tiles (natural row order)
            r = tok
            kt = D // 64
            idx = PL.W_LM + ((r // 64) * kt + np.arange(kt)) * 4096 + (r % 64) * 64
            row = self.lm_u16[idx[:, None] + np.arange(64)].reshape(-1)
        if self.spec.embed_scale != 1.0:  # the family's embedding multiplier, as the model code applies it (in bf16)
            row = self.scale_rows(torch.from_numpy(np.ascontiguousarray(row).view(np.int16)).view(torch.bfloat16)) \
                .view(torch.int16).numpy().view(np.uint16)
        self.act_u16[f:f + len(row)] = row  # D values, or the model's own D_ckpt
        if len(row) < D:  # zero the padded channels behind it explicitly (do not rely on them staying zero)
            self.act_u16[f + len(row):f + D] = 0
        for kind, base in (("full", PL.act("PAR", q)), ("sliding", PL.act("PAR_S", q))):
            _, _, words = self.geometry(t, kind)
            self.act_i32[base // 2:base // 2 + len(words)] = words
            self.act_u16[base + 64:base + 64 + 2 * self.spec.HD] = self.cs[kind][t]
        self.actbo.sync(TO_DEV, (PL.A_PAR_S + PL.OBJ) * 2, q * PL.ACTS * 2)  # the row and both params objects

    def scale_rows(self, rows):
        return rows * torch.tensor(self.spec.embed_scale, dtype=torch.bfloat16)

    def prepare(self, t, ib):
        words = self.kern._generate_dispatch_insts(self.sc_of(t))
        b = self.ins[ib]
        if b is None or b.nbytes < words.nbytes:
            b = self.ins[ib] = XrtTransport(self.rt._device, max(2 * words.nbytes, 1 << 20), pyxrt.bo.cacheable,
                                            self.h.kernel.group_id(1))
            if ib == 0:
                self.log(f"instruction stream {words.nbytes / 1024:.0f} KiB per token")
        b.host_bytes[:words.nbytes] = words.view(np.uint8).reshape(-1)
        b.to_device(0, words.nbytes)
        return words.nbytes

    def _bind_q(self, q):
        """point the batch-1 run's ACT / ST arguments at sequence q's sub-BOs (sub_ok only)"""
        self.run.set_arg(6, self.act_sub[q])
        self.run.set_arg(7, self.st_sub[q])
        self._run_q = q

    def step(self, tok, t, q=0):
        """one token at position t of sequence q (batch-1 program; q = 1 runs on sequence 1's ACT / ST regions through
        sub-BOs, sub_ok only); returns the logits (float32, vocab)"""
        assert 0 <= q < self.nseq, q
        if q and not self.sub_ok:
            raise ValueError("batch-1 step on q != 0 requires sub-BO support (sub_ok=False)")
        if self.sub_ok and q != self._run_q:
            self._bind_q(q)
        self.write_token(tok, t, q)
        t0 = time.perf_counter()
        # the instruction stream depends on t only (sc_of): its offsets are relative to the bound ACT / ST buffers,
        # which have the same layout for every sequence, so a prefetched stream serves either q
        hit = next((pf for pf in (self.pref, self.pref_x) if pf is not None and pf[0] == t), None)
        if hit is not None:
            _, self.ib, nb = hit
        else:
            self.ib ^= 1
            nb = self.prepare(t, self.ib)
        self.pref = self.pref_x = None
        self.run.set_arg(1, self.ins[self.ib].handle(0, nb))
        self.run.set_arg(2, nb)
        self.t_insts.append(time.perf_counter() - t0)
        self.run.start()
        if self.tune.prefetch and t + 1 < self.tmax:
            s = self.ib ^ 1
            self.pref = (t + 1, s, self.prepare(t + 1, s))
            if self.shared_kv and t + 2 < self.tmax:  # the next step may be a verify at (t + 1, t + 2)
                self._prefetch2((t + 1, t + 2))
        st = self.run.wait(30000)
        if st != COMPLETED:  # raised before usedq / nfed move: the counters still describe the last good run
            self.pref = self.pref_x = None
            if self.shared_kv:
                self.pref2 = None
            self.log(f"NPU decode run ended {st}")
            raise NPUFault(f"NPU decode run ended {st}", state=st)
        self.usedq[q] = max(self.usedq[q], t + 1)
        self.nfed[q] = t + 1  # the state now holds positions 0..t (conv state: after t)
        return self.logits(q)

    def logits(self, q):
        """sequence q's logits as the LM head accumulated them (f32). Each 64-row panel comes out as two 32-bf16
        output units, [core 0 rows 0-15 | core 1 rows 32-47] then [core 0 rows 16-31 | core 1 rows 48-63], i.e.
        f32 rows [0-15 | 32-47 | 16-31 | 48-63]; SW puts the blocks of 16 back in vocabulary order"""
        V, Vp, off = self.spec.V, self.PL.Vp, self.PL.act("LOG", q)
        self.actbo.sync(FROM_DEV, Vp * 4, off * 2)
        lg = torch.from_numpy(self.act_f32[off // 2:off // 2 + Vp].reshape(-1, 4, 16)[:, SW].reshape(-1)[:V].copy())
        if self.lm_topk:
            self.rescore(lg, q)
        return lg

    def rescore(self, lg, q):
        """int4 LM head (Plan.LM_TOPK): the K highest of sequence q's logits lg (f32, vocab; changed in place)
        recomputed exactly, as f32 dot products of the checkpoint's bf16 LM head rows with the final normed hidden
        state (bf16, the cores' input to the LM head) that lane 0 left in q's H region. Plain int4 logits carry about
        0.2 - 0.3 of noise each; the candidates come from them, their values from the exact rows"""
        spec, PL = self.spec, self.PL
        k = min(self.lm_topk, spec.V)
        ids = np.sort(torch.topk(lg, k, sorted=False).indices.numpy())  # ascending: memory map reads in file order
        h0 = PL.act("H", q)
        self.actbo.sync(FROM_DEV, spec.D * 2, h0 * 2)
        # the model's own D_ckpt values (a model run wider has zero channels behind them)
        h = torch.from_numpy(self.act_u16[h0:h0 + spec.D_ckpt].view(np.int16)).view(torch.bfloat16).float()
        r = np.ascontiguousarray(self.lm_rows[ids])
        if self.lm_rows_bf16:
            rows = torch.from_numpy(r.view(np.int16)).view(torch.bfloat16).float()
        else:  # f16 / f32 checkpoint: rounded to bf16 first, as the packer reads it (STReader)
            rows = torch.from_numpy(r.astype(np.float32)).to(torch.bfloat16).float()
        lg[torch.from_numpy(ids)] = rows @ h

    # ---- both sequences per run (batch 2) ----
    def sc2_of(self, ts):
        sc = {}
        for q, t in enumerate(ts):
            sc[f"T{q}"] = t
            for kind, sfx in (("full", "F"), ("sliding", "S")):
                bs, nb, _ = self.geometry(t, kind)
                sc[f"BS{sfx}{q}"] = bs
                for s in range(8):
                    sc[f"N{sfx}{s}_{q}"] = nb[s] if s < len(nb) else 1
        return sc

    def prepare2(self, ts, ib):
        words = self.kern2._generate_dispatch_insts(self.sc2_of(ts))
        b = self.ins2[ib]
        if b is None or b.nbytes < words.nbytes:
            b = self.ins2[ib] = XrtTransport(self.rt._device, max(2 * words.nbytes, 1 << 20), pyxrt.bo.cacheable,
                                             self.h2.kernel.group_id(1))
            if ib == 0:
                self.log(f"batch-2 instruction stream {words.nbytes / 1024:.0f} KiB per step")
        b.host_bytes[:words.nbytes] = words.view(np.uint8).reshape(-1)
        b.to_device(0, words.nbytes)
        return words.nbytes

    def _prefetch2(self, ts):
        """the batch-2 instruction stream for positions ts into the batch-2 buffer the last run did not use"""
        s = self.ib2 ^ 1
        self.pref2 = (ts, s, self.prepare2(ts, s))

    def _run2(self, toks, ts, prefetch):
        """one batch-2 run: row q takes toks[q] at position ts[q]. prefetch(ts) is called while the NPU runs (the
        next run's instruction streams). Raises NPUFault (nothing else changed) if the run does not complete"""
        for q in range(2):
            self.write_token(toks[q], ts[q], q)
        t0 = time.perf_counter()
        if self.pref2 is not None and self.pref2[0] == ts:
            _, self.ib2, nb = self.pref2
        else:
            self.ib2 ^= 1
            nb = self.prepare2(ts, self.ib2)
        self.pref2 = None
        self.run2.set_arg(1, self.ins2[self.ib2].handle(0, nb))
        self.run2.set_arg(2, nb)
        self.t_insts.append(time.perf_counter() - t0)
        self.run2.start()
        if self.tune.prefetch:
            prefetch(ts)
        st = self.run2.wait(30000)
        if st != COMPLETED:  # raised before usedq / nfed move: the counters still describe the last good run
            self.pref2 = None
            self.pref = self.pref_x = None
            self.log(f"NPU batch-2 decode run ended {st}")
            raise NPUFault(f"NPU batch-2 decode run ended {st}", state=st)

    def step2(self, toks, ts):
        """one token for each sequence (toks[q] at position ts[q]) in one run; returns both logits"""
        if self.shared_kv:
            raise ValueError("shared_kv=1: the batch-2 program runs one sequence at two positions (step_verify)")
        ts = tuple(int(x) for x in ts)

        def pf(ts):
            nxt = tuple(x + 1 for x in ts)
            if max(nxt) < self.tmax:
                self._prefetch2(nxt)

        self._run2(toks, ts, pf)
        for q in range(2):
            self.usedq[q] = max(self.usedq[q], ts[q] + 1)
            self.nfed[q] = ts[q] + 1
        return [self.logits(0), self.logits(1)]

    def step_verify(self, tok0, tok1, t):
        """shared_kv=1: tok0 at position t and tok1 (a draft for position t + 1) in one batch-2 run on the one
        sequence's KV cache; returns (logits after tok0, logits after tok1), each as step() returns them (with an
        int4 LM head both rows' top-K recomputed exactly: logits / rescore per row). Row 1 attends to positions 0..t,
        row 0's key / value at t included (gen_design: row 0's cache write completes before row 1 reads), so lg0
        equals step(tok0, t) and lg1 equals step(tok1, t + 1) after it, up to the batch-1 / batch-2 programs'
        rounding (same weights, same res32; the down projection's K slices sum in another order).
        Rejected draft (the token picked from lg0 is not tok1): just continue at position t + 1. Slot t + 1 holds
        tok1's key / value until that step overwrites it, and no step at position <= t + 1 reads slot t + 1 (a
        step at p reads positions below p; its own key / value comes from the core). The counters move to t + 2
        (nfed: the state holds positions up to t + 1, the last one tentative); a continuation from a shorter
        accepted history (feed / prefill_chunk start <= nfed) stays valid"""
        if not self.shared_kv:
            raise ValueError("step_verify needs tune batch=2 shared_kv=1")
        t = int(t)
        if not 0 <= t or t + 1 >= self.tmax:
            raise ValueError(f"step_verify at position {t}: needs 0 <= t and t + 1 < tmax ({self.tmax})")

        def pf(ts):
            # next: accepted -> position t + 2 (a verify at (t + 2, t + 3) or a batch-1 step), rejected -> t + 1.
            # Both batch-1 buffers are idle during a batch-2 run: t + 1 and t + 2 go into them; the free batch-2
            # buffer takes the accepted chain (t + 2, t + 3)
            if t + 1 < self.tmax:
                self.pref = (t + 1, 0, self.prepare(t + 1, 0))
            if t + 2 < self.tmax:
                self.pref_x = (t + 2, 1, self.prepare(t + 2, 1))
            if t + 3 < self.tmax:
                self._prefetch2((t + 2, t + 3))

        self.pref = self.pref_x = None  # the batch-1 buffers are rewritten by pf (none is running: steps wait)
        self._run2((tok0, tok1), (t, t + 1), pf)
        self.usedq[0] = max(self.usedq[0], t + 2)
        self.nfed[0] = t + 2
        return self.logits(0), self.logits(1)

    def reset(self, q=0):
        """sequence q's conv states and the cache positions it used so far back to zero"""
        PL = self.PL
        assert 0 <= q < self.nseq, q
        s0 = q * PL.STS
        self.st_u16[s0:s0 + PL.ST_KV] = 0
        u = min(self.usedq[q] + 16, self.tmax)
        na = len(PL.ATT)
        bo = self.stbo
        if PL.ST_KV:
            bo.sync(TO_DEV, PL.ST_KV * 2, s0 * 2)
        if na:
            k0 = s0 + PL.ST_KV
            kv = self.st_u16[k0:k0 + na * PL.KVN].reshape(na, self.spec.NKV, self.tmax, 2 * self.spec.HD)
            kv[:, :, :u] = 0
            for a in range(na):
                for h in range(self.spec.NKV):
                    off = k0 + a * PL.KVN + h * self.tmax * 2 * self.spec.HD
                    bo.sync(TO_DEV, u * 2 * self.spec.HD * 2, off * 2)
        self.usedq[q] = 0
        self.nfed[q] = 0

    @property
    def n_fed(self):
        return self.nfed[0]

    STEP_MAX = 3  # continuation: this many new positions or fewer go through the decode step, more through the GEMMs

    def feed(self, ids, prefill=True, start=0, q=0, last=True):
        """the prompt from position 0 (after reset); returns the last position's logits. start > 0 (conversation
        continuation): positions 0..start-1 are already in the state with these same tokens (KV caches; for
        models with short conv layers the conv state too, so there start must be the fed length). q: the sequence
        (batch 2; q = 1 with last=True needs sub_ok); last=False: positions start..n-2 only, the caller runs the last
        token (step / step2), returns None"""
        n = len(ids)
        assert 0 <= start < n, (start, n)
        if start:
            assert start <= self.nfed[q] and (not self.spec.has_conv or start == self.nfed[q]), \
                f"continuation from {start} but sequence {q} holds {self.nfed[q]} positions"
        assert 0 <= q < self.nseq, q
        if q and last and not self.sub_ok:
            raise ValueError("sequence 1's last prompt token goes through step2 (no sub-BO support: sub_ok=False)")
        if not last:
            if n - 1 - start > 0:
                if self.pre is None:
                    self.pre = Prefill(self)
                self.pre.run(ids, start, q)
                self.usedq[q] = max(self.usedq[q], n - 1)
                self.nfed[q] = n - 1
            return None
        if prefill and (n > 1 if start == 0 else n - 1 - start > self.STEP_MAX):
            if self.pre is None:
                self.pre = Prefill(self)
            self.pre.run(ids, start, q)
            self.usedq[q] = max(self.usedq[q], n - 1)
            self.nfed[q] = n - 1
            return self.step(ids[-1], n - 1, q=q)
        lg = None
        for t in range(start, n):
            lg = self.step(ids[t], t, q=q)
        return lg

    def prefill_chunk(self, ids, start, end, q=0, gemm=None):
        """positions start..end-1 of sequence q's prompt ids into the state, nothing else (no logits; returns None),
        so a server can feed a long prompt in chunks between decode steps of the other sequence. Chunks must come
        in order: start > 0 continues a state that holds positions 0..start-1 with these same tokens (for models
        with short conv layers start must be the fed length). prefill_chunk(ids, 0, c, q) then
        prefill_chunk(ids, c, n - 1, q) leaves the state as feed(ids, q=q, last=False) does; the caller then runs
        ids[-1] at n - 1 (step / step2).
        gemm: None (auto) = end - start <= STEP_MAX positions go through the decode step one by one (q = 0, or
        sub_ok) instead of a padded prompt GEMM, more through Prefill.run; True = always Prefill.run; False =
        always the decode step (q = 0 or sub_ok). Both write the same state (keys / values, conv states, usedq,
        nfed), up to the usual decode-step vs prompt-GEMM rounding, as feed's continuation already mixes them"""
        n = len(ids)
        assert 0 <= q < self.nseq, q
        assert 0 <= start <= end <= n, (start, end, n)
        assert end <= self.tmax, (end, self.tmax)
        if start == end:
            return None
        if start:
            assert start <= self.nfed[q] and (not self.spec.has_conv or start == self.nfed[q]), \
                f"continuation from {start} but sequence {q} holds {self.nfed[q]} positions"
        can_step = q == 0 or self.sub_ok
        if gemm is False and not can_step:
            raise ValueError("batch-1 step on q != 0 requires sub-BO support (sub_ok=False)")
        use_step = gemm is False or (gemm is None and can_step and end - start <= self.STEP_MAX)
        if use_step:
            for t in range(start, end):  # step moves usedq / nfed itself
                self.step(ids[t], t, q=q)
            return None
        if self.pre is None:
            self.pre = Prefill(self)
        self.pre.run(ids, start, q, end=end)
        self.usedq[q] = max(self.usedq[q], end)
        self.nfed[q] = end
        return None


def prefill_design(spec, PL, tune):
    """the prompt GEMM design for a plan, specialized to its buffer types (A: prefill_rows x the widest input, B: the
    weight buffer, C: prefill_rows x the widest output): (design, MC, kmax, nmax, fingerprint). Engine compiles it
    ahead from this, Prefill runs it"""
    s = spec
    D, FF = s.D, s.FF
    assert D % 256 == 0 and (s.NKV * PL.GRP) % 256 == 0, "prefill GEMM needs every output width a multiple of 256"
    MC = tune.prefill_rows
    assert MC % 256 == 0
    kmax, nmax = max(D, PL.QD, PL.FF_W2), max(3 * D if s.has_conv else 0, s.NKV * PL.GRP, 2 * FF, D)
    kmax += max(PL.KB.values())  # an input of a matrix with a bias: the columns of its bias object behind it
    tys = dict(A=np.ndarray[(MC * kmax,), np.dtype[bfloat16]], B=np.ndarray[(PL.WAN,), np.dtype[bfloat16]],
               C=np.ndarray[(MC * nmax,), np.dtype[bfloat16]])
    fp = pg.prefill_fp()  # build fingerprint: keys the compiled design, recorded in results
    if PL.w4:  # int4 and int8 matrices: one design, the format per call (FMT)
        d = pg.prefill_gemm_w4.specialize(**tys, src=fp)
    else:
        d = pg.prefill_gemm.specialize(**tys, q8=PL.w8, src=fp)
    return d, MC, kmax, nmax, fp


class Prefill:
    """prompt positions 0..n-2 as whole matrices: NPU GEMMs on the engine's own weight buffers (prefill_gemm.py),
    the small ops on the CPU in PyTorch (HF-style bf16; attention f32 or bf16), keys / values and the conv states
    written straight into the engine's ST buffer"""

    def __init__(self, eng):
        self.eng, self.PL, self.spec, self.log = eng, eng.PL, eng.spec, eng.log
        s, PL, tn = eng.spec, eng.PL, eng.tune
        D, FF = s.D, s.FF
        d, self.MC, kmax, nmax, self.fp = prefill_design(s, PL, tn)
        self.RB = tn.cpu_rows
        self.A = iron.zeros((self.MC * kmax,), dtype=bfloat16, device="npu")
        self.C = iron.zeros((self.MC * nmax,), dtype=bfloat16, device="npu")
        self.av, self.cv = bfv(self.A), bfv(self.C)
        t0 = time.perf_counter()
        # (N = 256 where the down projection's input is too wide for one call over all rows: see gemm). K_W2: its input
        # width with the zero padding up to Plan.FF_W2 and the bias object
        kw2 = PL.K_W2
        pan_w2 = PL.panel(kw2, "w2")
        if PL.w4:  # int4 and int8 matrices: one design, the format per call (FMT)
            d(self.A, eng.wab[0], self.C, M=self.MC, K=kw2, N=D if 4 * pan_w2 <= (1 << 21) else 256,
              BOFF=PL.woff[0] + PL.W_W2, FMT=int(PL.W4M["w2"]))
        else:
            d(self.A, eng.wab[0], self.C, M=self.MC, K=kw2, N=D if 4 * pan_w2 <= (1 << 21) else 256,
              BOFF=PL.woff[0] + PL.W_W2)
        self.log(f"prefill GEMM xclbin (fp {self.fp}): compiled + first call {time.perf_counter() - t0:.1f}s")
        self.kern = list(d._kernel_cache.values())[-1]
        self.rt = aie_utils.DefaultNPURuntime
        self.h = self.rt.load(self.kern)
        self.xrun = pyxrt.run(self.h.kernel)
        self.ins = XrtTransport(self.rt._device, 1 << 18, pyxrt.bo.cacheable, self.h.kernel.group_id(1))
        # stored row order -> natural order of each matrix's outputs (gate/up: w13_epi, a strided view, no index)
        self.gbuf = None  # w13_epi's gate rows (W13_ROWS x FF bf16), allocated on first use
        nq, nk = s.NH * s.HD, s.NKV * s.HD
        idx = torch.arange(1, nq + 2 * nk + (s.NH if s.gate else 0) + 1).view(-1, 1)
        g_ = idx[nq + 2 * nk:] if s.gate else None
        grp = qkvg_rows(PL, idx[:nq], idx[nq:nq + nk], idx[nq + nk:nq + 2 * nk], g_).view(-1) - 1
        self.qkvg_src = torch.nonzero(grp >= 0).view(-1)[torch.argsort(grp[grp >= 0])]
        if s.has_conv:
            self.inv_inproj = inverse(inproj_rows(torch.arange(3 * D).view(-1, 1), D).view(-1))
            self.yperm = torch.from_numpy(y_perm(D))
        self.t = {}
        self.q = 0

    def tick(self, k, t0):
        self.t[k] = self.t.get(k, 0.0) + time.perf_counter() - t0

    W13_ROWS = 256  # prompt rows per pass of w13_epi (its gate buffer: W13_ROWS x FF bf16, 4.6 MB at FF 8960)

    def w13_epi(self, c, o):
        """the gate/up GEMM's output c (rows, 2 FF; contiguous, in the engine's row order) -> o[:, :FF] =
        silu(gate) * up in natural channel order and o[:, FF:] = 0 (the down projection's zero padding up to
        Plan.FF_W2, if any). w13_rows stores each 64 channels as [panel d2][half h][gate | up][16], channel
        64 blk + 32 h + 16 d2 + i, so c viewed as (rows, FF / 64, d2, h, gate | up, 16) with d2 and h swapped is
        both halves in natural order without an index gather. Per W13_ROWS rows: the gate values are copied into a
        contiguous buffer and SiLU runs on it in place (contiguous rows as before: the same vectorized kernel, so the
        same bits as silu of the gathered gate columns), then the product with the up view goes straight into o
        (one rounding of an exact f32 product either way): bit-identical to silu(u[:, :FF]) * u[:, FF:] of the
        gathered u = c[:, inverse(w13_rows order)]"""
        FF = self.spec.FF
        mc, nb, R = c.shape[0], FF // 64, self.W13_ROWS
        cv = c.view(mc, nb, 2, 2, 2, 16)
        if self.gbuf is None:
            self.gbuf = torch.empty(R, FF, dtype=torch.bfloat16)
        for r in range(0, mc, R):
            n = min(R, mc - r)
            g = self.gbuf[:n]
            g.view(n, nb, 2, 2, 16).copy_(cv[r:r + n, :, :, :, 0].permute(0, 1, 3, 2, 4))
            F.silu(g, inplace=True)
            torch.mul(g.view(n, nb, 2, 2, 16), cv[r:r + n, :, :, :, 1].permute(0, 1, 3, 2, 4),
                      out=o[r:r + n, :FF].view(n, nb, 2, 2, 16))
        if o.shape[1] > FF:
            o[:, FF:] = 0

    def gemm(self, x, i, mat, N, perm=None, post=None, width=None, kb=0, mat_name=None, epi=None):
        """x (M, K) times the engine matrix at `mat` of layer i (N rows, in the engine's row order; perm maps them
        back). kb: the matrix has a bias object (gen_spec.Plan.KB): kb more input columns, 1 in the first of them, so
        the bias is added inside the f32 accumulation as in the decode step. mat_name: its gen_spec matrix name
        (qkv o w13 w2 conv1 conv2), which gives its panel size and, with int4 matrices (Plan.w4), its format. epi:
        instead of perm / post, epi(c, o) writes each block of output rows o (width columns) from the block's GEMM
        result c (rows, N, the engine's row order) itself"""
        t0 = time.perf_counter()
        M, K = x.shape
        PL = self.PL
        W = self.eng.wab[PL.wbuf(i)]
        boff = PL.woff[i] + mat
        out = torch.empty(M, width or (N if perm is None else perm.numel()), dtype=torch.bfloat16)
        Kx = K + kb
        # the prompt GEMM's runtime sequence steps through the matrix's 64-row panels in groups of 4 with one DMA
        # pattern: at most 64 steps (16,384 rows), and a step of at most 2^21 elements when there is more than one
        # (bf16: K <= 8192). A matrix beyond that goes in several calls over its rows: 16,384 rows at a time, or
        # 256 (one step) when the input is too wide. First needed by Qwen2.5-1.5B (MLP 8,960: gate|up has 17,920
        # rows, and the down projection reads 8,960 columns)
        pan = PL.panel(Kx, mat_name)
        is_w4 = bool(mat_name and PL.W4M.get(mat_name))
        nstep = N if N <= 16384 else 16384
        if N > 256 and 4 * pan > (1 << 21):
            nstep = 256
        for r0 in range(0, M, self.MC):
            mc = min(self.MC, M - r0)
            # rows padded to 64 only: the design runs the rows past the last 256-row block as one partial block and
            # reads exactly mp rows of A; its scratch rows mp .. roundup(mp, 256) - 1 of C fit, since self.MC is a
            # multiple of 256, and are never read back (the sync below reads rows 0 .. mc - 1)
            mp = -(-mc // 64) * 64
            if kb:
                a = self.av[:mp * Kx].view(mp, Kx)
                a[:mc, :K] = x[r0:r0 + mc]
                a[:mc, K:] = 0
                a[:mc, K] = 1
                a[mc:] = 0
            else:
                self.av[:mc * K] = x[r0:r0 + mc].reshape(-1)
                if mp > mc:
                    self.av[mc * K:mp * K] = 0
            self.A.buffer_object().sync(TO_DEV, mp * Kx * 2, 0)
            cc = None
            for n0 in range(0, N, nstep):  # one call, or the matrix's rows in parts (see nstep)
                nc = min(nstep, N - n0)
                kw = dict(M=mp, K=Kx, N=nc, BOFF=boff + (n0 // 64) * pan)
                if PL.w4:
                    kw["FMT"] = int(is_w4)
                words = self.kern._generate_dispatch_insts(kw)
                self.ins.host_bytes[:words.nbytes] = words.view(np.uint8).reshape(-1)
                self.ins.to_device(0, words.nbytes)
                r = self.xrun
                r.set_arg(0, 3)
                r.set_arg(1, self.ins.handle(0, words.nbytes))
                r.set_arg(2, words.nbytes)
                r.set_arg(3, self.A.buffer_object())
                r.set_arg(4, W.buffer_object())
                r.set_arg(5, self.C.buffer_object())
                r.start()
                st = r.wait(60000)
                if st != COMPLETED:
                    raise NPUFault(f"NPU prefill GEMM run ended {st}", state=st)
                self.C.buffer_object().sync(FROM_DEV, mc * nc * 2, 0)
                c = self.cv[:mc * nc].view(mc, nc)
                if nstep < N:
                    if cc is None:
                        cc = torch.empty(mc, N, dtype=torch.bfloat16)
                    cc[:, n0:n0 + nc] = c
                    c = cc
            if epi is not None:
                epi(c, out[r0:r0 + mc])
                continue
            if perm is not None:
                c = c[:, perm]
            out[r0:r0 + mc] = post(c) if post is not None else c
        self.tick("npu_gemm", t0)
        return out

    def attention(self, q, k, v, kind, kc=None, vc=None, start=0):
        """q (M,NH,HD), k/v (M,NKV,HD) bf16 -> (M,NH,HD) bf16; causal, the window for sliding layers. start > 0:
        the queries sit at positions start.., kc / vc (start,NKV,HD) are the cached keys / values before them"""
        M = q.shape[0]
        dt = torch.float32 if self.eng.tune.prefill_attn == "f32" else torch.bfloat16
        if start:
            W = self.spec.window if kind == "sliding" else 0
            qh = q.transpose(0, 1)[None].to(dt)
            kh = torch.cat((kc, k)).transpose(0, 1)[None].to(dt)
            vh = torch.cat((vc, v)).transpose(0, 1)[None].to(dt)
            out = torch.empty(1, self.spec.NH, M, self.spec.HD, dtype=torch.bfloat16)
            for s0 in range(0, M, 128):
                e_ = min(M, s0 + 128)
                k0 = max(0, start + s0 - (W - 1)) if W else 0
                i_ = torch.arange(start + s0, start + e_)[:, None]
                j_ = torch.arange(k0, start + e_)[None, :]
                mask = (j_ <= i_) & ((i_ - j_ < W) if W else True)
                out[:, :, s0:e_] = F.scaled_dot_product_attention(
                    qh[:, :, s0:e_], kh[:, :, k0:start + e_], vh[:, :, k0:start + e_], attn_mask=mask,
                    scale=self.spec.HD ** -0.5, enable_gqa=True).to(torch.bfloat16)
            return out[0].transpose(0, 1)
        qh, kh, vh = (t.transpose(0, 1)[None].to(dt) for t in (q, k, v))
        sc = self.spec.HD ** -0.5
        W = self.spec.window
        if kind != "sliding" or not W or M <= W:  # W = 0: the second parameter set without a window
            o = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=sc, enable_gqa=True)
            return o[0].transpose(0, 1).to(torch.bfloat16)
        out = torch.empty(1, self.spec.NH, M, self.spec.HD, dtype=torch.bfloat16)
        B = 256
        for s0 in range(0, M, B):
            e = min(M, s0 + B)
            k0 = max(0, s0 - (W - 1))
            i = torch.arange(s0, e)[:, None]
            j = torch.arange(k0, e)[None, :]
            mask = (i >= j) & (i - j < W)
            out[:, :, s0:e] = F.scaled_dot_product_attention(qh[:, :, s0:e], kh[:, :, k0:e], vh[:, :, k0:e],
                                                             attn_mask=mask, scale=sc, enable_gqa=True).to(torch.bfloat16)
        return out[0].transpose(0, 1)

    def embed(self, ids):
        e, PL, D = self.eng, self.PL, self.spec.D
        tok = np.asarray(ids)
        if e.emb is not None:
            x = torch.from_numpy(e.emb[tok].view(np.int16)).view(torch.bfloat16)
            if D != self.spec.D_ckpt:  # zero channels up to the engine's width
                x = F.pad(x, (0, D - self.spec.D_ckpt))
        else:
            r = tok  # tied bf16: the LM head's rows are in natural order
            kt = D // 64
            base = PL.W_LM + (r // 64)[:, None] * kt * 4096 + (r % 64)[:, None] * 64
            idx = base[:, :, None] + (np.arange(kt) * 4096)[None, :, None] + np.arange(64)[None, None, :]
            x = torch.from_numpy(e.lm_u16[idx.reshape(len(ids), -1)].view(np.int16)).view(torch.bfloat16)
        return x if self.spec.embed_scale == 1.0 else e.scale_rows(x)

    def put_kv(self, i, k, v, start=0):
        """positions start..start+M-1 into layer i's cache: [KV head][position][for each 64-chunk c: k c | v c]"""
        M = k.shape[0]
        e, PL, s = self.eng, self.PL, self.spec
        off = PL.kv_off(i, self.q)
        kv = e.st_u16[off:off + PL.KVN].reshape(s.NKV, e.tmax, PL.HC, 2, 64)
        ku = k.transpose(0, 1).contiguous().view(torch.int16).numpy().view(np.uint16).reshape(s.NKV, M, PL.HC, 64)
        vu = v.transpose(0, 1).contiguous().view(torch.int16).numpy().view(np.uint16).reshape(s.NKV, M, PL.HC, 64)
        kv[:, start:start + M, :, 0] = ku
        kv[:, start:start + M, :, 1] = vu
        bo = e.st.buffer_object()
        for h in range(s.NKV):
            bo.sync(TO_DEV, M * 2 * s.HD * 2, (off + (h * e.tmax + start) * 2 * s.HD) * 2)

    def get_kv(self, i, n):
        """positions 0..n-1 of layer i's cache (keys rotated, as stored) -> k, v (n, NKV, HD) bf16"""
        e, PL, s = self.eng, self.PL, self.spec
        off = PL.kv_off(i, self.q)
        bo = e.st.buffer_object()
        for h in range(s.NKV):
            bo.sync(FROM_DEV, n * 2 * s.HD * 2, (off + h * e.tmax * 2 * s.HD) * 2)
        kv = e.st_u16[off:off + PL.KVN].reshape(s.NKV, e.tmax, PL.HC, 2, 64)[:, :n]

        def part(j):
            u = np.ascontiguousarray(kv[:, :, :, j]).view(np.int16).reshape(s.NKV, n, s.HD)
            return torch.from_numpy(u).view(torch.bfloat16).transpose(0, 1)

        return part(0), part(1)

    def get_conv(self, i):
        """layer i's conv state as put_conv lays it out -> the last L-1 values of B * x (oldest first), (L-1, D) bf16"""
        e, PL, s = self.eng, self.PL, self.spec
        D, nsl = s.D, s.conv_L - 1
        yu = D // 16 // 64
        off = PL.conv_off(i, self.q)
        e.st.buffer_object().sync(FROM_DEV, PL.CONV_STN * 2, off * 2)
        blk = np.stack([e.st_u16[off + PL.OBJ * l:off + PL.OBJ * l + nsl * yu * 128] for l in range(gs.LANES)])
        su = blk.reshape(gs.LANES, nsl, yu, 2, 64).transpose(1, 0, 3, 2, 4).reshape(nsl, D)
        return torch.from_numpy(np.ascontiguousarray(su).view(np.int16)).view(torch.bfloat16)

    def put_conv(self, i, bx):
        """the last L-1 values of B * x (oldest first) into layer i's conv state: lane l at OBJ l, objects of 128 =
        [core 0's 64 | core 1's 64], unit k = slot k / YU, channels 64 (k % YU) of the core's"""
        e, PL, s = self.eng, self.PL, self.spec
        D, nsl = s.D, s.conv_L - 1
        yu = D // 16 // 64
        M = bx.shape[0]
        S = torch.zeros(nsl, D, dtype=torch.bfloat16)
        n = min(nsl, M)
        S[nsl - n:] = bx[M - n:]
        Su = S.view(torch.int16).numpy().view(np.uint16).reshape(nsl, gs.LANES, 2, yu, 64)  # slot, lane, hh, unit, i
        blk = Su.transpose(1, 0, 3, 2, 4).reshape(gs.LANES, nsl * yu, 128)
        off = PL.conv_off(i, self.q)
        for l in range(gs.LANES):
            e.st_u16[off + PL.OBJ * l:off + PL.OBJ * l + nsl * yu * 128] = blk[l].reshape(-1)
        e.st.buffer_object().sync(TO_DEV, PL.CONV_STN * 2, off * 2)

    def run(self, ids, start=0, q=0, end=None):
        """positions start..end-1, end defaulting to len(ids)-1 (the last token goes through the engine); start > 0
        continues a state that holds positions 0..start-1 (Engine.feed / Engine.prefill_chunk check it); q: the
        sequence whose state is written (batch 2). The keys / values of start..end-1 and the conv states after
        end-1 are left in ST, so a later run from start=end continues it"""
        self.q = q
        s, PL = self.spec, self.PL
        if end is None:
            end = len(ids) - 1
        assert 0 <= start < end <= len(ids), (start, end, len(ids))
        P = ids[start:end]
        M = len(P)
        eps = s.eps
        self.t = {}
        t0 = time.perf_counter()
        x = self.embed(P)
        r32 = bool(int(self.eng.tune.res32))
        if r32:  # as the cores do with res32: the residual stream stays f32, the norms read it rounded to bf16
            x = x.float()
        nb = (lambda u: u.to(torch.bfloat16)) if r32 else (lambda u: u)
        ropes = {k: self.eng.rot(torch.arange(start, start + M), k) for k in set(s.kinds) - {"conv"}}
        dn = s.D_ckpt if s.D != s.D_ckpt else None  # the hidden-size norms' mean runs over the model's own channels
        for i, kind in enumerate(s.kinds):
            w = self.eng.small[i]
            res = x
            h = rms(nb(x), w["in_norm"], eps, self.RB, dn)
            if kind == "conv":
                D = s.D
                bcx = self.gemm(h, i, PL.W_MAT1, 3 * D, perm=self.inv_inproj, mat_name="conv1")
                t1 = time.perf_counter()
                Bm, Cm, xm = bcx[:, :D], bcx[:, D:2 * D], bcx[:, 2 * D:]
                bx = Bm * xm
                if start:  # the state's last L-1 values of B * x stand in for the zero padding
                    bx = torch.cat((self.get_conv(i), bx))
                    co = F.conv1d(bx.t()[None], w["conv"][:, None, :], groups=D)[0].t()
                else:
                    co = F.conv1d(bx.t()[None], w["conv"][:, None, :], padding=s.conv_L - 1, groups=D)[0, :, :M].t()
                y = (Cm * co)[:, self.yperm].contiguous()
                self.put_conv(i, bx)
                del bcx, Bm, Cm, xm, co, bx
                self.tick("cpu_mixer", t1)
                o = self.gemm(y, i, PL.W_MAT2_CONV, D, mat_name="conv2")
            else:
                nq, nk = s.NH * s.HD, s.NKV * s.HD
                g = self.gemm(h, i, PL.W_MAT1, s.NKV * PL.GRP, perm=self.qkvg_src, kb=PL.KB["qkv"], mat_name="qkv")
                t1 = time.perf_counter()
                q = g[:, :nq].reshape(M, s.NH, s.HD)
                k = g[:, nq:nq + nk].reshape(M, s.NKV, s.HD)
                v = g[:, nq + nk:nq + 2 * nk].reshape(M, s.NKV, s.HD)
                gt = g[:, nq + 2 * nk:] if s.gate else None
                if s.qknorm:
                    q = rms(q, w["q_norm"], eps, self.RB)
                    k = rms(k, w["k_norm"], eps, self.RB)
                c, sn = ropes[kind]
                c, sn = c[:, None, :], sn[:, None, :]
                half = s.HD // 2

                def rot(t):
                    out = torch.empty_like(t)
                    for r in range(0, M, self.RB):
                        tf = t[r:r + self.RB].float()
                        t2 = torch.cat((-tf[..., half:], tf[..., :half]), dim=-1)
                        out[r:r + self.RB] = (tf * c[r:r + self.RB] + t2 * sn[r:r + self.RB]).to(torch.bfloat16)
                    return out

                q, k = rot(q), rot(k)
                kc, vc = self.get_kv(i, start) if start else (None, None)
                self.put_kv(i, k, v, start)
                a = self.attention(q, k, v, kind, kc, vc, start)
                del kc, vc
                if s.gate:
                    a = a * torch.sigmoid(gt)[..., None]
                a = a.reshape(M, nq).contiguous()
                del g, q, k, v
                self.tick("cpu_mixer", t1)
                o = self.gemm(a, i, PL.W_MAT2_ATT, s.D, kb=PL.KB["o"], mat_name="o")
            t1 = time.perf_counter()
            x = res + (rms(o, w["post_mix"], eps, self.RB, dn) if s.postnorm else o)
            res = x
            h = rms(nb(x), w["mlp_norm"], eps, self.RB, dn).contiguous()
            self.tick("cpu_small", t1)
            # silu(gate) * up straight into the down projection's input, FF_W2 wide (zero columns behind the FF
            # activations: Plan.FF_W2)
            mm = self.gemm(h, i, PL.W_W13, 2 * s.FF, epi=self.w13_epi, width=PL.FF_W2, kb=PL.KB["w13"],
                           mat_name="w13")
            f = self.gemm(mm, i, PL.W_W2, s.D, kb=PL.KB["w2"], mat_name="w2")
            t1 = time.perf_counter()
            x = res + (rms(f, w["post_mlp"], eps, self.RB, dn) if s.postnorm else f)
            self.tick("cpu_small", t1)
        dt = time.perf_counter() - t0
        self.last = dict(tokens=M, start=start, seconds=dt, tokens_per_s=M / dt,
                         **{k: round(v, 3) for k, v in self.t.items()})
        self.log(f"PREFILL {M} positions{f' from {start}' if start else ''} in {dt:.2f}s = {M / dt:.0f} tokens/s | " +
                 ", ".join(f"{k} {v:.2f}s" for k, v in self.t.items()))
        return x
