# Offline int4 packer for the decode engine (W4A16 g128): calibrated recipes written straight into the packed-weight
# cache, so Engine loads them on its next start with no code change (gen_engine looks recipes up in the order
# PACK_RECIPES_W4 = gptq_v1, awq_v1, rtn_v1; NPU_W4_RECIPE=a,b overrides the order and the set).
#
#   python pack_w4.py --model llama-3.2-1b-instruct                      # awq_v1 (default recipe)
#   python pack_w4.py --model qwen3-1.7b --recipe gptq                    # gptq_v1
#   python pack_w4.py --model qwen3-1.7b --recipe gptq --tune w4_w2=0     # the cache for an engine run with w4_w2=0
#   python pack_w4.py --model ... --dry-eval                              # errors per matrix, no cache file
#   python pack_w4.py --selftest                                          # CPU checks (byte layout, GPTQ), no model
#
# Recipes (only the int4 matrices of gen_spec.Plan.W4M change; int8 / bf16 matrices, norms and the LM head unless
# W4M says int4 are packed by gen_engine's own code, byte for byte as Engine packs them):
#   awq_v1   AWQ-lite: q4_into's search over the scale shrink factors Q4_ALPHAS, but each candidate is scored by the
#            activation-weighted squared error sum_k E[x_k^2] (w_k - q_k s)^2 over the group (E[x^2] from the
#            calibration text, normalized to mean 1, plus a small floor so channels that never fire still count).
#   gptq_v1  GPTQ, symmetric int4 g128 with bf16 scales: columns quantized in order with the error fed forward
#            through the Cholesky factor of the damped inverse Hessian H = X^T X / n (damp x mean diag, retried at
#            0.1 and 0.2 when the factorization fails); each group's scale is chosen when the group is reached, by
#            the activation-weighted search above on the error-updated weights.
#   Guards (per matrix; held-out error = sum over the held-out calibration tokens of |x (W - W_hat)^T|^2, the
#   squared output error of the matrix on text it was not fitted on):
#     - awq_v1 keeps RTN (q4_into's own choice) where RTN has the lower held-out error;
#     - gptq_v1 starts from what awq_v1 picks and takes GPTQ only where GPTQ's held-out error is lower; a matrix
#       with fewer fitting tokens than 2 x its input width (a rank-poor Hessian, e.g. Llama's down projection with
#       K = 8192) or a failed factorization keeps the awq_v1 result ("GPTQ -> AWQ fallback on <layer>.<mat>").
#     So per matrix, on held-out text, gptq_v1 <= awq_v1 <= rtn_v1 in output error. --no-eval turns the held-out
#     split off (GPTQ is then compared with AWQ on the fitting tokens' Hessian, and AWQ is not compared with RTN).
#
# Calibration: --cal text files (default cal_bilingual.txt, disjoint from qual_text.txt), paragraphs split by blank
# lines into an English and a Korean stream (a paragraph with Hangul is Korean), each tokenized once and cut into
# windows of --seq-len tokens (BOS first when the tokenizer adds one); English and Korean windows alternate, as many
# of each, up to --cal-tokens in total. Every --val-every-th English / Korean pair is held out for the guards
# (at most --eval-tokens tokens).
#
# Memory: the layers are processed one at a time. Only the calibration hidden states (tokens x hidden size, f32)
# cross from layer to layer; a layer's weights are read once from the checkpoint (STReader) for both the forward
# pass and the packing and dropped afterwards; per matrix the statistics are E[x^2] (and for GPTQ the K x K Hessian)
# plus the held-out inputs. The calibration forward uses the unquantized weights (bf16 matmuls, f32 residual
# stream, f32 attention, the small ops as gen_engine.Prefill does them). The packed buffers (the cache file's WA /
# WB / LM sections) are held in RAM up to 1.25 GiB, beyond that in scratch files next to the cache (--scratch).
#
# gen_engine imports the NPU runtime (pyxrt, aie) at module level. Without it (a CPU-only Python) those modules are
# replaced by inert stubs for the import only: nothing here touches the NPU, and the cache key hashes the source of
# gen_engine's packing functions, gen_family and gen_spec, not of the runtime, so the key is the one Engine computes.
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)

import gen_family as gf  # noqa: E402
import gen_spec as gs  # noqa: E402

RECIPES = {"awq": "awq_v1", "gptq": "gptq_v1"}
GROUP = 128            # int4 group (k values per bf16 scale), as q4_into
CW_FLOOR = 1e-3        # AWQ-lite column weight floor (column weights are E[x^2] normalized to mean 1)
DAMP_RETRY = (0.1, 0.2)
SCRATCH_RAM_MAX = 1.25 * 2**30


def log(*a):
    print(*a, flush=True)


# ---- gen_engine without the NPU runtime ----
_HW = ("pyxrt", "aie", "aie.iron", "aie.utils", "aie.utils.hostruntime", "aie.utils.hostruntime.xrtruntime",
       "aie.utils.hostruntime.xrtruntime.tensor", "ml_dtypes")


def _stub(name):
    m = types.ModuleType(name)
    m.__pack_w4_stub__ = True
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, m)
    return m


def import_engine():
    """gen_engine, and whether the NPU runtime had to be stubbed for the import"""
    try:
        import gen_engine as ge
        return ge, []
    except ImportError as e:
        first = e
    sys.modules.pop("gen_engine", None)
    stubbed = []
    for name in _HW:
        try:
            importlib.import_module(name)
        except ImportError:
            stubbed.append(name)
            m = _stub(name)
            if name == "pyxrt":
                m.xclBOSyncDirection = types.SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE=0, XCL_BO_SYNC_BO_FROM_DEVICE=1)
                m.ert_cmd_state = types.SimpleNamespace(ERT_CMD_STATE_COMPLETED=4)
            elif name == "aie.utils.hostruntime.xrtruntime.tensor":
                m.XrtTransport = None
            elif name == "ml_dtypes":
                m.bfloat16 = np.uint16
    if not stubbed:
        raise first
    for name in ("gen_design", "prefill_gemm"):  # NPU designs: only used once an Engine runs
        try:
            importlib.import_module(name)
        except Exception:
            sys.modules.pop(name, None)
            _stub(name)
            stubbed.append(name)
    import gen_engine as ge
    return ge, stubbed


ge = None  # gen_engine, set by main() / selftest()


# ---- memory report ----
def peak_rss_mb():
    try:
        if os.name == "nt":
            import ctypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + \
                    [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            ps = ctypes.windll.psapi
            ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.PeakWorkingSetSize / 2**20
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


# ---- int4 quantizers (results in q4_into's terms: int4 values as int8 (N, K), bf16 scales (N, K / 128)) ----
def alpha_quant(W, cw=None):
    """q4_into's search over Q4_ALPHAS per row and 128-k group. cw None: q4_into's plain squared error, so the result
    is q4_into's own (rtn_v1); cw (K,): each k's squared error times cw[k] (AWQ-lite)"""
    N, K = W.shape
    G = K // GROUP
    q = torch.empty(N, K, dtype=torch.int8)
    S = torch.empty(N, G, dtype=torch.bfloat16)
    cwv = None if cw is None else cw.float().reshape(1, G, GROUP)
    block = ge._block_rows(K, 1024)
    for r0 in range(0, N, block):
        n = min(block, N - r0)
        wf = W[r0:r0 + n].float().reshape(n, G, GROUP)
        t = torch.empty_like(wf)
        amax = torch.abs(wf, out=t).amax(2).clamp_min(1e-12)
        best_err = torch.full_like(amax, float("inf"))
        best_s = torch.zeros(amax.shape, dtype=torch.bfloat16)
        for alpha in ge.Q4_ALPHAS:
            s = (amax * (alpha / 7.5)).clamp_min(1e-12).to(torch.bfloat16)
            sf = s.float().clamp_min(1e-12)[..., None]
            torch.div(wf, sf, out=t).round_().clamp_(-8, 7)
            torch.sub(wf, t.mul_(sf), out=t)
            err = t.pow_(2).sum(2) if cwv is None else t.pow_(2).mul_(cwv).sum(2)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
        q[r0:r0 + n] = torch.div(wf, best_s.float().clamp_min(1e-12)[..., None], out=t).round_().clamp_(-8, 7) \
            .to(torch.int8).reshape(n, K)
        S[r0:r0 + n] = best_s
    return q, S


def dequant(q, S):
    n, K = q.shape
    return (q.float().reshape(n, K // GROUP, GROUP) * S.float()[..., None]).reshape(n, K)


def gptq_factor(H, n, damps, keep=True):
    """upper Cholesky factor U of (H / n + damp x mean diag x I)^-1 for the first damp in damps that factorizes; dead
    columns (no activation) get a unit diagonal. keep=False consumes H. Returns (U, damp) or (None, None)"""
    A = H.clone() if keep else H
    A.div_(max(n, 1))
    d = A.diagonal()
    dead = torch.nonzero(d <= 0).reshape(-1)
    if dead.numel():
        A[dead, dead] = 1.0
    mean = float(d.mean())
    if not (mean > 0 and np.isfinite(mean)):
        return None, None
    added = 0.0
    for damp in damps:
        d.add_(damp * mean - added)
        added = damp * mean
        L, info = torch.linalg.cholesky_ex(A)
        if int(info):
            del L
            continue
        Ai = torch.cholesky_inverse(L)
        del L
        U, info = torch.linalg.cholesky_ex(Ai, upper=True)
        del Ai
        ud = U.diagonal()
        if int(info) == 0 and bool(torch.isfinite(ud).all()) and bool((ud > 0).all()):
            return U, damp
        del U
    return None, None


def gptq_quant(W, U, cw):
    """GPTQ over the columns in order, one 128-column group at a time (the group's scale chosen when it is reached,
    by alpha_quant with the column weights cw on the error-updated weights), rows in blocks of at most 2^24 values"""
    N, K = W.shape
    G = K // GROUP
    q = torch.empty(N, K, dtype=torch.int8)
    S = torch.empty(N, G, dtype=torch.bfloat16)
    rb = max(64, min(N, (1 << 24) // K) // 64 * 64)
    for r0 in range(0, N, rb):
        n = min(rb, N - r0)
        Wb = W[r0:r0 + n].float()
        E1 = torch.empty(n, GROUP)
        Q1 = torch.empty(n, GROUP)
        for g in range(G):
            i1, i2 = g * GROUP, (g + 1) * GROUP
            W1 = Wb[:, i1:i2]
            _, s = alpha_quant(W1, cw[i1:i2])
            s = s.reshape(n)
            sf = s.float().clamp_min(1e-12)
            U1 = U[i1:i2, i1:i2]
            for j in range(GROUP):
                w = W1[:, j]
                qj = torch.div(w, sf).round_().clamp_(-8, 7)
                Q1[:, j] = qj
                e = (w - qj * sf).div_(U1[j, j])
                if j + 1 < GROUP:
                    W1[:, j + 1:].addr_(e, U1[j, j + 1:], alpha=-1.0)
                E1[:, j] = e
            if i2 < K:
                Wb[:, i2:].addmm_(E1, U[i1:i2, i2:], alpha=-1.0)
            q[r0:r0 + n, i1:i2] = Q1.to(torch.int8)
            S[r0:r0 + n, g] = s
        del Wb
    return q, S


def q4_write(dst, q, S, W, kb=0):
    """int4 values q (N, K) and scales S (N, K / 128) in q4_into's byte layout into dst (a bf16 region of
    PL.mat(N, K + kb) values); kb: W's last kb columns are a bias object, stored exactly as q4_into stores it"""
    N, Kt = W.shape
    K = Kt - kb
    G = K // GROUP
    assert q.shape == (N, K) and S.shape == (N, G), (q.shape, S.shape, N, K)
    if kb:
        dall = dst.view(torch.uint8).view(N // 64, (K + kb) // 128, 2, 2112)
        dall[:, K // 128:] = 0
        bt = dall[:, K // 128]
        bt[:, :, :2048].view(N // 64, 2, 4, 16, 8, 4)[:, :, :, 0, 0, :] = 0x11
        bt[:, :, 2048:] = W[:, K].contiguous().view(torch.uint8).view(N // 64, 2, 64)
        db = dall[:, :K // 128]
    else:
        db = dst.view(torch.uint8).view(N // 64, G, 2, 2112)
    pb = max(1, (1 << 21) // max(64 * K, 1))  # panels per step (temporaries of about 2M int4 values)
    for P0 in range(0, N // 64, pb):
        P1 = min(N // 64, P0 + pb)
        qt = q[P0 * 64:P1 * 64].reshape(P1 - P0, 2, 4, 8, G, 16, 8).permute(0, 4, 1, 2, 5, 6, 3) \
            .reshape(P1 - P0, G, 2, 2048, 2)
        qu = qt.view(torch.uint8)
        db[P0:P1, :, :, :2048] = (qu[..., 0] & 0x0F) | ((qu[..., 1] & 0x0F) << 4)
        db[P0:P1, :, :, 2048:] = S[P0 * 64:P1 * 64].reshape(P1 - P0, 2, 32, G).permute(0, 3, 1, 2).contiguous() \
            .view(torch.uint8).view(P1 - P0, G, 2, 64)


# ---- calibration statistics of one matrix input ----
class Stat:
    """E[x^2] per input column over the fitting tokens, the Hessian X^T X when GPTQ needs it, and the held-out
    inputs (bf16, at most val_cap rows)"""

    def __init__(self, K, full, val_cap):
        self.K, self.n = K, 0
        self.sq = torch.zeros(K, dtype=torch.float64)
        self.H = torch.zeros(K, K) if full else None
        self.val, self.nval, self.val_cap = [], 0, val_cap
        self.U = None
        self.factored = False
        self.damp = None

    def add(self, X, val):
        X = X.reshape(-1, self.K)
        if val:
            take = min(X.shape[0], self.val_cap - self.nval)
            if take > 0:
                self.val.append(X[:take].clone())
                self.nval += take
            return
        for r in range(0, X.shape[0], 2048):
            Xf = X[r:r + 2048].float()
            self.sq += Xf.pow(2).sum(0).double()
            if self.H is not None:
                self.H.addmm_(Xf.t(), Xf)
        self.n += X.shape[0]

    def cw(self):
        """AWQ-lite column weights: E[x^2] normalized to mean 1, plus CW_FLOOR"""
        m = self.sq / max(self.n, 1)
        mu = float(m.mean())
        return ((m / mu) if mu > 0 else torch.ones_like(m)).float() + CW_FLOOR

    def xval(self):
        return torch.cat(self.val).float() if self.val else None

    def factor(self, damps, keep):
        if not self.factored:
            self.factored = True
            if self.H is not None:
                self.U, self.damp = gptq_factor(self.H, self.n, damps, keep=keep)
                if not keep:
                    self.H = None
        return self.U


def out_err(W, cands, Xv, energy=False):
    """held-out squared output error sum |Xv (W - W_hat)^T|^2 of each candidate (q, S), and optionally
    sum |Xv W^T|^2; rows in chunks"""
    N, K = W.shape
    nv = Xv.shape[0]
    rb = max(64, min(N, (1 << 22) // max(K, nv)) // 64 * 64)
    errs = [0.0] * len(cands)
    en = 0.0
    for r0 in range(0, N, rb):
        Wc = W[r0:r0 + rb].float()
        if energy:
            en += float((Xv @ Wc.t()).pow_(2).sum())
        for j, (q, S) in enumerate(cands):
            dW = Wc - dequant(q[r0:r0 + rb], S[r0:r0 + rb])
            errs[j] += float((Xv @ dW.t()).pow_(2).sum())
    return errs, en


def fit_err(W, cands, H):
    """the same over the fitting tokens through their Hessian: sum over rows of dW H dW^T"""
    N, K = W.shape
    rb = max(64, min(N, (1 << 22) // K) // 64 * 64)
    errs = [0.0] * len(cands)
    for r0 in range(0, N, rb):
        Wc = W[r0:r0 + rb].float()
        for j, (q, S) in enumerate(cands):
            dW = Wc - dequant(q[r0:r0 + rb], S[r0:r0 + rb])
            errs[j] += float(((dW @ H) * dW).sum())
    return errs


# ---- calibration text ----
def is_ko(s):
    return any("\uac00" <= c <= "\ud7a3" for c in s)


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


def cal_windows(tok, text, seq_len, n_tokens):
    """English / Korean windows alternating, as many of each; returns (tokens (S, seq_len) int64, lang (S,), info)"""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    bos = tok.bos_token_id
    probe = tok("a")["input_ids"]
    use_bos = bos is not None and len(probe) > 0 and probe[0] == bos
    body = seq_len - (1 if use_bos else 0)
    wins, ntok = {}, {}
    for lang in (0, 1):
        ps = [p for p in paras if is_ko(p) == bool(lang)]
        ids = tok("\n\n".join(ps), add_special_tokens=False)["input_ids"] if ps else []
        ntok[lang] = len(ids)
        wins[lang] = [([bos] if use_bos else []) + list(ids[j * body:(j + 1) * body]) for j in range(len(ids) // body)]
    want = max(1, n_tokens // seq_len)
    if wins[0] and wins[1]:
        per = min(max(1, want // 2), len(wins[0]), len(wins[1]))
        seqs, lang = [], []
        for j in range(per):
            seqs += [wins[0][j], wins[1][j]]
            lang += [0, 1]
    else:
        only = 0 if wins[0] else 1
        seqs = wins[only][:want]
        lang = [only] * len(seqs)
    if not seqs:
        raise ValueError(f"the calibration text has {ntok[0]} English + {ntok[1]} Korean tokens, fewer than one "
                         f"window of {seq_len}")
    info = dict(text_tokens_en=ntok[0], text_tokens_ko=ntok[1], windows_en=lang.count(0), windows_ko=lang.count(1),
                seq_len=seq_len, bos=bool(use_bos), requested_tokens=n_tokens, tokens=len(seqs) * seq_len)
    return torch.tensor(seqs, dtype=torch.int64), lang, info


# ---- the checkpoint, one layer at a time ----
class LayerCache:
    """STReader.get with the tensors of the current layer kept until clear(): the calibration forward and the
    packing read each weight from the file once"""

    def __init__(self, f):
        self.f, self.c = f, {}

    def get(self, k):
        t = self.c.get(k)
        if t is None:
            t = self.c[k] = self.f.get(k)
        return t

    def get_rows(self, k, r0, r1):
        return self.f.get_rows(k, r0, r1)

    def clear(self):
        self.c.clear()


class HostBuf:
    """what Engine's packing code needs of an NPU buffer: .data (uint16 host memory) and a buffer object to sync"""

    class _BO:
        def sync(self, *a):
            pass

    def __init__(self, arr):
        self.data = arr
        self._bo = HostBuf._BO()

    def buffer_object(self):
        return self._bo


class Packer:
    def __init__(self, args, model_dir, f, spec, PL, recipe):
        self.args, self.f, self.spec, self.PL, self.recipe = args, f, spec, PL, recipe
        self.cache = LayerCache(f)
        self.W = gf.Weights(spec, self.cache.get)
        self.rot = gf.Rotary(model_dir, spec)
        self.stats, self.lm_stat, self.cur = None, None, None
        self.rows = []      # per int4 matrix: name, shape, errors, pick, note
        self.notes = []     # fallbacks
        self.layer_rows = []
        self.t_fwd = self.t_q = 0.0

    # -- calibration hidden states --
    def start(self, tokens, lang, val_every, eval_tokens, use_eval):
        s = self.spec
        S, T = tokens.shape
        pair = torch.arange(S) // 2
        npair = int(pair.max()) + 1
        val = torch.zeros(S, dtype=torch.bool)
        if use_eval and npair >= val_every >= 2:
            val = (pair % val_every) == (val_every - 1)
        elif use_eval and npair >= 2:  # fewer pairs than --val-every: hold out the last one
            val = pair == npair - 1
        self.val = val
        self.n_fit = int((~val).sum()) * T
        self.n_val = min(int(val.sum()) * T, eval_tokens) if bool(val.any()) else 0
        self.T = T
        gn = s.global_names()
        mm = self.f.memmap_u16(gn["embed"])
        flat = tokens.reshape(-1).numpy()
        if mm is not None:
            x = torch.from_numpy(np.ascontiguousarray(mm[flat]).view(np.int16)).view(torch.bfloat16)
            del mm
        else:
            x = self.f.get(gn["embed"])[torch.from_numpy(flat)]
        if s.embed_scale != 1.0:
            x = x * torch.tensor(s.embed_scale, dtype=torch.bfloat16)
        if s.D != s.D_ckpt:
            x = F.pad(x, (0, s.D - s.D_ckpt))
        self.x = x.float().reshape(S, T, s.D)
        self.ropes = {k: self.rot(torch.arange(T), k) for k in set(s.kinds) - {"conv"}}

    def _batches(self):
        """sequence index batches of at most --fwd-tokens tokens, fitting and held-out sequences apart"""
        nb = max(1, self.args.fwd_tokens // self.T)
        out = []
        for flag in (False, True):
            idx = torch.nonzero(self.val == flag).reshape(-1)
            out += [(idx[j:j + nb], flag) for j in range(0, idx.numel(), nb)]
        return out

    def _stat(self, mat, K):
        full = self.recipe == "gptq_v1" and self.n_fit >= self.args.gptq_min_ratio * K
        return Stat(K, full, self.n_val)

    def forward_layer(self, i):
        """layer i over all calibration sequences with the unquantized weights: statistics of the inputs of its int4
        matrices, the hidden states advanced to the next layer"""
        s, PL, W = self.spec, self.PL, self.W
        D, eps, kind = s.D, s.eps, s.kinds[i]
        dn = s.D_ckpt if s.D != s.D_ckpt else None
        need = {m for m in ("qkv", "o", "w13", "w2") if PL.W4M.get(m)}
        if kind == "conv":
            need -= {"qkv", "o"}
        Ks = dict(qkv=D, o=PL.QD, w13=D, w2=PL.FF_W2)
        st = {m: self._stat(m, Ks[m]) for m in need}
        wc = {}  # role -> (weight, bias) in the engine's shapes, made once per layer

        def lin(x, r):
            if r not in wc:
                wc[r] = (W.layer(i, r), W.bias(i, r))
            return F.linear(x, *wc[r])

        in_norm, mlp_norm = W.layer(i, "in_norm"), W.layer(i, "mlp_norm")
        post_mix = W.layer(i, "post_mix") if s.postnorm else None
        post_mlp = W.layer(i, "post_mlp") if s.postnorm else None
        for idx, flag in self._batches():
            xb = self.x[idx]                                   # (B, T, D) f32
            B, T = xb.shape[0], xb.shape[1]
            h = ge.rms(xb.reshape(B * T, D).to(torch.bfloat16), in_norm, eps, 2048, dn)
            if kind == "conv":
                bcx = lin(h, "conv_in").reshape(B, T, 3 * D)
                Bm, Cm, xm = bcx[..., :D], bcx[..., D:2 * D], bcx[..., 2 * D:]
                bx = (Bm * xm).transpose(1, 2)
                cw = W.layer(i, "conv_w")[:, 0, :]
                co = F.conv1d(bx, cw[:, None, :], padding=s.conv_L - 1, groups=D)[:, :, :T].transpose(1, 2)
                y = (Cm * co).reshape(B * T, D)
                o = lin(y, "conv_out")
                del bcx, Bm, Cm, xm, bx, co, y
            else:
                if "qkv" in st:
                    st["qkv"].add(h, flag)
                nq, NH, NKV, HD = s.NH * s.HD, s.NH, s.NKV, s.HD
                q = lin(h, "q").reshape(B, T, NH, HD)
                k = lin(h, "k").reshape(B, T, NKV, HD)
                v = lin(h, "v").reshape(B, T, NKV, HD)
                g = lin(h, "g").reshape(B, T, NH) if s.gate else None
                if s.qknorm:
                    q = ge.rms(q.reshape(-1, HD), W.layer(i, "q_norm"), eps, 1 << 30).reshape(B, T, NH, HD)
                    k = ge.rms(k.reshape(-1, HD), W.layer(i, "k_norm"), eps, 1 << 30).reshape(B, T, NKV, HD)
                c, sn = self.ropes[kind]
                c, sn = c[None, :, None, :], sn[None, :, None, :]
                half = HD // 2

                def rot(t):
                    tf = t.float()
                    return (tf * c + torch.cat((-tf[..., half:], tf[..., :half]), dim=-1) * sn).to(torch.bfloat16)

                q, k = rot(q), rot(k)
                qh, kh, vh = (t.transpose(1, 2).float() for t in (q, k, v))
                Wn = s.window if kind == "sliding" else 0
                if Wn and T > Wn:
                    ii = torch.arange(T)[:, None]
                    jj = torch.arange(T)[None, :]
                    a = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=(jj <= ii) & (ii - jj < Wn),
                                                       scale=HD ** -0.5, enable_gqa=True)
                else:
                    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=HD ** -0.5, enable_gqa=True)
                a = a.transpose(1, 2).to(torch.bfloat16)       # (B, T, NH, HD)
                if s.gate:
                    a = a * torch.sigmoid(g)[..., None]
                a = a.reshape(B * T, nq).contiguous()
                if "o" in st:
                    st["o"].add(a, flag)
                o = lin(a, "o")
                del q, k, v, g, qh, kh, vh, a
            xb = xb.reshape(B * T, D)
            xb = xb + (ge.rms(o, post_mix, eps, 2048, dn) if s.postnorm else o).float()
            h2 = ge.rms(xb.to(torch.bfloat16), mlp_norm, eps, 2048, dn).contiguous()
            if "w13" in st:
                st["w13"].add(h2, flag)
            mm = F.silu(lin(h2, "w1")) * lin(h2, "w3")
            if "w2" in st:
                mm_w2 = F.pad(mm, (0, PL.FF_W2 - s.FF)) if PL.FF_W2 > s.FF else mm
                st["w2"].add(mm_w2, flag)
            fo = lin(mm, "w2")
            xb = xb + (ge.rms(fo, post_mlp, eps, 2048, dn) if s.postnorm else fo).float()
            self.x[idx] = xb.reshape(B, T, D)
            del h, o, h2, mm, fo, xb
        if i == s.NL - 1 and PL.W4M.get("lm"):  # an int4 LM head: the final norm's output
            self.lm_stat = self._stat("lm", D)
            fn = W.final_norm()
            for idx, flag in self._batches():
                xb = self.x[idx].reshape(-1, D)
                self.lm_stat.add(ge.rms(xb.to(torch.bfloat16), fn, eps, 2048, dn), flag)
        return st

    # -- the hooks into Engine's packing --
    def pack_layer(self, v, i, Wts):
        t0 = time.perf_counter()
        self.cache.clear()
        self.stats = self.forward_layer(i)
        self.cur = i
        t1 = time.perf_counter()
        self.t_fwd += t1 - t0
        n0 = len(self.rows)
        ge.Engine.pack_layer(self.eng, v, i, Wts)
        t2 = time.perf_counter()
        self.t_q += t2 - t1
        self.stats = None
        self.cache.clear()
        if i == self.spec.NL - 1:
            self.x = None
            gc.collect()
        mats = " | ".join(f"{r['mat']} {r['pick']}" + (f" {100 * r['gain']:+.1f}%" if r.get("gain") is not None else "")
                          for r in self.rows[n0:])
        log(f"layer {i + 1}/{self.spec.NL} ({self.spec.kinds[i]}): forward {t1 - t0:.1f}s, quantize {t2 - t1:.1f}s | "
            f"{mats} | peak RSS {peak_rss_mb():.0f} MB")

    def put_mat(self, v, off, W, kb=0, mat=None):
        PL = self.PL
        if not (mat and PL.W4M.get(mat)):
            return ge.Engine.put_mat(self.eng, v, off, W, kb=kb, mat=mat)  # int8 / bf16: Engine's own bytes
        N, Kt = W.shape
        n = PL.mat(N, Kt, mat)
        if mat == "lm":
            st, name = self.lm_stat, f"lm[{off}]"
        else:
            st, name = self.stats[mat], f"L{self.cur}.{mat}"
        q, S = self.quantize(name, mat, W[:, :Kt - kb], st)
        q4_write(v[off:off + n], q, S, W, kb)

    def quantize(self, name, mat, Wk, st):
        a = self.args
        N, K = Wk.shape
        assert st is not None and st.K == K, (name, K, None if st is None else st.K)
        cw = st.cw()
        rtn = alpha_quant(Wk)
        awq = alpha_quant(Wk, cw)
        Xv = st.xval() if not a.no_eval else None
        row = dict(name=name, mat=mat, N=N, K=K, n_fit=st.n, n_val=0 if Xv is None else Xv.shape[0])
        pick, cur = "awq", awq
        if Xv is not None:
            (e_rtn, e_awq), en = out_err(Wk, [rtn, awq], Xv, energy=True)
            row.update(energy=en, rtn=e_rtn, awq=e_awq)
            if e_rtn < e_awq:
                pick, cur = "rtn", rtn
                self.notes.append(f"AWQ -> RTN fallback on {name} (held-out error {e_awq:.4g} >= {e_rtn:.4g})")
        if self.recipe == "gptq_v1":
            ref = row.get(pick)
            if st.n < a.gptq_min_ratio * K:
                self.notes.append(f"GPTQ -> AWQ fallback on {name} ({st.n} fitting tokens < "
                                  f"{a.gptq_min_ratio:g} x K = {int(a.gptq_min_ratio * K)})")
            else:
                keep = Xv is None  # without held-out tokens the fitting Hessian is the guard's measure
                U = st.factor((a.damp,) + tuple(d for d in DAMP_RETRY if d > a.damp), keep)
                if U is None:
                    self.notes.append(f"GPTQ -> AWQ fallback on {name} (Cholesky failed at damp "
                                      f"{', '.join(str(d) for d in (a.damp,) + DAMP_RETRY)})")
                else:
                    g = gptq_quant(Wk, U, cw)
                    if Xv is not None:
                        e_g = out_err(Wk, [g], Xv)[0][0]
                    else:
                        e_g, ref = fit_err(Wk, [g, cur], st.H)
                    row.update(gptq=e_g, damp=st.damp)
                    if e_g < ref:
                        pick, cur = "gptq", g
                    else:
                        self.notes.append(f"GPTQ -> AWQ fallback on {name} ({'held-out' if Xv is not None else 'fit'} "
                                          f"error {e_g:.4g} >= {ref:.4g})")
        row["pick"] = pick
        if "rtn" in row:
            row["gain"] = row[pick] / row["rtn"] - 1 if row["rtn"] > 0 else 0.0
        self.rows.append(row)
        if a.verbose:
            msg = f"  {name} {N}x{K}"
            if "energy" in row and row["energy"] > 0:
                msg += "".join(f" {r} {100 * row[r] / row['energy']:.3f}%" for r in ("rtn", "awq", "gptq") if r in row)
            log(msg + f" -> {pick}")
        return cur


def summarize(P, recipe):
    rows = P.rows
    picks = {}
    for r in rows:
        picks[r["pick"]] = picks.get(r["pick"], 0) + 1
    out = dict(matrices=len(rows), picks=picks, fallbacks=len(P.notes))
    if rows and all("rtn" in r for r in rows):
        tot = {k: sum(r[k] for r in rows) for k in ("rtn", "awq")}
        tot["chosen"] = sum(r[r["pick"]] for r in rows)
        if recipe == "gptq_v1":
            tot["gptq_where_tried"] = sum(r["gptq"] for r in rows if "gptq" in r)
        out["heldout_err_total"] = {k: round(v, 6) for k, v in tot.items()}
        out["heldout_change_vs_rtn"] = round(tot["chosen"] / tot["rtn"] - 1, 4) if tot["rtn"] > 0 else 0.0
        per = {}
        for r in rows:
            p = per.setdefault(r["mat"], [0.0, 0.0])
            p[0] += r["rtn"]
            p[1] += r[r["pick"]]
        out["heldout_change_by_matrix"] = {m: round(b / a_ - 1, 4) if a_ > 0 else 0.0 for m, (a_, b) in per.items()}
    return out


# ---- main ----
def model_path(name):
    if os.path.isabs(name) or os.path.isdir(name):
        return name
    return os.path.join(ROOT, "models", name)


def main(argv=None):
    global ge
    ap = argparse.ArgumentParser(description="offline AWQ-lite / guarded GPTQ int4 packer into the packed-weight cache")
    ap.add_argument("--model", help="model folder, or a name under <root>/models")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="awq", help="awq -> awq_v1 (default), gptq -> gptq_v1")
    ap.add_argument("--tune", action="append", default=[], help="knob=value as gen_run --tune (e.g. w4_w2=0); the "
                    "cache key follows the plan's weight layout, so bake one file per layout the engine runs with")
    ap.add_argument("--cal", default=os.path.join(HERE, "cal_bilingual.txt"), help="calibration text file(s), "
                    "comma-separated")
    ap.add_argument("--cal-tokens", type=int, default=16384, help="calibration tokens, half English and half Korean "
                    "(capped by the text; default 16384)")
    ap.add_argument("--seq-len", type=int, default=512, help="tokens per calibration window (default 512)")
    ap.add_argument("--damp", type=float, default=0.05, help="GPTQ diagonal damping x mean diag (default 0.05; "
                    "retried at 0.1, 0.2 when the factorization fails)")
    ap.add_argument("--gptq-min-ratio", type=float, default=2.0, help="GPTQ only on matrices with at least this many "
                    "fitting tokens per input column (default 2)")
    ap.add_argument("--val-every", type=int, default=8, help="every N-th English/Korean window pair is held out for "
                    "the guards (default 8)")
    ap.add_argument("--eval-tokens", type=int, default=2048, help="held-out tokens at most (default 2048)")
    ap.add_argument("--no-eval", action="store_true", help="no held-out split: all windows fit, AWQ is not checked "
                    "against RTN, GPTQ is checked against AWQ on the fitting Hessian")
    ap.add_argument("--pack-cache", default="", help="cache folder (default: as Engine, NPU_PACK_CACHE or "
                    "<NPU_CACHE_HOME or ~/.npu/cache>/packed)")
    ap.add_argument("--force", action="store_true", help="pack even when the cache already holds this key and recipe")
    ap.add_argument("--dry-eval", action="store_true", help="calibrate, quantize and report; write no cache file")
    ap.add_argument("--scratch", choices=("auto", "ram", "disk"), default="auto", help="packed buffers in RAM or in "
                    "scratch files next to the cache (auto: disk above 1.25 GiB)")
    ap.add_argument("--fwd-tokens", type=int, default=2048, help="tokens per calibration forward step (default 2048)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch's default)")
    ap.add_argument("--verbose", action="store_true", help="one line per int4 matrix (held-out error / output energy)")
    ap.add_argument("--json", default="", help="also write the summary to this JSON file")
    ap.add_argument("--selftest", action="store_true", help="CPU checks without a model: q4 byte layout against "
                    "gen_engine.q4_into, GPTQ / AWQ error ordering")
    args = ap.parse_args(argv)
    ge, stubbed = import_engine()
    if stubbed:
        log(f"NPU runtime not importable here: stubbed {', '.join(stubbed)} for the import (CPU-only packing)")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.selftest:
        return selftest()
    if not args.model:
        ap.error("--model is required (or --selftest)")
    t_start = time.perf_counter()
    recipe = RECIPES[args.recipe]
    model_dir = model_path(args.model)
    f = ge.STReader(model_dir)
    spec = gs.Spec(model_dir, f.keys())
    tune = gs.Tune.parse(args.tune, tmax=2048, w8=1, w4=1)
    PL = gs.Plan(spec, tune)
    if not PL.w4:
        raise SystemExit("the plan is not int4 (--tune w4=0?): offline recipes exist only for int4 weights")
    bad = gf.check_checkpoint(spec, {k: tuple(m[2]["shape"]) for k, m in f.where.items()})
    if bad:
        raise SystemExit("the checkpoint does not match the family description: " + "; ".join(bad[:8]))
    log(f"model {os.path.basename(model_dir.rstrip(chr(92) + '/'))}: {spec.describe()}")
    log(f"recipe {recipe}; tune {json.dumps(tune.as_dict())}; int4 matrices "
        f"{[m for m, x in PL.W4M.items() if x]}")
    cdir = ge.pack_cache_dir(args.pack_cache or None)
    if cdir is None and not args.dry_eval:
        raise SystemExit("the pack cache is off (NPU_PACK_CACHE=0): give --pack-cache <folder> or --dry-eval")
    key = ge.pack_key(f, spec, PL, recipe)
    path = ge.pack_path(cdir or ".", spec, PL, recipe, key)
    have = []
    if cdir is not None:
        for r in ge.PACK_RECIPES_W4:
            p = ge.pack_path(cdir, spec, PL, r, ge.pack_key(f, spec, PL, r))
            m = ge.read_pack_header(p) if os.path.exists(p) else None
            if m is not None:
                have.append(r)
        log(f"cache {cdir}: this layout has {', '.join(have) or 'no files'}; Engine's lookup order "
            f"{' > '.join(ge.pack_recipes(PL))}")
        better = [r for r in ge.PACK_RECIPES_W4[:ge.PACK_RECIPES_W4.index(recipe)] if r in have]
        if better:
            log(f"note: {', '.join(better)} is ahead of {recipe} in the lookup order; Engine loads it, not this file "
                f"(NPU_W4_RECIPE={recipe} picks this one)")
    if recipe in have and not args.force and not args.dry_eval:
        log(f"already in the cache: {path} (--force packs again)")
        f.close()
        return 0
    # calibration windows
    text = "\n\n".join(open(p, "rb").read().decode("utf-8").replace("\r\n", "\n") for p in args.cal.split(","))
    tok = load_tokenizer(model_dir)
    tokens, lang, cinfo = cal_windows(tok, text, args.seq_len, args.cal_tokens)
    cinfo["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    cinfo["files"] = [os.path.basename(p) for p in args.cal.split(",")]
    if cinfo["tokens"] < args.cal_tokens:
        log(f"note: the calibration text gives {cinfo['tokens']} tokens in balanced windows, fewer than "
            f"--cal-tokens {args.cal_tokens} (add text with --cal a.txt,b.txt)")
    # buffers: RAM or scratch files
    nbytes = 2 * (PL.WAN + PL.WBN + PL.W_SIZE_LM)
    use_disk = args.scratch == "disk" or (args.scratch == "auto" and nbytes > SCRATCH_RAM_MAX)
    scratch = []

    def alloc(name, n):
        if not use_disk:
            return np.zeros(n, dtype=np.uint16)
        d = cdir or os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        p = f"{path}.tmp.{os.getpid()}.scratch-{name}"
        scratch.append(p)
        return np.memmap(p, dtype=np.uint16, mode="w+", shape=(n,))

    P = Packer(args, model_dir, f, spec, PL, recipe)
    P.start(tokens, lang, args.val_every, args.eval_tokens, not args.no_eval)
    cinfo.update(fit_tokens=P.n_fit, heldout_tokens=P.n_val)
    log(f"calibration: {cinfo['windows_en']} English + {cinfo['windows_ko']} Korean windows of {args.seq_len} "
        f"(text {cinfo['text_tokens_en']} + {cinfo['text_tokens_ko']} tokens): {P.n_fit} fitting, {P.n_val} held out; "
        f"buffers {nbytes / 2**30:.2f} GiB in {'scratch files' if use_disk else 'RAM'}")
    eng = ge.Engine.__new__(ge.Engine)  # Engine's packing methods on host buffers; no NPU, no compile
    eng.spec, eng.PL, eng.tune, eng.log = spec, PL, tune, log
    eng.wab = [HostBuf(alloc("WA", PL.WAN)), HostBuf(alloc("WB", PL.WBN))]
    eng.lm = HostBuf(alloc("LM", PL.W_SIZE_LM))
    eng.small = {}
    eng.put_mat = P.put_mat          # instance attributes ahead of Engine's methods: int4 matrices through
    eng.pack_layer = P.pack_layer    # the recipe, everything else through Engine's own code
    P.eng = eng
    rc = 0
    try:
        ge.Engine._pack_online(eng, P.cache)
        P.cache.clear()
        summ = summarize(P, recipe)
        secs = time.perf_counter() - t_start
        for n in P.notes:
            log(n)
        log(f"SUMMARY {json.dumps(summ)}")
        meta = dict(key=key, recipe=recipe, model=os.path.basename(spec.dir.rstrip("\\/")), fmt="w4",
                    describe=spec.describe(), packer="pack_w4", created=time.strftime("%Y-%m-%d %H:%M:%S"),
                    tune=tune.as_dict(), calibration=cinfo, damp=args.damp, gptq_min_ratio=args.gptq_min_ratio,
                    summary=summ, seconds=round(secs, 1), torch=torch.__version__)
        wrote = False
        if not args.dry_eval:
            small = {f"L{i}.{k}": v for i in sorted(eng.small) for k, v in eng.small[i].items()}
            small["final_norm"] = eng.final_norm
            t1 = time.perf_counter()
            wrote = ge.write_pack(path, meta, [("WA", ge._u8(eng.wab[0])), ("WB", ge._u8(eng.wab[1])),
                                               ("LM", ge._u8(eng.lm))], small, log)
            if wrote:
                log(f"wrote {path} ({os.path.getsize(path) / 2**30:.2f} GB) in {time.perf_counter() - t1:.1f}s")
            else:
                rc = 1
        secs = time.perf_counter() - t_start
        log(f"DONE recipe {recipe} in {secs:.1f}s (calibration forward {P.t_fwd:.1f}s, quantize + pack {P.t_q:.1f}s), "
            f"peak RSS {peak_rss_mb():.0f} MB, cache {'written: ' + path if wrote else 'not written'}")
        if args.json:
            json.dump(dict(meta, path=path if wrote else None, matrices=P.rows, notes=P.notes, seconds=round(secs, 1),
                           peak_rss_mb=round(peak_rss_mb())), open(args.json, "w", encoding="utf-8"), indent=1)
    finally:
        f.close()
        eng.wab = eng.lm = None
        P.eng = None
        gc.collect()
        for p in scratch:
            try:
                os.remove(p)
            except OSError as e:
                log(f"scratch file not removed ({e}): {p}")
    return rc


# ---- self test (no model, no NPU) ----
def selftest():
    torch.manual_seed(0)
    ok = True
    # 1. q4_write(alpha_quant(W)) is q4_into's bytes, with and without a bias object
    for N, K, kb in ((64, 256, 0), (128, 512, 0), (192, 256, 256), (256, 1024, 256)):
        W = (torch.randn(N, K + kb) * 0.02)
        W[torch.rand(N, K + kb) < 0.002] *= 40
        W[3] = 0
        if kb:
            W[:, K + 1:] = 0
        W = W.to(torch.bfloat16)
        PLk = ((K + kb) // 256) * 4224  # bf16 values per 64-row panel (int4: 256 k per 4224-value object)
        a = torch.zeros(N // 64 * PLk, dtype=torch.bfloat16)
        b = torch.zeros_like(a)
        ge.q4_into(a, W, kb=kb)
        q, S = alpha_quant(W[:, :K])
        q4_write(b, q, S, W, kb)
        same = torch.equal(a.view(torch.int16), b.view(torch.int16))
        ok &= same
        log(f"selftest q4 layout {N}x{K}+{kb}: {'identical to q4_into' if same else 'DIFFERENT'}")
    # 2. on correlated activations: weighted errors rtn >= awq, GPTQ lower again on held-out data
    N, K, n = 256, 512, 4096
    Wt = (torch.randn(N, K) * 0.02).to(torch.bfloat16)
    mix = torch.randn(K, K) / K ** 0.5 + torch.eye(K)
    scale = torch.ones(K)
    scale[torch.randperm(K)[:16]] = 12.0  # a few outlier channels, as in real activations
    X = (torch.randn(n + 1024, K) @ mix) * scale
    st = Stat(K, True, 1024)
    st.add(X[:n].to(torch.bfloat16), False)
    st.add(X[n:].to(torch.bfloat16), True)
    cw = st.cw()
    rtn, awq = alpha_quant(Wt), alpha_quant(Wt, cw)
    U = st.factor((0.05, 0.1, 0.2), keep=True)
    g = gptq_quant(Wt, U, cw)
    (er, ea, eg), en = out_err(Wt, [rtn, awq, g], st.xval(), energy=True)
    fr, fa, fg = fit_err(Wt, [rtn, awq, g], st.H)
    log(f"selftest errors (held-out / output energy): rtn {100 * er / en:.3f}%, awq {100 * ea / en:.3f}%, "
        f"gptq {100 * eg / en:.3f}% (damp {st.damp}); fit Hessian: rtn {fr:.4g}, awq {fa:.4g}, gptq {fg:.4g}")
    good = ea < er and eg < ea
    ok &= good
    log(f"selftest error order rtn > awq > gptq: {'yes' if good else 'NO'}")
    # 3. a rank-poor Hessian still factors with damping (the retry path), and q stays in [-8, 7]
    st2 = Stat(K, True, 0)
    st2.add(torch.randn(K // 4, K).to(torch.bfloat16), False)
    U2 = st2.factor((0.05, 0.1, 0.2), keep=True)
    g2 = gptq_quant(Wt, U2, st2.cw()) if U2 is not None else None
    good = U2 is not None and int(g2[0].min()) >= -8 and int(g2[0].max()) <= 7
    ok &= good
    log(f"selftest rank-poor Hessian ({K // 4} tokens, K {K}): {'factored at damp ' + str(st2.damp) if U2 is not None else 'failed'}")
    # 4. Engine's packing functions take host buffers (numpy memory map through bfv / _u8)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        mm = np.memmap(os.path.join(d, "x"), dtype=np.uint16, mode="w+", shape=(4096,))
        hb = HostBuf(mm)
        v = ge.bfv(hb)
        v[:3] = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
        good = int(mm[1]) == 0x4000 and ge._u8(hb).nbytes == 8192
        ok &= good
        del v, hb, mm
        gc.collect()
    log(f"selftest host buffers through gen_engine.bfv / _u8: {'ok' if good else 'FAILED'}")
    log("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
