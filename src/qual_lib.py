# Quality evaluation of the decode engine: the pieces shared by qual_ref.py (CPU: the precise reference and the CPU
# variants), gen_run.py --qual (the NPU engine), qual_kld.py (llama.cpp) and qual_report.py (tables).
#
# Method
#   Text      qual_text.txt: original English and Korean running text (alternating passages), tokenized once as a
#             whole and cut into consecutive windows of WIN tokens, the first token of every window replaced by BOS
#             when the tokenizer adds one. This is what llama.cpp's llama-perplexity does with `-f text -c WIN`, so
#             the same windows can be scored by both; llama-perplexity scores positions WIN/2 .. WIN-2 of each
#             window (subset "half2" below), this evaluation every position from 0.
#   Reference bf16 weights as released, fp32 activations (qual_ref.py --variant ref32). Stored per position:
#             the K most probable tokens with their log-probabilities and the probability mass of the rest
#             (qual_ref_<model>.npz), and the full fp32 logits of every STRIDE-th position (qual_ref_<model>_full.npy).
#   Variant   teacher-forced on the same tokens. Per position: its top token (agreement = same as the reference's;
#             "agree_tol" also counts positions where the reference's top token shares the variant's highest logit:
#             logits returned in bf16 have steps of 0.06-0.25 near the top, so exact ties are common there),
#             KL(reference || variant) on the K reference tokens plus one bucket for all other tokens ("kl": a lower
#             bound of the true KL that misses only what happens inside the reference's tail mass), the exact KL on
#             the positions with full logits ("kl_exact"), and the NLL of the token that actually follows.
#   Errors    standard errors are computed from blocks of 64 consecutive positions (cluster-robust), because
#             neighbouring positions are not independent; the naive per-position value is reported next to it.
import ctypes
import glob
import json
import os
import threading
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
EMB = os.path.join(ROOT, "results")
os.makedirs(EMB, exist_ok=True)
TEXT = os.path.join(HERE, "qual_text.txt")
RESULTS = os.path.join(EMB, "qual_results.json")
BLOCK = 64  # positions per block for the standard errors


def model_dir(name):
    return name if os.path.isabs(name) else os.path.join(ROOT, "models", name)


def ref_path(model):
    return os.path.join(EMB, f"qual_ref_{os.path.basename(model)}.npz")


def pos_path(model, variant, part=""):
    return os.path.join(EMB, f"qual_pos_{os.path.basename(model)}__{variant}" + (f"__{part}" if part else "") + ".npz")


# ---- free physical memory (Windows): other workloads share the PC ----
class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
        [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                           "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def avail_gb():
    if os.name != "nt":
        return 99.0
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


LOW = [99.0]


def start_guard(limit=2.5):
    """stop the process at once when free physical memory falls under `limit` GB"""
    def run():
        while True:
            a = avail_gb()
            LOW[0] = min(LOW[0], a)
            if a < limit:
                print(f"MEMORY GUARD: available {a:.2f} GB < {limit} GB -> stopping", flush=True)
                os._exit(3)
            time.sleep(0.25)
    threading.Thread(target=run, daemon=True).start()


# ---- text and windows ----
def load_text(path=TEXT):
    return open(path, "rb").read().decode("utf-8").replace("\r\n", "\n")


def _is_ko(s):
    return any("\uac00" <= c <= "\ud7a3" for c in s)


def build_windows(tok, text, win, n_win=0):
    """tokens [S, win] (first token of each window = BOS if the tokenizer adds one) and the language of the passage
    each token comes from (0 English, 1 Korean)"""
    enc = tok(text, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    bos = tok.bos_token_id
    add_bos = bos is not None and len(ids) > 0 and ids[0] == bos
    starts, langs, p = [], [], 0
    for para in text.split("\n\n"):
        starts.append(p)
        langs.append(1 if _is_ko(para) else 0)
        p += len(para) + 2
    starts = np.array(starts)
    lang = np.array([langs[max(0, int(np.searchsorted(starts, o[0], side="right")) - 1)] for o in offs], dtype=np.int8)
    avail = len(ids) // win
    S = min(n_win, avail) if n_win else avail
    assert S >= 1, f"the text has only {len(ids)} tokens"
    tokens = np.array(ids[:S * win], dtype=np.int32).reshape(S, win).copy()
    if add_bos:
        tokens[:, 0] = bos
    return dict(tokens=tokens, lang=lang[:S * win].reshape(S, win).copy(), add_bos=bool(add_bos), n_text_tokens=len(ids))


# ---- the reference ----
class Ref:
    """Per position n = window * W + t: topi/toplp (the K most probable tokens, log-probabilities), tail (probability
    mass outside them), ent (entropy), nll (of the token that follows; NaN at a window's last position); full fp32
    logits for the positions n with n % stride == stride - 1."""

    def __init__(self, tokens, lang, V, K, stride, meta):
        self.tokens, self.lang = tokens, lang
        self.S, self.W = tokens.shape
        self.N, self.V, self.K, self.stride = self.S * self.W, V, K, stride
        self.meta = meta
        self.topi = np.zeros((self.N, K), np.int32)
        self.toplp = np.zeros((self.N, K), np.float32)
        self.tail = np.zeros(self.N, np.float64)
        self.ent = np.zeros(self.N, np.float64)
        self.nll = np.full(self.N, np.nan)
        self.full = None  # [N // stride, V] float32 (memory map)

    @property
    def nxt(self):
        """the token that follows position n (-1 at a window's last position)"""
        nx = np.full((self.S, self.W), -1, np.int64)
        nx[:, :-1] = self.tokens[:, 1:]
        return nx.reshape(-1)

    def open_full(self, path, create=False):
        shape = (self.N // self.stride, self.V)
        if create:
            self.full = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        else:
            self.full = np.load(path, mmap_mode="r")
            assert self.full.shape == shape, (self.full.shape, shape)

    def fill(self, n0, logits):
        """reference side: fp32 logits [T, V] of positions n0 .. n0+T-1"""
        nxt = torch.from_numpy(self.nxt)
        for c0 in range(0, logits.shape[0], BLOCK):
            lg = logits[c0:c0 + BLOCK]
            n = np.arange(n0 + c0, n0 + c0 + lg.shape[0])
            lp = torch.log_softmax(lg.double(), -1)
            p = lp.exp()
            v, i = lp.topk(self.K, -1)
            self.topi[n], self.toplp[n] = i.numpy(), v.float().numpy()
            self.ent[n] = -(p * lp).sum(-1).numpy()
            self.tail[n] = p.scatter(1, i, 0.0).sum(-1).numpy()
            t = nxt[n]
            self.nll[n] = torch.where(t >= 0, -lp.gather(1, t.clamp_min(0)[:, None])[:, 0],
                                      torch.tensor(float("nan"), dtype=torch.float64)).numpy()
            ex = (n % self.stride) == self.stride - 1
            if self.full is not None and ex.any():
                self.full[n[ex] // self.stride] = lg[torch.from_numpy(ex)].float().numpy()

    def save(self, path):
        np.savez(path, tokens=self.tokens, lang=self.lang, topi=self.topi, toplp=self.toplp, tail=self.tail,
                 ent=self.ent, nll=self.nll, V=self.V, K=self.K, stride=self.stride, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path, full=True):
        z = np.load(path)
        r = cls(z["tokens"], z["lang"], int(z["V"]), int(z["K"]), int(z["stride"]), json.loads(str(z["meta"])))
        r.topi, r.toplp, r.tail, r.ent, r.nll = z["topi"], z["toplp"], z["tail"], z["ent"], z["nll"]
        fp = path[:-4] + "_full.npy"
        if full and os.path.exists(fp):
            r.open_full(fp)
        return r


# ---- a variant against the reference ----
FIELDS = ("arg", "hit", "kl", "kl_exact", "nll", "tie", "nonfinite", "done")


class Cmp:
    def __init__(self, ref):
        self.ref = ref
        N = ref.N
        self.arg = np.full(N, -1, np.int32)
        self.kl = np.full(N, np.nan)
        self.kl_exact = np.full(N, np.nan)
        self.nll = np.full(N, np.nan)
        self.hit = np.zeros(N, np.int8)        # the reference's top token has the variant's highest logit (ties count)
        self.tie = np.zeros(N, np.int8)        # the variant's highest logit is shared by two or more tokens
        self.nonfinite = np.zeros(N, np.int8)  # the variant has NaN / inf logits here (excluded from KL and NLL)
        self.done = np.zeros(N, bool)
        self._nxt = torch.from_numpy(ref.nxt)

    def add(self, n0, logits, normalized=False):
        """the variant's logits [T, V] (any float type) for positions n0 .. n0+T-1. normalized=True: the rows are
        log-probabilities already, possibly clipped from below (llama-perplexity's logits file): used as they are"""
        r = self.ref
        for c0 in range(0, logits.shape[0], BLOCK):
            lg = logits[c0:c0 + BLOCK].double()[:, :r.V]
            n = np.arange(n0 + c0, n0 + c0 + lg.shape[0])
            bad = ~torch.isfinite(lg).all(-1)
            if bad.any():
                lg = torch.nan_to_num(lg, nan=-1e30, posinf=1e30, neginf=-1e30)
            lq = lg if normalized else torch.log_softmax(lg, -1)
            mx = lg.max(-1, keepdim=True).values
            idx = torch.from_numpy(r.topi[n]).long()
            lp = torch.from_numpy(r.toplp[n]).double()
            mp = torch.from_numpy(r.tail[n])
            lqk = lq.gather(1, idx)
            kl = (lp.exp() * (lp - lqk)).sum(-1)
            if normalized:
                mq = 1.0 - lqk.exp().sum(-1)
            else:
                mq = lq.exp().scatter(1, idx, 0.0).sum(-1)
            kl = kl + torch.where(mp > 0, mp * (mp.clamp_min(1e-300).log() - mq.clamp_min(1e-12 if normalized else 1e-300).log()),
                                  torch.zeros_like(mp))
            t = self._nxt[n]
            nll = torch.where(t >= 0, -lq.gather(1, t.clamp_min(0)[:, None])[:, 0], torch.tensor(float("nan"), dtype=torch.float64))
            nanv = torch.tensor(float("nan"), dtype=torch.float64)
            self.arg[n] = lg.argmax(-1).numpy()
            self.tie[n] = ((lg == mx).sum(-1) > 1).numpy()
            self.hit[n] = (lg.gather(1, idx[:, :1]) == mx)[:, 0].numpy()
            self.nonfinite[n] = bad.numpy()
            self.kl[n] = torch.where(bad, nanv, kl).numpy()
            self.nll[n] = torch.where(bad, nanv, nll).numpy()
            ex = (n % r.stride) == r.stride - 1
            if r.full is not None and ex.any() and not normalized:  # clipped log-probabilities: no exact KL
                e = torch.from_numpy(ex)
                lr = torch.log_softmax(torch.from_numpy(np.ascontiguousarray(r.full[n[ex] // r.stride])).double(), -1)
                kle = (lr.exp() * (lr - lq[e])).sum(-1)
                self.kl_exact[n[ex]] = torch.where(bad[e], nanv, kle).numpy()
            self.done[n] = True

    def arrays(self):
        return {k: getattr(self, k) for k in FIELDS}

    def save(self, path):
        np.savez(path, **self.arrays())


def load_variant(model, variant):
    """all parts of a variant merged (later parts win where two cover the same position); None if there is none"""
    files = sorted(glob.glob(pos_path(model, variant, "*"))) + [f for f in [pos_path(model, variant)] if os.path.exists(f)]
    out = None
    for f in files:
        z = np.load(f)
        if out is None:
            out = {k: z[k].copy() for k in FIELDS}
            continue
        d = z["done"]
        for k in FIELDS:
            out[k][d] = z[k][d]
    return out


def variants_of(model):
    names = set()
    for f in glob.glob(pos_path(model, "*")):
        names.add(os.path.basename(f)[:-4].split("__")[1])
    return sorted(names)


# ---- statistics ----
def subsets(ref):
    t = np.tile(np.arange(ref.W), ref.S)
    lang = ref.lang.reshape(-1)
    return {"all": np.ones(ref.N, bool), "half2": (t >= ref.W // 2) & (t <= ref.W - 2), "en": lang == 0, "ko": lang == 1}


def mean_se(x, mask):
    """mean of x over mask with the naive and the block (cluster-robust) standard error"""
    idx = np.nonzero(mask & np.isfinite(x))[0]
    n = len(idx)
    if n == 0:
        return dict(n=0, mean=float("nan"), se=float("nan"), se_block=float("nan"))
    v = x[idx].astype(np.float64)
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    b = idx // BLOCK
    ub, inv = np.unique(b, return_inverse=True)
    B = len(ub)
    sums = np.bincount(inv, weights=v - m, minlength=B)
    seb = float(np.sqrt((sums ** 2).sum() * B / (B - 1)) / n) if B > 1 else float("nan")
    return dict(n=n, mean=m, se=se, se_block=seb)


def stats(ref, c, mask):
    m = mask & c["done"]
    ok = m & (c["nonfinite"] == 0)
    agree = (c["arg"] == ref.topi[:, 0]).astype(np.float64)
    a = mean_se(agree, m)
    k = mean_se(c["kl"], ok)
    h = mean_se(c["hit"].astype(np.float64), m)
    out = dict(positions=int(m.sum()), agree=a["mean"], agree_se=a["se"], agree_se_block=a["se_block"],
               agree_count=int(agree[m].sum()), agree_tol=h["mean"], agree_tol_se_block=h["se_block"], kl_mean=k["mean"], kl_se=k["se"], kl_se_block=k["se_block"],
               ties=int(c["tie"][m].sum()), nonfinite=int(c["nonfinite"][m].sum()))
    kv = c["kl"][ok]
    if len(kv):
        out.update(kl_median=float(np.median(kv)), kl_p99=float(np.percentile(kv, 99)), kl_max=float(kv.max()))
    e = ok & np.isfinite(c["kl_exact"])
    if e.any():
        ke = mean_se(c["kl_exact"], e)
        out.update(exact_positions=ke["n"], kl_exact_mean=ke["mean"], kl_exact_se=ke["se"], kl_exact_se_block=ke["se_block"],
                   kl_bucketed_same_positions=float(c["kl"][e].mean()))
    d = mean_se(c["nll"] - ref.nll, ok)
    out.update(dnll_mean=d["mean"], dnll_se_block=d["se_block"],
               ppl_ref=float(np.exp(np.nanmean(ref.nll[ok]))) if ok.any() else float("nan"))
    return out


def paired(ref, a, b, mask):
    """variant a minus variant b on the positions both have: KL difference, agreement difference, discordant counts"""
    m = mask & a["done"] & b["done"]
    ok = m & (a["nonfinite"] == 0) & (b["nonfinite"] == 0)
    top = ref.topi[:, 0]
    ea, eb = (a["arg"] == top).astype(np.float64), (b["arg"] == top).astype(np.float64)
    dk = mean_se(a["kl"] - b["kl"], ok)
    da = mean_se(ea - eb, m)
    dh = mean_se(a["hit"].astype(np.float64) - b["hit"], m)
    return dict(agree_tol_diff=dh["mean"], agree_tol_diff_se_block=dh["se_block"], positions=int(m.sum()), kl_diff=dk["mean"], kl_diff_se_block=dk["se_block"], agree_diff=da["mean"],
                agree_diff_se_block=da["se_block"], only_a_agrees=int(((ea == 1) & (eb == 0) & m).sum()),
                only_b_agrees=int(((ea == 0) & (eb == 1) & m).sum()),
                kl_ratio=float(np.nanmean(a["kl"][ok]) / np.nanmean(b["kl"][ok])) if ok.any() else float("nan"))


def summary(ref, c):
    return {name: stats(ref, c, mask) for name, mask in subsets(ref).items()}


def line(name, s):
    """one table row"""
    if not s["positions"]:
        return f"{name:28s} no positions"
    ex = f"  exact-KL {s['kl_exact_mean']:.5f}+-{s['kl_exact_se_block']:.5f} on {s['exact_positions']} (bucketed there {s['kl_bucketed_same_positions']:.5f})" \
        if "kl_exact_mean" in s else ""
    return (f"{name:28s} n={s['positions']:5d}  agree {100 * s['agree']:6.2f}% +-{100 * s['agree_se_block']:.2f}  "
            f"tol {100 * s['agree_tol']:6.2f}% +-{100 * s['agree_tol_se_block']:.2f}  "
            f"KL {s['kl_mean']:.5f} +-{s['kl_se_block']:.5f}  median {s.get('kl_median', float('nan')):.5f}  "
            f"p99 {s.get('kl_p99', float('nan')):.4f}  max {s.get('kl_max', float('nan')):.3f}  dNLL {s['dnll_mean']:+.5f}"
            f"  ties {s['ties']}" + (f"  nonfinite {s['nonfinite']}" if s["nonfinite"] else "") + ex)


def store_result(key, value, path=RESULTS):
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    res[key] = value
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ---- llama.cpp: the logits file llama-perplexity writes with --kl-divergence-base ----
def read_llama_logits(path):
    """header "_logits_", n_ctx, n_vocab, n_chunk (int32), the tokens (int32 [n_chunk * n_ctx]), then per chunk the
    log-probabilities of positions n_ctx/2 .. n_ctx-2 as uint16 rows [scale f32 | min f32 | n_vocab values (+ pad)]:
    log p = scale * value + min, clipped from below at (highest logit - 16). Returns (n_ctx, n_vocab, tokens
    [n_chunk, n_ctx], rows memory map [n_chunk, n_ctx - 1 - n_ctx/2, nv]) or raises if the size does not fit."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"_logits_":
            raise ValueError(f"{path}: magic {magic!r}")
        n_ctx, n_vocab, n_chunk = (int(x) for x in np.fromfile(f, np.int32, 3))
        tokens = np.fromfile(f, np.int32, n_ctx * n_chunk).reshape(n_chunk, n_ctx)
        off = f.tell()
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = n_ctx - 1 - n_ctx // 2
    want = off + n_chunk * rows * nv * 2
    if want != size:
        raise ValueError(f"{path}: n_ctx {n_ctx}, n_vocab {n_vocab}, n_chunk {n_chunk} -> expected {want} bytes, file has {size}")
    mm = np.memmap(path, np.uint16, "r", offset=off, shape=(n_chunk, rows, nv))
    return n_ctx, n_vocab, tokens, mm


def llama_rows_logp(rows, n_vocab):
    """uint16 rows [T, nv] -> log-probabilities [T, n_vocab] (float64 tensor)"""
    rows = np.ascontiguousarray(rows)
    hdr = rows[:, :4].copy().view(np.float32)  # scale, min
    v = torch.from_numpy(rows[:, 4:4 + n_vocab].astype(np.float64))
    return v * torch.from_numpy(hdr[:, 0:1].astype(np.float64)) + torch.from_numpy(hdr[:, 1:2].astype(np.float64))
