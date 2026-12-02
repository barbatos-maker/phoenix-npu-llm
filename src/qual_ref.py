# Quality evaluation, CPU side: the precise reference and the CPU variants of any HF causal LM the engine runs
# (official HF classes, trust_remote_code=False). See qual_lib.py for the method.
#
#   --variant ref32   the reference: bf16 weights as released, fp32 activations. The weights stay bf16 in memory
#                     (an fp32 copy of a 1.7B model does not fit this PC): every nn.Linear widens its weight to
#                     fp32 for the duration of one call (in row slices when it is large), embedding rows are widened
#                     after the lookup, the small tensors (norm weights, conv taps) are converted once.
#                     Writes results\qual_ref_<model>.npz and results\qual_ref_<model>_full.npy. Also scores "out16": the
#                     reference's own logits rounded to bf16 (what any engine that returns bf16 logits loses at least).
#   --variant bf16    plain PyTorch bf16 (model.to(bfloat16)), what the engine's tests compared against so far.
#   --variant res32   bf16 as above, but the residual stream is kept in fp32: every block's output (bf16) is added
#                     to an fp32 running sum, and the sum is rounded to bf16 only where it enters a norm. Emulates
#                     an engine that stores the residual in f32 instead of rounding it at every add.
#   --variant resbf   the opposite cut: everything in fp32 as in ref32, only the residual stream is rounded to bf16
#                     at each of the two adds per layer. Isolates the error of a bf16 residual stream.
#   --head32          with bf16 / res32: the LM head alone accumulates and returns fp32 logits from its bf16 input
#                     (variant name + "-head32"): what an engine gains by not rounding the logits to bf16.
# Variants write results\qual_pos_<model>__<variant>.npz (per position) and a summary into results\qual_results.json.
import argparse
import hashlib
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="folder name under models\\ or a path")
ap.add_argument("--variant", default="bf16", choices=["ref32", "bf16", "res32", "resbf"])
ap.add_argument("--windows", type=int, default=0, help="ref32: number of windows (0 = as many as the text gives)")
ap.add_argument("--win", type=int, default=512, help="ref32: tokens per window")
ap.add_argument("--topk", type=int, default=2048, help="ref32: tokens kept per position")
ap.add_argument("--stride", type=int, default=4, help="ref32: full logits for every stride-th position")
ap.add_argument("--text", default="", help="ref32: text file (default qual_text.txt next to this script)")
ap.add_argument("--head32", action="store_true")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--tag", default="")
ap.add_argument("--count", action="store_true", help="only tokenize the text and print the token and window counts")
args = ap.parse_args()
os.environ.setdefault("KMP_BLOCKTIME", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import qual_lib as ql  # noqa: E402

BF = torch.bfloat16
# the norms that read the residual stream, the final norm, and the module whose output is the first of a layer's two
# additions to the stream, by HF model type
STREAM = {"llama": (("input_layernorm", "post_attention_layernorm"), "norm", "self_attn"),
          "qwen3": (("input_layernorm", "post_attention_layernorm"), "norm", "self_attn"),
          "mistral": (("input_layernorm", "post_attention_layernorm"), "norm", "self_attn"),
          "lfm3": (("operator_norm", "ffn_norm"), "embedding_norm", "post_operator_norm")}


def log(*a):
    print(*a, flush=True)


def wide_linear(lin, rows=8192):
    """the linear computes in fp32 from its bf16 weight, widened for the call in slices of `rows` rows"""
    def fwd(x):
        x = x.float()
        W, b = lin.weight, None if lin.bias is None else lin.bias.float()
        if W.shape[0] <= rows:
            return F.linear(x, W.float(), b)
        out = x.new_empty(*x.shape[:-1], W.shape[0])
        for r0 in range(0, W.shape[0], rows):
            out[..., r0:r0 + rows] = F.linear(x, W[r0:r0 + rows].float(), None if b is None else b[r0:r0 + rows])
        return out

    lin.forward = fwd


def widen(model):
    """fp32 activations over bf16 weights: see the header"""
    n_lin = 0
    big = set()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            big.add(id(mod.weight))
            wide_linear(mod)
            n_lin += 1
        elif isinstance(mod, torch.nn.Embedding):
            big.add(id(mod.weight))
            mod.register_forward_hook(lambda m, a, out: out.float())
    n_small = 0
    for p in list(model.parameters()) + list(model.buffers()):
        if id(p) not in big and p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.float()
            n_small += p.numel()
    log(f"ref32: {n_lin} linears widen per call, {n_small} small values converted to fp32")


def _first(args, kwargs, fn):
    """apply fn to a module's first input (hidden_states), positional or by name"""
    if args:
        return (fn(args[0]),) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = fn(kwargs["hidden_states"])
    return args, kwargs


def hook_res32(model):
    """bf16 model, fp32 residual stream: the stream is widened where it enters the first layer (the embedding output
    is left bf16 so that masks and RoPE tables are built as in plain bf16), each layer's two `residual + block` adds
    then promote to fp32 by themselves, and the norms that read the stream get it rounded to bf16"""
    norms, final, _ = STREAM[model.config.model_type]
    base = model.model
    base.layers[0].register_forward_pre_hook(lambda m, a, k: _first(a, k, lambda x: x.float()), with_kwargs=True)
    for layer in base.layers:
        for nm in norms:
            getattr(layer, nm).register_forward_pre_hook(lambda m, a, k: _first(a, k, lambda x: x.to(BF)), with_kwargs=True)
    getattr(base, final).register_forward_pre_hook(lambda m, a, k: _first(a, k, lambda x: x.to(BF)), with_kwargs=True)
    seen = {}

    def check(m, a, out):
        seen["dtype"] = out.dtype

    base.layers[-1].register_forward_hook(check)
    return seen


def hook_resbf(model):
    """fp32 model (after widen), bf16 residual stream: with r the stream entering a layer and o the first block's
    output, the block's output is replaced by round(r + o) - r, so that the layer's own add gives round(r + o) (exact:
    both are bf16 values); the second add's result is rounded at the layer's output"""
    _, _, mix = STREAM[model.config.model_type]
    st = {"inexact": 0}

    def rnd(x):
        return x.to(BF).float()

    def pre(m, a, k):
        st["r"] = a[0] if a else k["hidden_states"]

    def mixed(m, a, out):
        o = out[0] if isinstance(out, tuple) else out
        r = st["r"]
        want = rnd(r + o)
        o2 = want - r
        st["inexact"] += int(((r + o2) != want).sum())
        return (o2,) + tuple(out[1:]) if isinstance(out, tuple) else o2

    for layer in model.model.layers:
        layer.register_forward_pre_hook(pre, with_kwargs=True)
        getattr(layer, mix).register_forward_hook(mixed)
        layer.register_forward_hook(lambda m, a, out: rnd(out))
    return st


try:
    ql.start_guard()
    torch.set_num_threads(args.threads)
    MODEL = ql.model_dir(args.model)
    name = os.path.basename(MODEL)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    RP = ql.ref_path(MODEL)
    if args.variant == "ref32" or args.count:
        tpath = args.text or ql.TEXT
        text = ql.load_text(tpath)
        w = ql.build_windows(tok, text, args.win, args.windows)
        tokens = w["tokens"]
        log(f"{name}: text {len(text)} characters -> {w['n_text_tokens']} tokens, BOS added: {w['add_bos']}; "
            f"{tokens.shape[0]} windows of {args.win}; Korean share of the window tokens {float(w['lang'].mean()):.3f}")
        if args.count:
            log("QUAL_REF_DONE")
            sys.exit(0)
    else:
        ref = ql.Ref.load(RP)
        tokens = ref.tokens
        log(f"{name}: reference {RP}: {ref.S} windows of {ref.W}, top {ref.K}, full logits every {ref.stride}")
    log(f"available physical memory at start: {ql.avail_gb():.2f} GB")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=BF, trust_remote_code=False).eval()
    V = model.config.vocab_size
    log(f"{type(model).__name__} loaded in {time.perf_counter() - t0:.1f}s, attention {model.config._attn_implementation}, "
        f"available {ql.avail_gb():.2f} GB")
    seen = st = None
    if args.variant in ("ref32", "resbf"):
        widen(model)
    if args.variant == "res32":
        seen = hook_res32(model)
    if args.variant == "resbf":
        st = hook_resbf(model)
    if args.head32:
        assert args.variant in ("bf16", "res32"), "--head32 goes with bf16 or res32"
        wide_linear(model.lm_head)
    S, W = tokens.shape
    if args.variant == "ref32":
        meta = dict(model=name, text=os.path.basename(tpath), text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    add_bos=w["add_bos"], made="qual_ref.py --variant ref32: bf16 weights, fp32 activations, HF class "
                    + type(model).__name__, torch=torch.__version__, date=time.strftime("%Y-%m-%d %H:%M"))
        ref = ql.Ref(tokens, w["lang"], V, args.topk, args.stride, meta)
        ref.open_full(RP[:-4] + "_full.npy", create=True)
        cmp = ql.Cmp(ref)   # "out16"
        variant = "out16"
    else:
        cmp = ql.Cmp(ref)
        variant = args.variant + ("-head32" if args.head32 else "")
    t0 = time.perf_counter()
    ROWS = 32  # positions per LM-head call: the logits of a whole window (0.3 GB in fp32) are never held at once
    with torch.inference_mode():
        for s in range(S):
            t1 = time.perf_counter()
            hs = model.model(input_ids=torch.from_numpy(tokens[s:s + 1].astype(np.int64)), use_cache=False).last_hidden_state[0]
            t2 = time.perf_counter()
            if seen is not None:
                assert seen["dtype"] == torch.float32, seen
            for c0 in range(0, W, ROWS):
                lg = model.lm_head(hs[c0:c0 + ROWS])
                if args.variant == "ref32":
                    assert lg.dtype == torch.float32, lg.dtype
                    ref.fill(s * W + c0, lg)
                    cmp.add(s * W + c0, lg.to(BF))
                else:
                    if args.variant in ("bf16", "res32"):
                        assert hs.dtype == BF and lg.dtype == (torch.float32 if args.head32 else BF), (hs.dtype, lg.dtype)
                    cmp.add(s * W + c0, lg)
                del lg
            log(f"  window {s}: layers {t2 - t1:.1f}s, LM head + scoring {time.perf_counter() - t2:.1f}s, available {ql.avail_gb():.2f} GB")
            del hs
    dt = time.perf_counter() - t0
    if args.variant == "ref32":
        ref.full.flush()
        ref.save(RP)
        m = np.isfinite(ref.nll)
        log(f"reference saved: {RP} ({os.path.getsize(RP) / 2**20:.0f} MiB), full logits "
            f"{os.path.getsize(RP[:-4] + '_full.npy') / 2**20:.0f} MiB; perplexity of the text {float(np.exp(ref.nll[m].mean())):.3f}, "
            f"mean entropy {float(ref.ent.mean()):.3f}, tail mass outside the top {ref.K}: mean {float(ref.tail.mean()):.2e} "
            f"max {float(ref.tail.max()):.2e}")
    if st is not None:
        log(f"resbf: stream adds not reproduced exactly by the hook: {st['inexact']} values")
    cmp.save(ql.pos_path(MODEL, variant, args.tag))
    sm = ql.summary(ref, cmp.arrays())
    for k, v in sm.items():
        log(ql.line(f"{name} {variant} [{k}]", v))
    ql.store_result(f"{name}|{variant}" + (f"|{args.tag}" if args.tag else ""),
                    dict(summary=sm, seconds=dt, windows=S, win=W, threads=args.threads, min_available_GB=round(ql.LOW[0], 2)))
    log(f"{S * W} positions in {dt:.0f}s; lowest available physical memory {ql.LOW[0]:.2f} GB")
    log("QUAL_REF_DONE")
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    log("QUAL_REF_FAILED")
    sys.exit(1)
