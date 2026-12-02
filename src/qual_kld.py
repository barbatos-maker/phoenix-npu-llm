# Quality evaluation, llama.cpp side: read a logits file written by `llama-perplexity -f qual_text.txt -c WIN
# --kl-divergence-base FILE` (any GGUF, any backend) and compare it with the precise reference of qual_ref.py on the
# positions llama-perplexity scores (WIN/2 .. WIN-2 of each window; subset "half2" in qual_lib.py). The file holds
# log-probabilities in 16 bits (steps of about 0.00024, clipped at 16 below the highest logit), which is fine for
# KLs of 1e-3 and more: the rounding is unbiased and adds noise of the order of 1e-4 per position.
# Windows whose tokens differ from the reference's (a tokenizer difference between HF and llama.cpp) are skipped.
#   --model NAME --file FILE --name VARIANT   (per-position file results\qual_pos_<model>__<VARIANT>.npz)
#   --model NAME --file FILE --peek           only check that llama.cpp's tokens are the HF tokenizer's windows
import argparse
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--file", required=True)
ap.add_argument("--name", default="")
ap.add_argument("--peek", action="store_true")
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import qual_lib as ql  # noqa: E402


def log(*a):
    print(*a, flush=True)


try:
    ql.start_guard()
    MODEL = ql.model_dir(args.model)
    name = os.path.basename(MODEL)
    n_ctx, n_vocab, tokens, mm = ql.read_llama_logits(args.file)
    log(f"{args.file}: n_ctx {n_ctx}, n_vocab {n_vocab}, {tokens.shape[0]} chunks, {mm.shape[1]} scored positions per chunk")
    if args.peek:
        from transformers import AutoTokenizer
        w = ql.build_windows(AutoTokenizer.from_pretrained(MODEL), ql.load_text(), n_ctx, tokens.shape[0])
        for c in range(min(tokens.shape[0], w["tokens"].shape[0])):
            log(f"PEEK {name} chunk {c}: llama.cpp starts {tokens[c, :4].tolist()}, HF window starts {w['tokens'][c, :4].tolist()} "
                f"(HF adds BOS: {w['add_bos']}); tokens 1.. that differ: {int((tokens[c, 1:] != w['tokens'][c, 1:]).sum())}")
        log("QUAL_KLD_DONE")
        sys.exit(0)
    assert args.name, "--name"
    ref = ql.Ref.load(ql.ref_path(MODEL))
    assert n_ctx == ref.W, f"the file's context {n_ctx} is not the reference's window {ref.W}"
    assert n_vocab == ref.V, f"vocabulary {n_vocab} vs the reference's {ref.V}"
    W, first = ref.W, ref.W // 2
    cmp = ql.Cmp(ref)
    t0 = time.perf_counter()
    used, skipped = [], []
    for w in range(min(tokens.shape[0], ref.S)):
        diff = int((tokens[w, 1:] != ref.tokens[w, 1:]).sum())
        if diff:
            skipped.append((w, diff))
            continue
        used.append(w)
        for c0 in range(0, mm.shape[1], ql.BLOCK):
            cmp.add(w * W + first + c0, ql.llama_rows_logp(mm[w, c0:c0 + ql.BLOCK], n_vocab), normalized=True)
    log(f"windows compared: {used}; skipped (tokens differ from the reference: window, count): {skipped}; "
        f"first tokens of window 0: file {tokens[0, :3].tolist()} reference {ref.tokens[0, :3].tolist()}")
    if used:
        cmp.save(ql.pos_path(MODEL, args.name))
        sm = ql.summary(ref, cmp.arrays())
        for k in ("half2", "en", "ko"):
            log(ql.line(f"{name} {args.name} [{k}]", sm[k]))
        ql.store_result(f"{name}|{args.name}", dict(summary=sm, file=os.path.basename(args.file), windows=used,
                                                    skipped=skipped, seconds=time.perf_counter() - t0))
    log("QUAL_KLD_DONE")
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    log("QUAL_KLD_FAILED")
    sys.exit(1)
