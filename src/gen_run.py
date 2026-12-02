# phoenix-npu-llm decode engine, command line tests and benchmarks. Any model gen_spec accepts; tuning knobs with
# --tune name=value (see gen_spec.TUNE_DOC,
# --knobs lists them). Tests:
#   --ref X.npz [--ref-prefill P]  logits vs a CPU reference (gen_ref.py), teacher-forced; with P the
#                                  first P positions go through the prefill and the engine continues
#   --gen                          generation speed and text for two prompts
#   --agree                        LFM3 only: 512-token agreement / KL vs the fp32-activation reference
#   --long X.npz                   long prompt (long_ref.py) through the prefill, then 64 engine steps
#   --speed N                      decode tokens/s over N steps after a short prompt
#   --spec-test N                  --tune batch=2 --tune shared_kv=1: the 2-token verify step (Engine.step_verify)
#                                  against batch-1 steps at positions 0..N (N >= 33 crosses the first KV block):
#                                  drafts all kept (even and odd start), all rejected, rejected then a batch-1 step;
#                                  then greedy generation with prompt-lookup drafts vs plain decoding on repeat /
#                                  edit / RAG / chat prompts (--spec-new tokens each): identical tokens, acceptance,
#                                  tokens/s
#   --qual [--qual-win A:B] [--qual-name X]
#                                  quality against the precise reference (qual_ref.py --variant ref32, see qual_lib.py):
#                                  every window's tokens teacher-forced through Engine.step from position 0, each
#                                  position compared with the reference (top token, KL, NLL of the next token)
#   --energy-decode N / --energy-prefill P:S [--energy-gap G] [--energy-ids F]
#                                  timed windows for gen_energy.py: N greedy steps
#                                  after the chat prompt, then P-token prompts back to back for S seconds; prints
#                                  ENERGY_WINDOW lines with wall-clock start / end (the hardware log's clock)
# Results: <PHOENIX_NPU_LLM_HOME>\results\gen_results.json under "<model>|<bf16|w8|w4>|<tag>".
import argparse
import json
import os
import sys
import threading
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lfm3-1.7b")
ap.add_argument("--w8", action="store_true")
ap.add_argument("--w4", action="store_true", help="4-bit weights (W4A16 g128; LM head uses int4 with exact top-64 host rescoring by default (--tune w4_lm=0 keeps it int8))")
ap.add_argument("--tmax", type=int, default=None, help="context positions the KV cache holds (default 4096; 2048 "
                "with --single-user). A compile-time size: each value is its own cached build")
ap.add_argument("--single-user", action="store_true", help="lean single-user preset: --tmax 2048 unless given "
                "(KV cache per sequence halves: Llama-3.2-1B -67 MB, Qwen3-1.7B -235 MB, Kanana-2-1.3B -268 MB)")
ap.add_argument("--no-pack-cache", action="store_true", help="pack the weights from the checkpoint, neither reading "
                "nor writing the packed-weight cache (as NPU_PACK_CACHE=0; NPU_W4_RECIPE picks int4 recipes)")
ap.add_argument("--tune", action="append", default=[], help="knob=value (lists comma-separated)")
ap.add_argument("--knobs", action="store_true")
ap.add_argument("--ref", default="")
ap.add_argument("--ref-prefill", type=int, default=0)
ap.add_argument("--ref-split", type=int, default=0, help="with --ref-prefill P: first K tokens, then 0..P-1 continued from K")
ap.add_argument("--long-split", type=int, default=0, help="with --long: first K prompt tokens, then the rest continued")
ap.add_argument("--ref2", default="", help="batch 2 (--tune batch=2): two gen_ref.py files through both sequences at "
                "once, teacher-forced after their prompts; also the batch-1 check of each for comparison")
ap.add_argument("--speed2", type=int, default=0, help="batch 2: decode tokens/s of both sequences over N steps, and "
                "the batch-1 program on the same engine")
ap.add_argument("--split-steps", type=int, default=0, help="with a split: the last J tokens before it go through decode "
                "steps one by one (the state a conversation leaves after generating)")
ap.add_argument("--refgen", default="", help="comma-separated gen_ref.py files: generate from their prompt, count tokens identical to the CPU")
ap.add_argument("--gen", action="store_true")
ap.add_argument("--new-tokens", type=int, default=32)
ap.add_argument("--agree", action="store_true")
ap.add_argument("--long", default="")
ap.add_argument("--speed", type=int, default=0)
ap.add_argument("--no-prefill", action="store_true")
ap.add_argument("--spec-test", type=int, default=0, help="shared_kv verify step vs batch-1 steps at positions 0..N "
                "(e.g. 66: crosses the first KV block of 16 or 32), then prompt-lookup generation vs plain decoding")
ap.add_argument("--spec-new", type=int, default=128, help="with --spec-test: new tokens per generation prompt")
ap.add_argument("--spec-tol", type=float, default=0.999, help="with --spec-test: minimum logit cosine similarity "
                "vs batch-1 reference that parity passes accept (default 0.999, matching --ref2; B1 vs B2 w2 slicing "
                "changes bf16 accumulation order)")
ap.add_argument("--spec-ngram", default="2:4", help="with --spec-test: MIN:MAX suffix lengths of the drafter")
ap.add_argument("--qual", action="store_true", help="windows of results\\qual_ref_<model>.npz through decode steps, vs the reference")
ap.add_argument("--qual-win", default="", help="A:B = windows A..B-1 only (several short runs instead of one long one)")
ap.add_argument("--qual-name", default="", help="variant name of the per-position file "
                "(default npu-bf16 / npu-w8 / npu-w4; an offline int4 recipe adds -<recipe>)")
ap.add_argument("--pack-hash", action="store_true", help="SHA-256 of the packed weight buffers (layers, LM head) and "
                "of the small tensors the prefill keeps: equal before and after a change to the packing code "
                "means the same bytes go to the NPU")
ap.add_argument("--tag", default="")
ap.add_argument("--energy-decode", type=int, default=0)
ap.add_argument("--energy-prefill", default="", help="P:S = P-token prompts back to back for S seconds")
ap.add_argument("--energy-gap", type=float, default=0, help="rest seconds between the decode and the prefill window")
ap.add_argument("--energy-ids", default="", help="JSON {decode: [...], prefill: [...]} (gen_energy.py), else built here")
ap.add_argument("--energy-threads", type=int, default=0, help="torch threads during the decode window (0 = unchanged)")
ap.add_argument("--omp-blocktime", default="0", help="KMP_BLOCKTIME (ms) of torch's Intel OpenMP workers: 0 (default) = sleep "
                "at once; the library default 200 = spin 200 ms after every parallel op, which kept 6 cores "
                "busy between tokens (+17 W, same speed); 'default' = leave unset")
args = ap.parse_args()
if args.tmax is None:
    args.tmax = 2048 if args.single_user else 4096
if args.omp_blocktime != "default":
    os.environ["KMP_BLOCKTIME"] = args.omp_blocktime  # read when torch loads libiomp5md.dll (below)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
OUT = os.path.join(ROOT, "results", "gen_results.json")


def log(*a):
    print(*a, flush=True)


import gen_spec as gs  # noqa: E402
import spec_draft as sd  # noqa: E402

if args.knobs:
    for k, v in gs.TUNE_DOC.items():
        log(f"{k:14s} {v}")
    sys.exit(0)

import gen_engine as ge  # noqa: E402

LOW = [99.0]


def _guard():  # other workloads share this PC: stop at once if free physical memory gets low
    while True:
        a = ge.avail_gb()
        LOW[0] = min(LOW[0], a)
        if a < 2.5:
            print(f"MEMORY GUARD: available {a:.2f} GB < 2.5 GB -> stopping", flush=True)
            os._exit(3)
        time.sleep(0.25)


threading.Thread(target=_guard, daemon=True).start()

import numpy as np  # noqa: E402
import torch  # noqa: E402

MODEL = args.model if os.path.isabs(args.model) else os.path.join(ROOT, "models", args.model)


def bf_rows(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16).float()


def kl_rows(lg, ref):
    return torch.nn.functional.kl_div(torch.log_softmax(lg.double(), -1), torch.log_softmax(ref.double(), -1),
                                      log_target=True, reduction="none").sum(-1)


def ref_check(eng, path, P, split=0):
    ref = np.load(path)
    toks = ref["tokens"].tolist()
    rl = bf_rows(ref["logits"])[:, :eng.spec.V]
    eng.reset()
    lgs, pos = [], []
    t0 = time.perf_counter()
    if P > 1 and split:  # conversation continuation: the first `split` tokens, then the prompt from there
        J = args.split_steps
        eng.feed(toks[:split - J])
        for t in range(split - J, split):
            eng.step(toks[t], t)
        lgs.append(eng.feed(toks[:P], start=split))
        pos.append(P - 1)
    elif P > 1:
        lgs.append(eng.feed(toks[:P]))
        pos.append(P - 1)
    for t in range(max(P, 0), len(toks)):
        lgs.append(eng.step(toks[t], t))
        pos.append(t)
    dt = time.perf_counter() - t0
    L = torch.stack(lgs)
    R = rl[pos]
    bad_npu, bad_cpu = int((~torch.isfinite(L)).sum()), int((~torch.isfinite(R)).sum())
    ok = torch.isfinite(L).all(0) & torch.isfinite(R).all(0)  # vocab entries finite on both sides
    L, R = L[:, ok], R[:, ok]
    cos = torch.nn.functional.cosine_similarity(L.double(), R.double(), dim=1)
    am = (L.argmax(-1) == R.argmax(-1)).double()
    kl = kl_rows(L, R)
    r = dict(positions=len(pos), first=pos[0], prefill=P, worst_cos=float(cos.min()), mean_cos=float(cos.mean()),
             argmax_agree=float(am.mean()), kl_mean=float(kl.mean()), kl_max=float(kl.max()), seconds=dt,
             nonfinite_npu=bad_npu, nonfinite_cpu=bad_cpu, vocab_compared=int(ok.sum()))
    if bad_npu or bad_cpu:
        log(f"  non-finite logits: NPU {bad_npu}, CPU {bad_cpu}; comparing {int(ok.sum())} vocab entries")
    r["split"] = split
    r["split_steps"] = args.split_steps if split else 0
    log(f"REF {os.path.basename(path)}{f' (prefill {P})' if P > 1 else ''}{f' (continued from {split})' if split else ''}: "
        f"{len(pos)} positions from {pos[0]}: argmax "
        f"{int(am.sum())}/{len(pos)}, logits cos worst {r['worst_cos']:.6f} mean {r['mean_cos']:.6f}, KL mean "
        f"{r['kl_mean']:.5f} max {r['kl_max']:.5f}")
    return r


PROMPTS = [("ko", "대한민국의 수도는 어디이고, 그 도시의 특징을 세 문장으로 설명해 주세요."),
           ("en", "Explain in three sentences why the sky is blue.")]


def penalize(lg, seen, pen=1.1):
    s = lg[seen]
    lg[seen] = torch.where(s > 0, s / pen, s * pen)
    return lg


def _check_finite(lg, where):
    """stop a generation or benchmark loop on NaN/Inf logits instead of taking argmax of garbage"""
    if not torch.isfinite(lg).all():
        nf = int((~torch.isfinite(lg)).sum().item())
        log(f"non-finite logits at {where} ({nf} non-finite values)")
        raise RuntimeError(f"non-finite logits at {where} ({nf} non-finite)")


def generate(eng, ids, n, eos, check=True):
    eng.reset()
    t0 = time.perf_counter()
    lg = eng.feed(ids, prefill=not args.no_prefill)
    t1 = time.perf_counter()
    seq, new = list(ids), []
    for i in range(n):
        if check:  # --refgen passes check=False: a diagnostic run compares whatever the NPU gives
            _check_finite(lg, f"generate pos {len(seq) - 1}")
        lg = penalize(lg, torch.tensor(seq))
        nxt = int(lg.argmax())
        new.append(nxt)
        seq.append(nxt)
        if nxt in eos or i == n - 1:
            break
        lg = eng.step(nxt, len(seq) - 1)
    return new, t1 - t0, time.perf_counter() - t1


def _has_p(p):
    """'file.npz:33' gives the prompt length (for a reference without n_prompt); a drive letter's colon does not count"""
    tail = p.rsplit(":", 1)
    return len(tail) == 2 and tail[1].isdigit()


def _path(p):
    return p.rsplit(":", 1)[0] if _has_p(p) else p


def ref2_check(eng, paths):
    """both sequences at once: prompts (all but the last token) through the prefill into each sequence's state, then
    batched steps teacher-forced to the end of each reference (a finished one repeats its last position)"""
    refs = [np.load(_path(p)) for p in paths]
    toks = [r["tokens"].tolist() for r in refs]
    P = [int(p.rsplit(":", 1)[1]) if _has_p(p) else int(r["n_prompt"]) for p, r in zip(paths, refs)]
    rl = [bf_rows(r["logits"])[:, :eng.spec.V] for r in refs]
    for q in range(2):
        eng.reset(q)
        eng.feed(toks[q][:P[q]], q=q, last=False)
    n = max(len(toks[q]) - P[q] + 1 for q in range(2))
    lgs, pos = [[], []], [[], []]
    t0 = time.perf_counter()
    for i in range(n):
        tq = [min(P[q] - 1 + i, len(toks[q]) - 1) for q in range(2)]
        lg = eng.step2([toks[q][tq[q]] for q in range(2)], tq)
        for q in range(2):
            if P[q] - 1 + i < len(toks[q]):
                lgs[q].append(lg[q])
                pos[q].append(P[q] - 1 + i)
    dt = time.perf_counter() - t0
    out = {}
    for q in range(2):
        L, R = torch.stack(lgs[q]), rl[q][pos[q]]
        ok = torch.isfinite(L).all(0) & torch.isfinite(R).all(0)
        L, R = L[:, ok], R[:, ok]
        cos = torch.nn.functional.cosine_similarity(L.double(), R.double(), dim=1)
        am = (L.argmax(-1) == R.argmax(-1)).double()
        kl = kl_rows(L, R)
        out[f"seq{q}:" + os.path.basename(_path(paths[q]))] = dict(positions=len(pos[q]), first=pos[q][0], argmax_agree=float(am.mean()),
                                               worst_cos=float(cos.min()), mean_cos=float(cos.mean()),
                                               kl_mean=float(kl.mean()), kl_max=float(kl.max()))
        log(f"REF2 seq {q} {os.path.basename(_path(paths[q]))} (prefill {P[q]}): {len(pos[q])} positions from {pos[q][0]}: argmax "
            f"{int(am.sum())}/{len(pos[q])}, logits cos worst {float(cos.min()):.6f} mean {float(cos.mean()):.6f}, "
            f"KL mean {float(kl.mean()):.5f} max {float(kl.max()):.5f}")
    out["steps"], out["seconds"] = n, dt
    return out


SPEC_PARA = ("The river town grew up around a wooden bridge that carried farmers and their carts to the market on "
             "the far bank. Every spring the water rose, and every spring the bridge was repaired with timber from "
             "the hills. In 1890 the town council voted to replace it with a stone bridge of three arches, which "
             "still stands today and carries the main road over the river.")
SPEC_CODE = ("def moving_average(values, window):\n"
             "    out = []\n"
             "    total = 0.0\n"
             "    for i, v in enumerate(values):\n"
             "        total += v\n"
             "        if i >= window:\n"
             "            total -= values[i - window]\n"
             "        if i >= window - 1:\n"
             "            out.append(total / window)\n"
             "    return out\n")
SPEC_PROMPTS = [
    ("repeat", "Repeat the following paragraph exactly, word for word:\n\n" + SPEC_PARA),
    ("edit", "Add type hints and a short docstring to this Python function. Keep everything else unchanged and "
             "print the whole function:\n\n" + SPEC_CODE),
    ("rag", "Answer the question using only the context, quoting it where you can.\n\nContext: " + SPEC_PARA +
            "\n\nQuestion: When did the council vote to build the stone bridge, and how many arches does it have?"),
    ("chat", "Explain in three sentences why the sky is blue."),
]


def _lg_cmp(a, b, lm_topk=0):
    """Compare verify logits `a` against reference `b`.
    Returns (cosine, gated_max_diff, full_max_diff, bit_identical, same_argmax).
    Cosine is computed over all finite entries (matching ref2_check). When lm_topk > 0 (W4 LM head with top-K host
    rescoring), gated_max_diff reports max |diff| on tokens rescored in both runs."""
    ok = torch.isfinite(a) & torch.isfinite(b)
    if bool(ok.any()):
        af, bf = a[ok].double(), b[ok].double()
        full_d = float((af - bf).abs().max())
        na, nb = float(af.norm()), float(bf.norm())
        cos = float((af * bf).sum() / (na * nb)) if na > 0 and nb > 0 else (1.0 if na == nb else 0.0)
    else:
        full_d, cos = float("inf"), 0.0
    if lm_topk > 0 and a.numel() > lm_topk:
        ia = set(torch.topk(a, lm_topk, sorted=False).indices.tolist())
        ib = set(torch.topk(b, lm_topk, sorted=False).indices.tolist())
        both = sorted(ia & ib)
        if both:
            idx = torch.tensor(both, dtype=torch.long)
            okb = torch.isfinite(a[idx]) & torch.isfinite(b[idx])
            d = float((a[idx][okb] - b[idx][okb]).abs().max()) if bool(okb.any()) else float("inf")
        else:
            d = full_d
    else:
        d = full_d
    return cos, d, full_d, bool(torch.equal(a, b)), int(a.argmax()) == int(b.argmax())


def spec_parity(eng, toks, N):
    """step_verify vs batch-1 steps on one token sequence, teacher-forced, positions 0..N. ref[t]: the batch-1 logits
    after toks[t] at t. Passes (each from a reset state):
      keep_even  verify (t, t + 1) for t = 0, 2, 4, ..: both rows against ref (drafts all correct)
      keep_odd   step at 0, then verify (t, t + 1) for t = 1, 3, ..: covers t = BP - 1 -> BP (block boundary)
      reject     verify (toks[t], wrong draft) at every t: row 0 against ref[t] (each step overwrites the slot the
                 last rejected draft wrote)
      mixed      verify with a wrong draft at even t, batch-1 step at odd t (the batch-1 program overwrites it)"""
    V = eng.spec.V
    eng.reset()
    ref = [eng.step(toks[t], t) for t in range(N + 1)]
    wrong = lambda t: (toks[t + 1] + 1) % V  # noqa: E731  (never the right token)
    out = {}

    def run(name, plan):
        eng.reset()
        rows = []  # (position, logits)
        for kind, t in plan:
            if kind == "step":
                rows.append((t, eng.step(toks[t], t)))
            elif kind == "keep":
                lg0, lg1 = eng.step_verify(toks[t], toks[t + 1], t)
                rows += [(t, lg0), (t + 1, lg1)]
            else:  # reject
                lg0, _ = eng.step_verify(toks[t], wrong(t), t)
                rows.append((t, lg0))
        lm_topk = eng.lm_topk
        min_cos, min_cos_t, worst, worst_t, full_worst, same, agree = 1.0, -1, 0.0, -1, 0.0, 0, 0
        for t, lg in rows:
            cos, d, fd, bit, am = _lg_cmp(lg, ref[t], lm_topk=lm_topk)
            same += bit
            agree += am
            if cos < min_cos or min_cos_t < 0:
                min_cos, min_cos_t = cos, t
            if d > worst or worst_t < 0:
                worst, worst_t = d, t
            if fd > full_worst:
                full_worst = fd
        ok = min_cos >= args.spec_tol
        r = dict(positions=len(rows), bit_identical=same, argmax_agree=agree, min_cos=min_cos, min_cos_at=min_cos_t,
                 max_abs_diff=worst, full_vocab_max_diff=full_worst, worst_at=worst_t, ok=ok)
        out[name] = r
        fv = f" (full-vocab {full_worst:.4g})" if lm_topk else ""
        log(f"SPEC parity {name}: {len(rows)} positions, min_cos {min_cos:.6f} at t={min_cos_t}, "
            f"argmax {agree}/{len(rows)}, max |diff| {worst:.4g}{fv} -> {'OK' if ok else 'FAIL'}")

    run("keep_even", [("keep", t) for t in range(0, N, 2)])
    run("keep_odd", [("step", 0)] + [("keep", t) for t in range(1, N, 2)])
    run("reject", [("reject", t) for t in range(N)])
    run("mixed", [("reject" if t % 2 == 0 else "step", t) for t in range(N)])
    BP = eng.PL.BP
    out["block_positions"] = BP
    out["crosses_block"] = N >= BP + 1
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    eng.reset()
    return out


def spec_gen(eng, tok, eos):
    """greedy generation (no penalties) per SPEC_PROMPTS: plain batch-1 steps, then prompt-lookup drafts with verify
    steps; same prompt, same number of tokens"""
    mn, mx = (int(x) for x in args.spec_ngram.split(":"))
    pick = lambda lg: int(lg.argmax())  # noqa: E731
    res = {}
    for name, text in SPEC_PROMPTS:
        if getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True, return_dict=True,
                                          return_tensors="pt")["input_ids"][0].tolist()
        else:
            ids = tok(text)["input_ids"]
        n = min(args.spec_new, eng.tmax - len(ids) - 2)
        eng.reset()
        lg = eng.feed(ids)
        t0 = time.perf_counter()
        plain, t = [], len(ids)
        while True:
            _check_finite(lg, f"spec plain pos {t - 1}")
            x = pick(lg)
            plain.append(x)
            if x in eos or len(plain) >= n:
                break
            lg = eng.step(x, t)
            t += 1
        tp = time.perf_counter() - t0
        eng.reset()
        lg = eng.feed(ids)
        st = {}
        t0 = time.perf_counter()
        sp = sd.spec_generate(eng.step, eng.step_verify, lg, len(ids), n, pick, sd.PromptLookup(ids, mx, mn), eos=eos,
                              tmax=eng.tmax, stats=st)
        ts = time.perf_counter() - t0
        same = next((i for i, (a, b) in enumerate(zip(plain, sp)) if a != b), min(len(plain), len(sp)))
        runs = st["steps"] + st["verifies"]
        g = dict(prompt_tokens=len(ids), plain_tokens=len(plain), spec_tokens=len(sp), identical_prefix=same,
                 identical=plain == sp, steps=st["steps"], verifies=st["verifies"], accepted=st["accepted"],
                 accept_rate=st["accepted"] / st["verifies"] if st["verifies"] else None,
                 tokens_per_run=len(sp) / runs if runs else None,
                 plain_tps=max(1, len(plain) - 1) / tp, spec_tps=max(1, len(sp) - 1) / ts)
        g["speedup"] = g["spec_tps"] / g["plain_tps"]
        res[name] = g
        log(f"SPEC gen {name}: prompt {len(ids)}, {len(sp)} tokens, identical {same}/{len(plain)}; {st['verifies']} "
            f"verifies ({st['accepted']} kept, {100 * (g['accept_rate'] or 0):.1f}%) + {st['steps']} plain steps; "
            f"plain {g['plain_tps']:.2f} tok/s, spec {g['spec_tps']:.2f} tok/s ({g['speedup']:.3f}x)")
    tot_p = sum(g["plain_tokens"] for g in res.values())
    res["all_identical"] = all(g["identical"] for g in res.values() if isinstance(g, dict))
    log(f"SPEC gen: {tot_p} tokens over {len(SPEC_PROMPTS)} prompts, all identical: {res['all_identical']}")
    return res


def energy_ids(tok):
    if args.energy_ids:
        return json.load(open(args.energy_ids, encoding="utf-8"))
    text = PROMPTS[1][1]
    if getattr(tok, "chat_template", None):
        dec = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False,
                                      tokenize=True, return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
    else:
        dec = tok(text)["input_ids"]
    sents = json.load(open(os.path.join(DATA, "sample_sentences.json"), encoding="utf-8"))
    return dict(decode=dec, prefill=tok(" ".join(s.split(": ", 2)[-1] for s in sents))["input_ids"])


def energy_window(kind, t0, t1, **kw):
    log(f"ENERGY_WINDOW kind={kind} start={t0:.3f} end={t1:.3f} " + " ".join(f"{k}={v}" for k, v in kw.items()))
    return dict(kind=kind, start=t0, end=t1, **kw)


def energy_windows(eng, tok):
    """decode: plain greedy (no penalty, end tokens ignored) so every backend does the same work per token"""
    ids = energy_ids(tok)
    out = []
    if args.energy_decode:
        N, dec = args.energy_decode, ids["decode"]
        assert len(dec) + N <= eng.tmax
        nt0 = torch.get_num_threads()
        if args.energy_threads:
            torch.set_num_threads(args.energy_threads)
        eng.reset()
        lg = eng.feed(dec)  # warm-up
        for i in range(8):
            _check_finite(lg, f"energy decode warm-up pos {len(dec) + i - 1}")
            lg = eng.step(int(lg.argmax()), len(dec) + i)
        eng.reset()
        lg = eng.feed(dec)
        t = len(dec)
        t0, p0 = time.time(), time.perf_counter()
        for i in range(N):
            _check_finite(lg, f"energy decode pos {t + i - 1}")
            lg = eng.step(int(lg.argmax()), t + i)
        dt = time.perf_counter() - p0
        out.append(energy_window("decode", t0, time.time(), tokens=N, seconds=round(dt, 3), tps=round(N / dt, 3),
                                 prompt_tokens=t, threads=torch.get_num_threads(),
                                 blocktime=os.environ.get("KMP_BLOCKTIME", "default")))
        torch.set_num_threads(nt0)
    if args.energy_decode and args.energy_prefill and args.energy_gap:
        t0 = time.time()
        time.sleep(args.energy_gap)
        out.append(energy_window("idle", t0, time.time()))
    if args.energy_prefill:
        P, S = args.energy_prefill.split(":")
        P, S = int(P), float(S)
        pre = ids["prefill"][:P]
        assert len(pre) == P, f"only {len(pre)} prefill tokens"
        eng.reset()
        eng.feed(pre)  # warm-up
        n = 0
        t0, p0 = time.time(), time.perf_counter()
        while time.perf_counter() - p0 < S:
            eng.reset()
            eng.feed(pre)
            n += 1
        dt = time.perf_counter() - p0
        out.append(energy_window("prefill", t0, time.time(), tokens=n * P, reps=n, seconds=round(dt, 3),
                                 tps=round(n * P / dt, 3), threads=torch.get_num_threads(),
                                 blocktime=os.environ.get("KMP_BLOCKTIME", "default")))
    return out


try:
    tune = gs.Tune.parse(args.tune, tmax=args.tmax, w8=int(args.w8 or args.w4), w4=int(args.w4))
    FMT = "w4" if tune.w4 else ("w8" if tune.w8 else "bf16")  # active weight format (after --tune overrides)
    log(f"available physical memory at start: {ge.avail_gb():.2f} GB; tune {json.dumps(tune.as_dict())}")
    eng = ge.Engine(MODEL, tune, log, pack_cache=False if args.no_pack_cache else None)
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    r = dict(tune=tune.as_dict(), plan=eng.PL.summary(), model=eng.spec.describe(), build_fp=eng.fp,
             pack=eng.pack)  # the int4 recipe the weights came from (an offline packer's cache file, or rtn_v1)
    if eng.B == 2:  # the batch-1 program also runs (single-sequence steps, warm-up)
        r["build_fp_b1"] = eng.fp1
    if args.pack_hash:
        import hashlib
        hs = {n: hashlib.sha256(t.data.view(np.uint8)).hexdigest()[:20]
              for n, t in (("WA", eng.wab[0]), ("WB", eng.wab[1]), ("LM", eng.lm))}
        h = hashlib.sha256()
        for i in sorted(eng.small):
            for k in sorted(eng.small[i]):
                h.update(f"{i}.{k}".encode())
                h.update(eng.small[i][k].contiguous().view(torch.int16).numpy().tobytes())
        h.update(eng.final_norm.contiguous().view(torch.int16).numpy().tobytes())
        hs["small"] = h.hexdigest()[:20]
        r["pack_hash"] = hs
        log(f"PACK_HASH {os.path.basename(MODEL)} {FMT}: " + " ".join(f"{k} {v}" for k, v in hs.items()))
    if args.ref:
        r["ref"] = ref_check(eng, args.ref, 0)
        if args.ref_prefill:  # -1: the reference's whole prompt through the prefill
            P = int(np.load(args.ref)["n_prompt"]) if args.ref_prefill < 0 else args.ref_prefill
            r["ref_prefill"] = ref_check(eng, args.ref, P)
            if args.ref_split:
                r["ref_split"] = ref_check(eng, args.ref, P, args.ref_split)
    tok = None
    if args.gen or args.agree or args.speed or args.refgen or args.energy_decode or args.energy_prefill or args.spec_test:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
    if args.refgen:
        e = eng.spec.cfg.get("eos_token_id")
        eos = set(e) if isinstance(e, list) else {e}
        gcp = os.path.join(MODEL, "generation_config.json")
        if os.path.exists(gcp):
            g_ = json.load(open(gcp)).get("eos_token_id")
            eos |= set(g_) if isinstance(g_, list) else {g_}
        r["refgen"] = {}
        for path in args.refgen.split(","):
            ref = np.load(path)
            toks, P = ref["tokens"].tolist(), int(ref["n_prompt"])
            target = toks[P:]
            generate(eng, toks[:P], 4, eos, check=False)  # warm-up
            new, tp, tg = generate(eng, toks[:P], len(target), eos, check=False)
            same = next((i for i, (x, y) in enumerate(zip(new, target)) if x != y), min(len(new), len(target)))
            g = dict(prompt_tokens=P, new_tokens=len(new), cpu_tokens=len(target), identical_prefix=same,
                     prompt_s=tp, decode_tps=max(1, len(new) - 1) / tg, text=tok.decode(new, skip_special_tokens=True),
                     cpu_text=tok.decode(target, skip_special_tokens=True))
            r["refgen"][os.path.basename(path)] = g
            log(f"REFGEN {os.path.basename(path)}: {same}/{len(target)} tokens identical to the CPU, decode "
                f"{g['decode_tps']:.2f} tokens/s | NPU {g['text'][:60]!r} | CPU {g['cpu_text'][:60]!r}")
    if args.gen or args.agree or args.speed:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
    if args.gen:
        eos = {eng.spec.cfg.get("eos_token_id")} if isinstance(eng.spec.cfg.get("eos_token_id"), int) else set(eng.spec.cfg.get("eos_token_id") or [])
        r["gen"] = {}
        for lang, text in PROMPTS:
            if getattr(tok, "chat_template", None):
                ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                              enable_thinking=False, tokenize=True, return_dict=True,
                                              return_tensors="pt")["input_ids"][0].tolist()
            else:
                ids = tok(text)["input_ids"]
            generate(eng, ids, 4, eos)
            eng.t_insts.clear()
            new, tp, tg = generate(eng, ids, args.new_tokens, eos)
            steps = max(1, len(new) - 1)
            g = dict(prompt_tokens=len(ids), new_tokens=len(new), prompt_s=tp, decode_tps=steps / tg,
                     insts_ms=1e3 * float(np.median(eng.t_insts)) if eng.t_insts else None, ids=new,
                     text=tok.decode(new, skip_special_tokens=True))
            r["gen"][lang] = g
            log(f"[{lang}] prompt {len(ids)} tokens in {tp:.2f}s, {len(new)} new: decode {g['decode_tps']:.2f} tokens/s"
                f" | {g['text'][:70]!r}")
    if args.speed:
        ids = tok("The quick brown fox jumps over the lazy dog.")["input_ids"]
        eng.reset()
        lg = eng.feed(ids, prefill=not args.no_prefill)
        t0 = time.perf_counter()
        t = len(ids)
        for i in range(args.speed):
            _check_finite(lg, f"speed pos {t + i - 1}")
            lg = eng.step(int(lg.argmax()), t + i)
        dt = time.perf_counter() - t0
        r["speed"] = dict(steps=args.speed, tokens_per_s=args.speed / dt, ms_per_token=1e3 * dt / args.speed)
        log(f"SPEED {args.speed} steps: {args.speed / dt:.2f} tokens/s ({1e3 * dt / args.speed:.1f} ms/token)")
    if args.energy_decode or args.energy_prefill:
        r["energy"] = energy_windows(eng, tok)
    if args.spec_test:
        if not eng.shared_kv:
            raise ValueError("--spec-test needs the verify program: --tune batch=2 --tune shared_kv=1")
        N = args.spec_test
        assert N + 2 <= eng.tmax, (N, eng.tmax)
        base = tok(SPEC_PARA)["input_ids"]
        toks = (base * (N // max(1, len(base)) + 2))[:N + 2]
        e = eng.spec.cfg.get("eos_token_id")
        eos = set(e) if isinstance(e, list) else ({e} if e is not None else set())
        r["spec_parity"] = spec_parity(eng, toks, N)
        r["spec_gen"] = spec_gen(eng, tok, eos)
    if (args.ref2 or args.speed2) and eng.shared_kv:
        raise ValueError("--ref2 and --speed2 require independent KV caches (cannot be used with shared_kv=1)")
    if args.ref2:
        paths = args.ref2.split(",")
        r["ref2_batch1"] = {os.path.basename(_path(pth)): ref_check(eng, _path(pth), int(pth.rsplit(":", 1)[1]) if _has_p(pth)
                                                                    else int(np.load(_path(pth))["n_prompt"])) for pth in paths}
        r["ref2"] = ref2_check(eng, paths)
    if args.speed2:
        from transformers import AutoTokenizer
        tok = tok or AutoTokenizer.from_pretrained(MODEL)
        idss = [tok("The quick brown fox jumps over the lazy dog.")["input_ids"],
                tok("Explain in three sentences why the sky is blue.")["input_ids"]]
        N = args.speed2
        eng.reset(0)
        lg = eng.feed(idss[0])
        t = len(idss[0])
        t0 = time.perf_counter()
        for i in range(N):
            _check_finite(lg, f"speed2 batch 1 pos {t + i - 1}")
            lg = eng.step(int(lg.argmax()), t + i)
        tps1 = N / (time.perf_counter() - t0)
        for q in range(2):
            eng.reset(q)
            eng.feed(idss[q], q=q, last=False)
        ts = [len(idss[q]) - 1 for q in range(2)]
        lgs = eng.step2([idss[q][-1] for q in range(2)], ts)
        t0 = time.perf_counter()
        for i in range(N):
            for q in range(2):
                _check_finite(lgs[q], f"speed2 batch 2 seq {q} pos {ts[q]}")
            ts = [x + 1 for x in ts]
            lgs = eng.step2([int(lgs[q].argmax()) for q in range(2)], ts)
        dt = time.perf_counter() - t0
        r["speed2"] = dict(steps=N, batch1_tps=tps1, batch2_step_tps=N / dt, batch2_total_tps=2 * N / dt)
        log(f"SPEED2 {N} steps: batch 1 {tps1:.2f} tokens/s; batch 2 {N / dt:.2f} steps/s = {2 * N / dt:.2f} tokens/s "
            f"in total ({2 * N / dt / tps1:.2f}x)")
    if args.qual:
        import qual_lib as ql
        qref = ql.Ref.load(ql.ref_path(MODEL))
        W = qref.W
        assert qref.V == eng.spec.V and W <= eng.tmax, (qref.V, eng.spec.V, W, eng.tmax)
        wa, wb = (int(x) for x in args.qual_win.split(":")) if args.qual_win else (0, qref.S)
        wb = min(wb, qref.S)
        cmp = ql.Cmp(qref)
        rec = eng.pack["recipe"]  # an offline int4 recipe gets its own per-position file name
        variant = args.qual_name or (f"npu-{FMT}" + (f"-{rec}" if rec != ge.PACK_RECIPE_ONLINE else ""))
        t_steps = 0.0
        for s in range(wa, wb):
            eng.reset()
            buf, tw = [], 0.0
            for t in range(W):
                t0 = time.perf_counter()
                buf.append(eng.step(int(qref.tokens[s, t]), t))
                tw += time.perf_counter() - t0
                if len(buf) == 8 or t == W - 1:  # scored in small groups: memory is tight next to the engine
                    cmp.add(s * W + t + 1 - len(buf), torch.stack(buf))
                    buf = []
            t_steps += tw
            ws = ql.stats(qref, cmp.arrays(), np.arange(qref.N) // W == s)
            log(f"QUAL window {s}: {W} steps in {tw:.1f}s ({W / tw:.2f} steps/s), agree {100 * ws['agree']:.2f}%, "
                f"KL {ws['kl_mean']:.5f}, available {ge.avail_gb():.2f} GB")
        part = (args.tag + "-" if args.tag else "") + f"w{wa}-{wb}"
        cmp.save(ql.pos_path(MODEL, variant, part))
        sm = ql.summary(qref, cmp.arrays())
        for k, v in sm.items():
            log(ql.line(f"QUAL {variant} windows {wa}..{wb - 1} [{k}]", v))
        r["qual"] = dict(reference=os.path.basename(ql.ref_path(MODEL)), reference_meta=qref.meta, variant=variant,
                         windows=[wa, wb], win=W, positions=(wb - wa) * W, seconds=t_steps,
                         steps_per_s=(wb - wa) * W / t_steps, per_position=os.path.basename(ql.pos_path(MODEL, variant, part)),
                         summary=sm)
    if args.agree:
        assert eng.spec.arch == "lfm3", "the 512-token references exist for LFM3 only"
        sents = json.load(open(os.path.join(DATA, "sample_sentences.json"), encoding="utf-8"))
        body = " ".join(s.split(": ", 2)[-1] for s in sents)
        ids = tok(body, return_tensors="pt")["input_ids"][0, :512].tolist()
        am32 = np.array(json.load(open(os.path.join(ROOT, "results", "lfm3_ref32.json")))["argmax"][:512])
        l32 = torch.from_numpy(np.load(os.path.join(ROOT, "results", "lfm3_ref32_last64_logits.npy"))).double()
        eng.reset()
        t0 = time.perf_counter()
        lgs, am = [], []
        if args.no_prefill:
            for t, tk in enumerate(ids):
                lg = eng.step(tk, t)
                am.append(int(lg.argmax()))
                if t >= 448:
                    lgs.append(lg.clone())
            agree = float((np.array(am) == am32).mean())
        else:
            lg = eng.feed(ids[:449])
            lgs, am = [lg.clone()], [int(lg.argmax())]
            for t in range(449, 512):
                lg = eng.step(ids[t], t)
                lgs.append(lg.clone())
                am.append(int(lg.argmax()))
            agree = float((np.array(am) == am32[448:]).mean())
        kl = kl_rows(torch.stack(lgs), l32)
        r["agree512"] = dict(next_token_agree=agree, positions="all 512" if args.no_prefill else "last 64",
                             kl_mean=float(kl.mean()), kl_max=float(kl.max()), seconds=time.perf_counter() - t0)
        log(f"AGREE ({r['agree512']['positions']}): agreement vs ref32 {agree:.4f}, last-64 KL mean {float(kl.mean()):.5f}"
            f" max {float(kl.max()):.5f}")
    if args.long:
        ref = np.load(args.long)
        ids = ref["tokens"].tolist()
        P = int(ref["n_prompt"])
        rl = bf_rows(ref["logits"])[:, :eng.spec.V]
        eng.reset()
        t0 = time.perf_counter()
        if args.long_split:  # the first part, then the rest of the prompt continued from there
            J = args.split_steps
            eng.feed(ids[:args.long_split - J])
            for t in range(args.long_split - J, args.long_split):
                eng.step(ids[t], t)
            t_split = time.perf_counter() - t0
            t0 = time.perf_counter()
            lgs = [eng.feed(ids[:P], start=args.long_split)]
        else:
            lgs = [eng.feed(ids[:P])]
        tp = time.perf_counter() - t0
        t1 = time.perf_counter()
        for t in range(P, len(ids)):
            lgs.append(eng.step(ids[t], t))
        td = time.perf_counter() - t1
        L = torch.stack(lgs)[:rl.shape[0]]
        kl = kl_rows(L, rl)
        am = (L.argmax(-1) == rl.argmax(-1)).double()
        r["long"] = dict(prompt_tokens=P, prompt_s=tp, prefill=eng.pre.last, decode_tps=(len(ids) - P) / td,
                         argmax_agree=float(am.mean()), kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                         split=args.long_split, first_part_s=t_split if args.long_split else None)
        log(f"LONG {P}-token prompt in {tp:.1f}s, then {len(ids) - P} steps ({r['long']['decode_tps']:.2f} tokens/s): "
            f"argmax agreement {float(am.mean()):.4f}, KL mean {float(kl.mean()):.5f} max {float(kl.max()):.5f}")
    r["min_available_GB"] = round(LOW[0], 2)
    key = f"{os.path.basename(MODEL)}|{FMT}" + (f"|{args.tag}" if args.tag else "")
    if args.qual and args.qual_win:  # one entry per part of a split quality run
        key += ("" if args.tag else "|") + f"-w{wa}-{wb}"
    if eng.pre is not None:
        r["prefill_fp"] = eng.pre.fp
    res[key] = r
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log(f"lowest available physical memory: {LOW[0]:.2f} GB")
    log("GEN_RUN_DONE")
except ge.NPUFault as e:  # the NPU run did not complete: stop without touching the device again
    traceback.print_exc()
    log(f"NPU FAULT: {e}")
    log("GEN_RUN_FAILED")
    # os._exit, not sys.exit: tearing down faulted XRT objects at interpreter exit can hang
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(4)
except Exception:
    traceback.print_exc()
    log("GEN_RUN_FAILED")
    sys.exit(1)
