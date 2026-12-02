# Quality evaluation: tables from the per-position files (results\qual_pos_<model>__<variant>[__part].npz) against the
# precise reference; parts of a variant (several short NPU runs) are merged. Per variant and subset: positions,
# next-token agreement, KL(reference || variant), NLL difference; then paired differences between variants on the
# positions both have (the standard error of a difference is much smaller than that of either mean).
#   --model NAME [--pairs a:b,c:d]   default pairs: every variant against bf16, and res32 / resbf / npu-* pairs
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--pairs", default="")
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qual_lib as ql  # noqa: E402

MODEL = ql.model_dir(args.model)
name = os.path.basename(MODEL)
ref = ql.Ref.load(ql.ref_path(MODEL))
subs = ql.subsets(ref)
vs = {v: ql.load_variant(MODEL, v) for v in ql.variants_of(MODEL)}
print(f"== {name}: reference {ref.meta.get('made')}, {ref.S} windows of {ref.W} ({ref.N} positions), text "
      f"{ref.meta.get('text')} sha256 {ref.meta.get('text_sha256', '')[:12]}, Korean share {float(ref.lang.mean()):.3f}, "
      f"mean tail mass outside the top {ref.K}: {float(ref.tail.mean()):.2e}", flush=True)
out = {}
for sub in ("all", "half2", "en", "ko"):
    print(f"-- subset {sub}")
    for v, c in vs.items():
        s = ql.stats(ref, c, subs[sub])
        out.setdefault(v, {})[sub] = s
        if s["positions"]:
            print(ql.line(v, s), flush=True)
if args.pairs:
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
else:
    pairs = [(v, "bf16") for v in vs if v != "bf16" and "bf16" in vs]
    pairs += [p for p in (("npu-w8", "npu-bf16"), ("res32", "resbf"), ("npu-bf16", "res32")) if p[0] in vs and p[1] in vs]
    pairs += [(v, "npu-w8") for v in vs if v.startswith("llamacpp") and "npu-w8" in vs]
pr = {}
for sub in ("all", "half2"):
    print(f"-- paired differences a - b, subset {sub} (positions both variants have)")
    for a, b in pairs:
        if a not in vs or b not in vs:
            continue
        p = ql.paired(ref, vs[a], vs[b], subs[sub])
        if not p["positions"]:
            continue
        pr[f"{a}:{b}|{sub}"] = p
        print(f"{a + ' - ' + b:40s} n={p['positions']:5d}  KL {p['kl_diff']:+.5f} +-{p['kl_diff_se_block']:.5f} (ratio {p['kl_ratio']:.3f})  "
              f"agree {100 * p['agree_diff']:+.2f} +-{100 * p['agree_diff_se_block']:.2f} points "
              f"(only a agrees {p['only_a_agrees']}, only b {p['only_b_agrees']}), tie-tolerant {100 * p['agree_tol_diff']:+.2f} "
              f"+-{100 * p['agree_tol_diff_se_block']:.2f}", flush=True)
ql.store_result(f"{name}|report", dict(variants=out, paired=pr))
print("QUAL_REPORT_DONE", flush=True)
