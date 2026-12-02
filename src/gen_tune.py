# Tuning sweep for the phoenix-npu-llm engine: runs
# gen_run.py once per variant (each its own process: own compile, own NPU buffers) and prints decode speed (and
# optionally the CPU-reference check) side by side. Knobs: gen_spec.TUNE_DOC (python gen_run.py --knobs).
#   python gen_tune.py --model llama-3.2-1b-instruct --w8 --steps 64 --variants "base;in_depth=2;in_depth=6;core_depth=3"
#   python gen_tune.py --w4 --variants "base;w4_w2=0"      (int4 weights; --w4 implies the int8 engine)
# A variant is ';'-separated, its knobs ','-free: "split_w13=32:32:32:32:28:28:28:28" uses ':' inside lists.
# Results: results\gen_results.json (key "<model>|<w8|bf16>|tune:<variant>") and results\gen_tune_results.json.
# The format in both keys (bf16 / w8 / w4) comes from each variant's parsed tune (a variant may set w4=1); a variant
# the plan refuses (gen_spec.Plan) is reported as REFUSED without starting gen_run.
import argparse
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama-3.2-1b-instruct")
ap.add_argument("--w8", action="store_true")
ap.add_argument("--w4", action="store_true", help="4-bit weights (W4A16 g128), passed to gen_run.py")
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--variants", default="base")
ap.add_argument("--ref", default="", help="also check logits against this CPU reference")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
OUT = os.path.join(ROOT, "results", "gen_tune_results.json")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_spec as gs  # noqa: E402

MODEL = args.model if os.path.isabs(args.model) else os.path.join(ROOT, "models", args.model)


def fmt_of(tune):
    return "w4" if tune.w4 else ("w8" if tune.w8 else "bf16")


rows = []
for var in args.variants.split(";"):
    var = var.strip()
    tune = [] if var in ("", "base") else [k.replace(":", ",") for k in var.split()]
    try:  # the variant's format and the plan's verdict, as gen_run.py would parse them
        pt = gs.Tune.parse(tune, w8=int(args.w8 or args.w4), w4=int(args.w4))
        fmt = fmt_of(pt)
        gs.Plan(gs.Spec(MODEL), pt)
    except (ValueError, AssertionError) as e:
        rows.append(dict(variant=var or "base", tokens_per_s=None, ref="", ok=False, refused=str(e), wall_s=0.0,
                         fmt=fmt_of(gs.Tune(w8=int(args.w8 or args.w4), w4=int(args.w4)))))
        print(f"TUNE {var or 'base':40s} REFUSED {e}", flush=True)
        continue
    cmd = [sys.executable, "gen_run.py", "--model", args.model, "--speed", str(args.steps), "--tag", "tune:" + (var or "base")]
    if args.w4:
        cmd.append("--w4")
    elif args.w8:
        cmd.append("--w8")
    if args.ref:
        cmd += ["--ref", args.ref]
    for t in tune:
        cmd += ["--tune", t]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    line = next((l for l in p.stdout.splitlines() if l.startswith("SPEED")), "")
    ref = next((l for l in p.stdout.splitlines() if l.startswith("REF ")), "")
    tps = float(line.split(": ")[1].split()[0]) if line else None
    rows.append(dict(variant=var or "base", tokens_per_s=tps, ref=ref, ok=p.returncode == 0, wall_s=time.perf_counter() - t0,
                     fmt=fmt))
    print(f"TUNE {var or 'base':40s} {fmt:4s} {'%.2f tokens/s' % tps if tps else 'FAILED'} {ref[:90]}", flush=True)
    if p.returncode:
        print("\n".join(p.stdout.splitlines()[-8:]), flush=True)
res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
fmts = sorted({r["fmt"] for r in rows})
res[f"{args.model}|{fmts[0] if len(fmts) == 1 else '+'.join(fmts)}|{time.strftime('%m-%d %H:%M')}"] = rows
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("GEN_TUNE_DONE", flush=True)
