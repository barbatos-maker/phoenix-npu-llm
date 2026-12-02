# phoenix-npu-llm: does a model's core program fit? Compiles the decode design of a model / format / batch from its
# config.json alone (no weights are loaded, so shapes whose weights do not fit this PC can be checked too) and reads
# what the link used of a core's two memories: program (16 KB, .text of the core ELF) and data (64 KB: the buffers
# the link script places, the stack, .data), next to gen_spec.Plan.core_data()'s prediction.
#   python gen_fit.py --models llama-3.2-1b-instruct,C:\path\to\folder-with-config [--formats bf16,w8,w4]
#                     [--batches 1,2] [--tmax 4096] [--tune knob=value ...] [--plan-only]
# One line per build: FIT ... prog <bytes> free <bytes> | data <bytes> free <bytes> (plan <bytes>), or FIT REFUSED
# with gen_spec's message, or FIT FAILED with the tool chain's error lines.
import argparse
import glob
import os
import re
import subprocess
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="llama-3.2-1b-instruct,qwen3-1.7b,lfm3-1.7b,qwen3-embedding-0.6b")
ap.add_argument("--formats", default="bf16,w8", help="weight formats, comma-separated: bf16, w8, w4")
ap.add_argument("--batches", default="1,2")
ap.add_argument("--tmax", type=int, default=4096)
ap.add_argument("--tune", action="append", default=[], help="knob=value (as gen_run.py)")
ap.add_argument("--plan-only", action="store_true", help="gen_spec's verdict and prediction only, nothing is compiled")
ap.add_argument("--shapes", default="", help="synthetic shapes instead of --models, name:type:hidden:mlp:layers:heads:"
                "kv_heads:head_size:vocab[,...]: a config.json is written to shapes\\<name> next to this script")
ap.add_argument("--no-data-check", action="store_true", help="let the link decide about a shape gen_spec refuses for "
                "its data memory (to see where the real limit is)")
args = ap.parse_args()
if set(args.formats.split(",")) - {"bf16", "w8", "w4"}:
    ap.error(f"--formats: bf16, w8 or w4, got {args.formats}")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)

import gen_spec as gs  # noqa: E402

PROG = 16384


def sizes(build_dir):
    """(program bytes, data bytes) of core (0, 2) from the build folder, None where the files are gone"""
    elf = os.path.join(build_dir, "elfs_main_core_0_2", "elfs_main_core_0_2.elf")
    ld = os.path.join(build_dir, "ldScripts_main_core_0_2.ld.script")
    tool = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "llvm-aie", "bin", "llvm-size*"))
    if not (os.path.exists(elf) and os.path.exists(ld) and tool):
        return None, None
    sec = {}
    for line in subprocess.run([tool[0], "-A", elf], capture_output=True, text=True).stdout.splitlines():
        p = line.split()
        if len(p) >= 2 and p[0].startswith(".") and p[1].isdigit():
            sec[p[0]] = int(p[1])
    # the link script places the stack and every buffer of the core in its own data memory (0x7....):
    #   . = 0x7C000;  /  xr0_0 = .;  /  . += 0x2000;
    lines = [x.strip() for x in open(ld, encoding="utf-8", errors="replace").read().splitlines()]
    buf = 0
    for i in range(len(lines) - 2):
        if re.match(r"^\. = 0x7[0-9A-Fa-f]{4};", lines[i]) and re.match(r"^\w+ = \.;", lines[i + 1]):
            m = re.match(r"^\. \+= 0x([0-9A-Fa-f]+);", lines[i + 2])
            if m:
                buf += int(m.group(1), 16)
    return sec.get(".text"), buf + sec.get(".data", 0) + sec.get(".bss", 0)


def shape_dirs():
    out = []
    for sh in args.shapes.split(","):
        name, typ, D, FF, NL, NH, NKV, HD, V = sh.split(":")
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shapes", name)
        os.makedirs(d, exist_ok=True)
        import json
        json.dump(dict(model_type=typ, hidden_size=int(D), intermediate_size=int(FF), num_hidden_layers=int(NL),
                       num_attention_heads=int(NH), num_key_value_heads=int(NKV), head_dim=int(HD), vocab_size=int(V),
                       hidden_act="silu", rms_norm_eps=1e-6, tie_word_embeddings=True),
                  open(os.path.join(d, "config.json"), "w"), indent=1)
        out.append(d)
    return out


def main():
    tune_kw = gs.Tune.parse(args.tune).as_dict()
    if args.no_data_check:
        gs.CORE_DM = 1 << 30
    for model in (shape_dirs() if args.shapes else args.models.split(",")):
        mdir = model if os.path.isabs(model) else os.path.join(ROOT, "models", model)
        name = os.path.basename(mdir.rstrip("\\/"))
        for fmt in args.formats.split(","):
            for b in [int(x) for x in args.batches.split(",")]:
                tag = f"{name} {fmt} batch{b}"
                tune = gs.Tune(**{**tune_kw, "tmax": args.tmax, "w8": int(fmt in ("w8", "w4")), "w4": int(fmt == "w4"),
                                   "batch": b})
                try:
                    PL = gs.Plan(gs.Spec(mdir), tune)
                except ValueError as e:
                    print(f"FIT REFUSED {tag}: {e}", flush=True)
                    continue
                cd = PL.core_data()
                if args.plan_only:
                    print(f"FIT PLAN {tag}: data {cd['total']} free {65536 - cd['total']} | "
                          + ", ".join(f"{k} {v}" for k, v in cd.items() if k != "total"), flush=True)
                    continue
                import numpy as np
                from ml_dtypes import bfloat16

                import gen_design as gd
                tys = {k: np.ndarray[(n,), np.dtype[bfloat16]] for k, n in
                       (("WA", PL.WAN), ("WB", PL.WBN), ("LM", PL.W_SIZE_LM), ("ACT", PL.ACTN), ("ST", PL.STN))}
                t0 = time.perf_counter()
                try:
                    xclbin, _ = (gd.gen_token if b == 1 else gd.gen_token2).specialize(
                        **tys, plan=gd.plan_json(mdir, tune)).compile()
                except Exception as e:
                    msg = [x for x in str(e).splitlines() if re.search("error|overflow|region|memory|fit", x, re.I)]
                    print(f"FIT FAILED {tag} ({time.perf_counter() - t0:.0f}s, plan data {cd['total']}): "
                          f"{type(e).__name__} " + " | ".join(m_.strip()[:200] for m_ in msg[:6]), flush=True)
                    traceback.print_exc(limit=1)
                    continue
                prog, data = sizes(os.path.dirname(str(xclbin)))
                if prog is None:
                    print(f"FIT ok {tag} ({time.perf_counter() - t0:.0f}s): the build folder has no ELF / link script "
                          f"(trimmed cache); plan data {cd['total']}", flush=True)
                else:
                    print(f"FIT ok {tag} ({time.perf_counter() - t0:.0f}s): prog {prog} free {PROG - prog} | data {data} "
                          f"free {65536 - data} (plan {cd['total']}, of it {cd['constants']} reserved for constants)",
                          flush=True)
    print("GEN_FIT_DONE", flush=True)


main()
