# Energy per token: the phoenix-npu-llm engine (gen_run.py) vs llama.cpp on the GPU (Vulkan) and on
# the CPU, same models and same token ids. The read-only 1 Hz hardware log
# (hw_sampler.py: ADL whole-APU power, RAPL package / cores, temperatures, clocks, engine use) runs throughout.
# One process per model and backend: a decode window (N greedy tokens after the English chat prompt, end tokens
# ignored, no penalty), a rest gap, a prefill window (P-token prompts back to back for S seconds); rest phases between
# the processes. Energy per token = mean power in the window x window seconds / tokens, "total" and "extra" (above the
# mean of the rest phases right before and after). DRAM power is outside both meters.
#   python gen_energy.py [--models a,b] [--backends npu_bf16,npu_w8,npu_w4,gpu_f16,gpu_q8,cpu_f16,cpu_q8] [--label x]
# npu_bf16 / npu_w8 / npu_w4 run gen_run.py with no flag / --w8 / --w4 (its results go under <model>|<bf16|w8|w4>|energy);
# a model x NPU format the plan refuses (gen_spec.Plan) is skipped before the run starts; unknown backends stop it.
#   python gen_energy.py --analyze <dir>        (again from <dir>\hw.csv + phases.json)
# Results: <out>\hw.csv, phases.json, analysis.json, per-process logs; <PHOENIX_NPU_LLM_HOME>\results\gen_energy_results.json.
import argparse
import csv
import ctypes
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
ap.add_argument("--llama-dir", default="", help="llama.cpp build folders <dir>\\<vulkan|cpu>""\\llama-server.exe (e.g. the b12626-vulkan / b12626-cpu release zips renamed)")
ap.add_argument("--models", default="lfm3-1.7b,qwen3-1.7b,llama-3.2-1b-instruct")
ap.add_argument("--backends", default="npu_bf16,npu_w8,npu_w8+bt200,gpu_f16,gpu_q8,cpu_f16,cpu_q8",
                help="npu_bf16 / npu_w8 / npu_w4, gpu_f16 / gpu_q8, cpu_f16 / cpu_q8; npu_* may carry +t<N> (torch threads in "
                     "the decode window) / +bt<ms> (KMP_BLOCKTIME; gen_run's default is 0, +bt200 = the library default: "
                     "spinning workers)")
ap.add_argument("--idle", type=float, default=40, help="rest seconds between processes")
ap.add_argument("--gap", type=float, default=30, help="rest seconds between the decode and the prefill window")
ap.add_argument("--decode-tokens", type=int, default=768)
ap.add_argument("--prefill-tokens", type=int, default=512)
ap.add_argument("--prefill-seconds", type=float, default=40)
ap.add_argument("--cpu-threads", type=int, default=6)
ap.add_argument("--label", default="")
ap.add_argument("--note", action="append", default=[])
ap.add_argument("--analyze", default="")
ap.add_argument("--build-ids", default="", help="internal: writes <out>\\ids_<model>.json")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
args.out = args.out or os.path.join(ROOT, "bench", "energy")
PY = sys.executable
GG = os.path.join(ROOT, "models", "gguf")
GGUF = {
    "lfm3-1.7b": dict(f16=r"lfm3-1.7b\LFM3-1.7B-F16.gguf", q8=r"lfm3-1.7b\LFM3-1.7B-Q8_0.gguf"),
    "qwen3-1.7b": dict(f16=r"qwen3-1.7b\Qwen3-1.7B-f16.gguf", q8=r"qwen3-1.7b\Qwen3-1.7B-Q8_0.gguf"),
    "llama-3.2-1b-instruct": dict(f16=r"llama-3.2-1b-instruct\Llama-3.2-1B-Instruct-F16.gguf",
                                  q8=r"llama-3.2-1b-instruct\Llama-3.2-1B-Instruct-Q8_0.gguf"),
}
LLAMA = os.path.join(args.llama_dir or os.path.join(ROOT, "llama.cpp"), "{}", "llama-server.exe")
PORT = 8093
PROMPT = "Explain in three sentences why the sky is blue."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ids_file(model):
    return os.path.join(args.out, f"ids_{model}.json")


# ------------------------------------------------------------------ token ids (own short process: no torch here)
if args.build_ids:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models", args.build_ids))
    if getattr(tok, "chat_template", None):
        dec = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, enable_thinking=False,
                                      tokenize=True, return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
    else:
        dec = tok(PROMPT)["input_ids"]
    sents = json.load(open(os.path.join(DATA, "sample_sentences.json"), encoding="utf-8"))
    pre = tok(" ".join(s.split(": ", 2)[-1] for s in sents))["input_ids"][:args.prefill_tokens]
    assert len(pre) == args.prefill_tokens, f"only {len(pre)} prefill tokens"
    json.dump(dict(decode=dec, prefill=pre), open(ids_file(args.build_ids), "w"))
    print(f"IDS {args.build_ids}: decode prompt {len(dec)} tokens, prefill {len(pre)}", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ analysis
COLS = ["adl_asic_power", "rapl_pkg_W", "rapl_cores_W", "adl_cpu_power", "adl_gfx_power", "adl_soc_power", "adl_temp_cpu",
        "adl_temp_gfx", "cpu_util_pct", "adl_gfx_activity", "npu_engine_pct", "cpu_eff_MHz", "adl_gfx_clk", "adl_mem_clk",
        "adl_fclk"]


def analyze(d):
    rows = list(csv.DictReader(open(os.path.join(d, "hw.csv"), encoding="utf-8")))
    meta = json.load(open(os.path.join(d, "phases.json"), encoding="utf-8"))
    ph = sorted(meta["phases"], key=lambda p: p["start"])

    def val(r, c):
        try:
            return float(r.get(c))
        except (TypeError, ValueError):
            return None

    for p in ph:
        skip = 3 if p["end"] - p["start"] >= 15 else 1
        sel = [r for r in rows if p["start"] + skip <= float(r["t"]) <= p["end"]]
        s = dict(samples=len(sel))
        for c in COLS:
            v = [x for x in (val(r, c) for r in sel) if x is not None]
            s[c] = round(statistics.fmean(v), 3) if v else None
            if c.startswith("adl_temp") and v:
                s[c + "_max"] = max(v)
        p["hw"] = s
    out = []
    for i, p in enumerate(ph):
        if p["kind"] == "idle" or not p["hw"]["samples"] or not p.get("tokens"):
            continue
        near = [next((ph[j] for j in rng if ph[j]["kind"] == "idle" and ph[j]["hw"]["samples"]), None)
                for rng in (range(i - 1, -1, -1), range(i + 1, len(ph)))]
        near = [x for x in near if x is not None]
        sec = p["end"] - p["start"]
        e = dict(model=p["model"], backend=p["backend"], kind=p["kind"], tokens=p["tokens"], seconds=round(sec, 2),
                 tokens_per_s=round(p["tokens"] / sec, 3), samples=p["hw"]["samples"])
        for c, k in (("adl_asic_power", "apu"), ("rapl_pkg_W", "pkg")):
            w = p["hw"][c]
            iw = statistics.fmean(x["hw"][c] for x in near) if near and all(x["hw"][c] is not None for x in near) else None
            if w is None:
                continue
            e[f"{k}_W"] = round(w, 2)
            e[f"{k}_J_per_token"] = round(w * sec / p["tokens"], 4)
            if iw is not None:
                e[f"{k}_idle_W"] = round(iw, 2)
                e[f"{k}_extra_J_per_token"] = round((w - iw) * sec / p["tokens"], 4)
        for c in ("rapl_cores_W", "adl_gfx_power", "adl_temp_cpu", "adl_temp_cpu_max", "adl_temp_gfx_max", "cpu_util_pct",
                  "adl_gfx_activity", "npu_engine_pct", "cpu_eff_MHz", "adl_gfx_clk"):
            e[c] = p["hw"].get(c)
        out.append(e)
    print(f"\n{'model':<22}{'backend':<13}{'kind':<8}{'tok/s':>8} | {'APU W':>6}{'idle':>6}{'J/tok':>8}{'extra':>8} | "
          f"{'pkg W':>6}{'J/tok':>8}{'extra':>8} | {'coresW':>6}{'Tcpu':>9} | {'cpu%':>5}{'gfx%':>5}{'npu%':>5}")
    for e in out:
        def g(k, f="{:.3f}"):
            return f.format(e[k]) if e.get(k) is not None else "-"
        print(f"{e['model']:<22}{e['backend']:<13}{e['kind']:<8}{e['tokens_per_s']:>8.2f} | {g('apu_W', '{:.1f}'):>6}"
              f"{g('apu_idle_W', '{:.1f}'):>6}{g('apu_J_per_token'):>8}{g('apu_extra_J_per_token'):>8} | {g('pkg_W', '{:.1f}'):>6}"
              f"{g('pkg_J_per_token'):>8}{g('pkg_extra_J_per_token'):>8} | {g('rapl_cores_W', '{:.1f}'):>6}"
              f"{g('adl_temp_cpu', '{:.0f}'):>5}/{g('adl_temp_cpu_max', '{:.0f}'):>3} | "
              f"{g('cpu_util_pct', '{:.0f}'):>5}{g('adl_gfx_activity', '{:.0f}'):>5}{g('npu_engine_pct', '{:.0f}'):>5}", flush=True)
    json.dump(dict(meta=meta.get("meta"), energy=out, phases=ph), open(os.path.join(d, "analysis.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    return out


if args.analyze:
    analyze(args.analyze)
    sys.exit(0)


# ------------------------------------------------------------------ run
class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_gb():
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


LOW = [99.0]
CUR = dict(srv=None, killed=False)


def _guard():  # the NPU processes have their own guard; this one covers llama-server
    while True:
        a = avail_gb()
        LOW[0] = min(LOW[0], a)
        srv = CUR["srv"]
        if a < 2.5 and srv is not None and srv.poll() is None:
            log(f"MEMORY GUARD: available {a:.2f} GB < 2.5 GB -> stopping llama-server")
            CUR["killed"] = True
            srv.kill()
        time.sleep(0.25)


phases = []
meta = dict(args=vars(args), started=time.strftime("%Y-%m-%d %H:%M:%S"), notes=args.note)


def save():
    json.dump(dict(meta=meta, phases=phases), open(os.path.join(args.out, "phases.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)


def hot():
    return os.path.exists(os.path.join(args.out, "hot"))


def idle(name):
    t0 = time.time()
    time.sleep(args.idle)
    phases.append(dict(name=name, kind="idle", start=t0, end=time.time()))
    save()


NPU_FLAGS = {"npu_bf16": [], "npu_w8": ["--w8"], "npu_w4": ["--w4"]}  # gen_run.py's weight-format flag per backend


def check_backends(backends):
    """unknown backends (or +modifiers) stop the run before anything starts: an unrecognised npu_* used to run bf16
    under its own name and overwrite gen_run's <model>|bf16|energy entry"""
    bad = []
    for be in backends:
        base, *mods = be.split("+")
        if base.startswith("npu"):
            if base not in NPU_FLAGS or any(not (m.startswith("bt") and m[2:].isdigit() or m.startswith("t") and m[1:].isdigit())
                                            for m in mods):
                bad.append(be)
        elif mods or base.count("_") != 1 or base.split("_")[0] not in ("gpu", "cpu") or base.split("_")[1] not in ("f16", "q8"):
            bad.append(be)
    if bad:
        sys.exit(f"gen_energy: unknown backend(s) {bad} (npu_bf16 / npu_w8 / npu_w4 [+t<N>][+bt<ms>], gpu_f16 / gpu_q8, "
                 "cpu_f16 / cpu_q8)")


def npu_refusal(model, be):
    """gen_spec.Plan's refusal of this model in this backend's format (as gen_run.py would build it), else None"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen_spec as gs
    base = be.split("+")[0]
    try:
        gs.Plan(gs.Spec(os.path.join(ROOT, "models", model)), gs.Tune(w8=int(base in ("npu_w8", "npu_w4")),
                                                                       w4=int(base == "npu_w4")))
    except (ValueError, AssertionError, OSError) as e:
        return str(e)
    return None


def npu_phase(model, be):
    """be = npu_bf16 | npu_w8 | npu_w4, optionally +t<N> (torch threads N in the decode window) / +bt<ms> (KMP_BLOCKTIME)"""
    base, *mods = be.split("+")
    extra = list(NPU_FLAGS[base])
    for m in mods:
        extra += ["--omp-blocktime", m[2:]] if m.startswith("bt") else ["--energy-threads", m[1:]]
    cmd = [PY, "gen_run.py", "--model", model, "--tag", "energy" + "".join("+" + m for m in mods), "--energy-ids",
           ids_file(model), "--energy-decode", str(args.decode_tokens), "--energy-prefill",
           f"{args.prefill_tokens}:{args.prefill_seconds}", "--energy-gap", str(args.gap)] + extra
    log(f"NPU {model} {be}")
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(args.out, f"gen_run-{model}-{be}.log"), "w", encoding="utf-8").write(p.stdout + "\n--- stderr\n" + p.stderr)
    n = 0
    for line in p.stdout.splitlines():
        if not line.startswith("ENERGY_WINDOW "):
            continue
        kv = dict(x.split("=", 1) for x in line.split()[1:])
        q = dict(name=f"{model}|{be}|{kv['kind']}", kind=kv["kind"], model=model, backend=be, start=float(kv["start"]),
                 end=float(kv["end"]))
        q.update({k: int(kv[k]) for k in ("tokens", "reps", "prompt_tokens") if k in kv})
        q.update({k: float(kv[k]) for k in ("seconds", "tps") if k in kv})
        q.update({k: kv[k] for k in ("threads", "blocktime") if k in kv})
        phases.append(q)
        n += 1
        if q["kind"] != "idle":
            log(f"  {q['kind']}: {q['tokens']} tokens, {q['tps']:.2f} tokens/s")
    for line in p.stdout.splitlines():
        if "lowest available" in line or "MEMORY GUARD" in line:
            log("  " + line.strip())
    if p.returncode or n == 0:
        log(f"  NPU phase failed rc={p.returncode}: " + " | ".join(p.stdout.splitlines()[-4:]) + " | " + p.stderr[-300:])
    save()


def post(body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def llama_phase(model, be):
    dev, q = be.split("_")
    gguf = os.path.join(GG, GGUF[model][q])
    if not os.path.exists(gguf):
        log(f"llama.cpp {model} {be}: no {gguf}")
        return
    cmd = [LLAMA.format("vulkan" if dev == "gpu" else "cpu"), "-m", gguf, "-c", "4096", "-np", "1", "-ub", "512", "-lm", "none",
           "--host", "127.0.0.1", "--port", str(PORT)] + (["-ngl", "99"] if dev == "gpu" else ["-t", str(args.cpu_threads)])
    ids = json.load(open(ids_file(model)))
    srv_log = open(os.path.join(args.out, f"llama-server-{model}-{be}.log"), "w", encoding="utf-8", errors="replace")
    t_load = time.time()
    srv = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, creationflags=0x08000000)
    CUR["srv"], CUR["killed"] = srv, False
    name = f"{model}|{be}"
    try:
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as rr:
                    if rr.status == 200:
                        break
            except Exception:
                pass
            if srv.poll() is not None:
                raise RuntimeError(f"server exited rc={srv.returncode}")
            if time.time() - t_load > 300:
                raise RuntimeError("server not ready in 300 s")
            time.sleep(0.5)
        log(f"llama.cpp {model} {be}: ready in {time.time() - t_load:.0f}s, available {avail_gb():.2f} GB")
        post(dict(prompt=ids["decode"], n_predict=16, temperature=0, ignore_eos=True, cache_prompt=False))  # warm-up
        r = post(dict(prompt=ids["prefill"], n_predict=1, cache_prompt=False))
        log(f"  warm-up prefill: prompt_n {r['timings']['prompt_n']}, {r['timings']['prompt_per_second']:.1f} tokens/s")
        t0 = time.time()
        r = post(dict(prompt=ids["decode"], n_predict=args.decode_tokens, temperature=0, ignore_eos=True, cache_prompt=False))
        t1 = time.time()
        tm = r["timings"]
        ws = t0 + tm["prompt_ms"] / 1000
        x = dict(name=f"{name}|decode", kind="decode", model=model, backend=be, start=ws, end=t1, tokens=tm["predicted_n"],
                 seconds=round(t1 - ws, 3), tps=round(tm["predicted_n"] / (t1 - ws), 3),
                 server_tps=round(tm["predicted_per_second"], 3), prompt_tokens=tm["prompt_n"])
        phases.append(x)
        save()
        log(f"  decode: {x['tokens']} tokens, {x['tps']:.2f} tokens/s (server {x['server_tps']:.2f})")
        g0 = time.time()
        time.sleep(args.gap)
        phases.append(dict(name=f"{name}|idle", kind="idle", model=model, backend=be, start=g0, end=time.time()))
        n, pt, pms = 0, 0, 0.0
        t0 = time.time()
        while time.time() - t0 < args.prefill_seconds:
            r = post(dict(prompt=ids["prefill"], n_predict=1, cache_prompt=False))
            pt += r["timings"]["prompt_n"]
            pms += r["timings"]["prompt_ms"]
            n += 1
        t1 = time.time()
        x = dict(name=f"{name}|prefill", kind="prefill", model=model, backend=be, start=t0, end=t1, tokens=pt, reps=n,
                 seconds=round(t1 - t0, 3), tps=round(pt / (t1 - t0), 3), server_tps=round(pt / (pms / 1000), 3))
        phases.append(x)
        save()
        log(f"  prefill: {n} x {pt // max(n, 1)} tokens, {x['tps']:.1f} tokens/s (server {x['server_tps']:.1f})")
    except Exception as e:
        log(f"  llama.cpp phase failed: {e!r}{' (memory guard)' if CUR['killed'] else ''}")
    finally:
        CUR["srv"] = None
        srv.terminate()
        try:
            srv.wait(20)
        except Exception:
            srv.kill()
        srv_log.close()
        save()


models, backends = args.models.split(","), args.backends.split(",")
check_backends(backends)
os.makedirs(args.out, exist_ok=True)
for f in ("stop", "hot"):
    if os.path.exists(os.path.join(args.out, f)):
        os.remove(os.path.join(args.out, f))
skip = set()
for m in models:
    for b in backends:
        why = npu_refusal(m, b) if b.startswith("npu") else None
        if why:
            skip.add((m, b))
            log(f"skipping {m} {b}: {why}")
for m in models:
    p = subprocess.run([PY, os.path.abspath(__file__), "--out", args.out, "--build-ids", m, "--prefill-tokens",
                        str(args.prefill_tokens)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(((p.stdout.strip() or p.stderr[-800:]).splitlines() or [f"ids {m}: no output rc={p.returncode}"])[-1])
threading.Thread(target=_guard, daemon=True).start()
log(f"available {avail_gb():.2f} GB; models {models}; backends {backends}")
sampler = subprocess.Popen([PY, os.path.join(HERE, "hw_sampler.py"), "--out", os.path.join(args.out, "hw.csv"), "--stop-file",
                            os.path.join(args.out, "stop"), "--hot-file", os.path.join(args.out, "hot"), "--max-seconds", "10800"],
                           stdout=open(os.path.join(args.out, "sampler.log"), "w"), stderr=subprocess.STDOUT)
try:
    time.sleep(5)
    k = 0
    idle(f"idle{k}")
    for m in models:
        for b in backends:
            if hot():
                break
            if (m, b) in skip:
                continue
            if b.startswith("npu"):
                npu_phase(m, b)
            else:
                llama_phase(m, b)
            k += 1
            idle(f"idle{k}")
finally:
    open(os.path.join(args.out, "stop"), "w").write("stop")
    sampler.wait(30)
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), min_available_GB=round(LOW[0], 2), hot=hot())
    save()
res = analyze(args.out)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
R = os.path.join(ROOT, "results", "gen_energy_results.json")
allr = json.load(open(R, encoding="utf-8")) if os.path.exists(R) else {}
allr[time.strftime("%m-%d %H:%M") + (f" {args.label}" if args.label else "")] = dict(out=args.out, meta=meta, energy=res)
json.dump(allr, open(R, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
log(f"lowest available physical memory: {LOW[0]:.2f} GB")
log("hot stop!" if hot() else "GEN_ENERGY_DONE")
