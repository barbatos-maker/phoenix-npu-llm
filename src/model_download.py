# Hugging Face model download for the phoenix-npu-llm engine tests. Lists each repository's files through the public API,
# downloads the ones the engine and the tokenizer
# need, and checks every LFS file against its SHA256 (oid) and every file against its size. Resumable: files that
# already match are skipped. Llama-3.2-1B-Instruct comes from unsloth's ungated copy (the meta-llama repository needs
# a license click-through; the weights file is the same size to the byte).
# Optional arguments: model names (first column of REPOS); only those are downloaded (none = all).
# Gated repositories (license click-through on the model page) need a Hugging Face access token of an account that
# accepted the terms: set the environment variable HF_TOKEN for this run. The token is sent to huggingface.co only
# (it is dropped when a download is redirected to the storage host) and is never written anywhere.
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
ROOT = os.path.join(ROOT, "models")
UA = {"User-Agent": "python-urllib"}
REPOS = [
    ("qwen3-1.7b", "Qwen/Qwen3-1.7B", None),
    ("llama-3.2-1b-instruct", "unsloth/Llama-3.2-1B-Instruct", None),
    ("lfm3-1.7b", "LiquidAI/LFM3-1.7B", None),
    ("hyperclovax-seed-0.5b", "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B", None),
    ("tinyllama-1.1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", None),
    ("minicpm5-1b", "openbmb/MiniCPM5-1B", None),
    ("minicpm5-2b", "openbmb/MiniCPM5-2B", None),
    ("hyperclovax-seed-1.5b", "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-1.5B", None),
    ("kanana-2-3b", "kakaocorp/kanana-2-3b-instruct", None),          # hidden 2560: the first wide model (Qwen3 type)
    ("lfm2.5-1.2b", "LiquidAI/LFM2.5-1.2B-Instruct", None),           # family lfm2: short-conv layers, pre-norm
    ("kanana-2-1.3b", "kakaocorp/kanana-2-1.3b-instruct", None),      # family kanana2_tiny: window layers, two RoPE tables
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", None),             # family qwen2: biases on q / k / v
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", None),             # hidden 896: run with zero channels up to 1024
]
WANT = sys.argv[1:]
unknown = set(WANT) - {r[0] for r in REPOS}
if unknown:
    sys.exit(f"unknown model names: {sorted(unknown)}")
SKIP = {".gitattributes", "README.md"}
# a repository's own Python files (custom modelling code) are not downloaded: nothing here runs them, the engine and
# the CPU reference use Transformers' classes
SKIP_EXT = (".py",)


TOKEN = os.environ.get("HF_TOKEN", "").strip()
if TOKEN:
    UA["Authorization"] = "Bearer " + TOKEN


class HubOnlyAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != "huggingface.co":
            new.headers.pop("Authorization", None)
        return new


OPEN = urllib.request.build_opener(HubOnlyAuth).open


def get_json(url):
    with OPEN(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


bad = 0
for name, repo, _ in REPOS:
    if WANT and name not in WANT:
        continue
    out = os.path.join(ROOT, name)
    os.makedirs(out, exist_ok=True)
    info = get_json(f"https://huggingface.co/api/models/{repo}")
    rev = info["sha"]
    files = [f for f in get_json(f"https://huggingface.co/api/models/{repo}/tree/{rev}") if f.get("type") == "file"
             and f["path"] not in SKIP and not f["path"].endswith(SKIP_EXT)]
    json.dump(dict(repo=repo, revision=rev, files=files), open(os.path.join(out, "_download.json"), "w"), indent=1)
    for f in files:
        dst = os.path.join(out, f["path"])
        size = f.get("size")
        oid = (f.get("lfs") or {}).get("oid")
        if os.path.exists(dst) and os.path.getsize(dst) == size and (oid is None or sha256(dst) == oid):
            print(f"HAVE {name}\\{f['path']}", flush=True)
            continue
        t = time.time()
        tmp = dst + ".part"
        h, n = hashlib.sha256(), 0
        req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{f['path']}", headers=UA)
        with OPEN(req, timeout=120) as r, open(tmp, "wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                w.write(b)
                h.update(b)
                n += len(b)
        ok = n == size and (oid is None or h.hexdigest() == oid)
        if ok:
            os.replace(tmp, dst)
        else:
            bad += 1
        print(f"{'OK' if ok else 'MISMATCH'} {name}\\{f['path']} {n / 1e6:.1f} MB in {time.time() - t:.0f}s"
              f"{' (sha256 checked)' if oid else ''}", flush=True)
print("MODEL_DOWNLOAD_DONE" if not bad else f"MODEL_DOWNLOAD_FAILED {bad}", flush=True)
