# GGUF files for the llama.cpp comparisons. Public Hugging Face files, SHA256 checked against the repository's LFS hash.
#   python gguf_download.py [embed|gen]
# embed: small embedding models (GPU comparison of the embedding experiments)
# gen:   the three generation models, F16 + Q8_0 (energy comparison with the NPU engine); Qwen3 F16 only from
#        ggml-org (Qwen publishes Q8_0 only), Llama from unsloth like the safetensors
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
ROOT = os.path.join(ROOT, "models", "gguf")
EMBED = [
    # llama.cpp b12626 cannot read these two:
    # ("multilingual-e5-small", "cstr/multilingual-e5-small-GGUF", "multilingual-e5-small-q8_0.gguf", "0a34067a40f25d3149b36885faa62bee0e5284d0f9edc102acfc00e115d953e8"),
    # ("multilingual-e5-small", "cstr/multilingual-e5-small-GGUF", "multilingual-e5-small.gguf", "22b4685acd49e9ba54cece93e59c1f6f721960da7ac872601ac8aef4245f31e6"),
    # cstr's e5-small files lack tokenizer.ggml.token_type_count (llama.cpp b12626: "bert model needs to define token type count");
    # these two have it and the right SentencePiece (t5/UGM) tokenizer (other e5-small GGUFs carry a WordPiece "bert" tokenizer)
    ("multilingual-e5-small\\twinsuns", "TwinSunsLLC/multilingual-e5-small-gguf", "multilingual-e5-small-q8_0.gguf", "e011debc1208e31bf7b6aebee2d9fc8bd2ca11694a77ed66ac9d0c9d0a877c93"),
    ("multilingual-e5-small\\hdrrayan", "hdrrayan/multilingual-e5-small-gguf", "multilingual-e5-small-f16.gguf", "6a5b2dfb958f98c851028f8c08424458249359ea921314be378f8b82088dcac1"),
    ("granite-embedding-97m-multilingual-r2", "mykor/granite-embedding-97m-multilingual-r2-GGUF", "granite-embedding-97M-multilingual-r2-Q8_0.gguf", "25155b89638e501ac33495fa278d551d7545e1e2f62722a499bba1f064c080f2"),
    ("granite-embedding-97m-multilingual-r2", "mykor/granite-embedding-97m-multilingual-r2-GGUF", "granite-embedding-97M-multilingual-r2-BF16.gguf", "b561e01a24e3251908a872b8b83929215ac68ccd72c5f22191d51d7bfe14bb3b"),
    ("kure-v1", "mykor/KURE-v1-gguf", "KURE-v1-Q8_0.gguf", "055cd596a1c1001fbe44cb4813b007396bc6e93b9fdfa7ce5004e92c03e96a3d"),
    ("kure-v1", "mykor/KURE-v1-gguf", "KURE-v1-BF16.gguf", "bc5fdc994d756d6b9b2ffe4ed33c9506175b31a81a6b3dc6a6426a48fabf7480"),
    ("qwen3-embedding-0.6b", "Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B-Q8_0.gguf", "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"),
    ("qwen3-embedding-0.6b", "Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B-f16.gguf", "421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340"),
]
GEN = [
    ("lfm3-1.7b", "LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-F16.gguf", "b7ab8b69a85e4dfbf62cdfd0e02d7d051ed09f2c5b84c701771dddb073b85970"),
    ("lfm3-1.7b", "LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q8_0.gguf", "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"),
    ("qwen3-1.7b", "ggml-org/Qwen3-1.7B-GGUF", "Qwen3-1.7B-f16.gguf", "f116fb8bb3237b7ee6acb2ea5058f4459ec6eb83f9bdbc890035935d45086a72"),
    ("qwen3-1.7b", "Qwen/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q8_0.gguf", "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"),
    ("llama-3.2-1b-instruct", "unsloth/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-F16.gguf", "7e2a46fe01895b16776ed927aac8f56c5661a06d47c8a6f87ec297c805fbe3c2"),
    ("llama-3.2-1b-instruct", "unsloth/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q8_0.gguf", "3f87a880027e7b9ea8e0da9e4009584336f352af444a0e6e5c20721ac4c7ffd1"),
]
FILES = {"embed": EMBED, "gen": GEN}[sys.argv[1] if len(sys.argv) > 1 else "embed"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


bad = 0
for d, repo, fn, sha in FILES:
    out = os.path.join(ROOT, d)
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, fn)
    if os.path.exists(dst) and sha256(dst) == sha:
        print(f"HAVE {d}\\{fn}", flush=True)
        continue
    tmp = dst + ".part"
    t = time.time()
    n, h = 0, hashlib.sha256()
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{fn}", headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            h.update(b)
            n += len(b)
    ok = h.hexdigest() == sha
    if ok:
        os.replace(tmp, dst)
    else:
        bad += 1
    print(f"{'OK' if ok else 'HASH MISMATCH'} {d}\\{fn} {n / 1e6:.0f} MB in {time.time() - t:.0f}s", flush=True)
print("GGUF_DOWNLOAD_DONE" if not bad else f"GGUF_DOWNLOAD_FAILED {bad}", flush=True)
