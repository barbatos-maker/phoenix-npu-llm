# CPU reference for the long-context test of the phoenix-npu-llm engine: any HF causal LM in PyTorch bf16 (HF class, sdpa)
# over a long English text (the mlir-aie programming guide's markdown, in reading order; MLIR_AIE_DIR points at an
# mlir-aie checkout), fed in chunks through the HF cache. Saves the tokens and the logits of positions
# n_prompt-1 .. n_prompt+n_cont-1 (bf16 bits) for gen_run.py --long.
# Arguments: n_prompt n_cont out.npz [model dir name]
import glob
import inspect
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
MODEL = os.path.join(ROOT, "models", sys.argv[4] if len(sys.argv) > 4 else "lfm3-1.7b")
P = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 64
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "results", f"long_ref_{P}.npz")
CHUNK = 1024
torch.set_num_threads(8)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

g = os.path.join(os.environ.get("MLIR_AIE_DIR", os.path.join(ROOT, "mlir-aie")), "programming_guide")
files = [os.path.join(g, "README.md")] + sorted(glob.glob(os.path.join(g, "section-*", "README.md")))
files += sorted(f for f in glob.glob(os.path.join(g, "**", "*.md"), recursive=True) if f not in files)
text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(text, return_tensors="pt")["input_ids"][0, :P + NC].tolist()
assert len(ids) == P + NC, len(ids)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
print(f"{len(files)} files -> {len(ids)} tokens; attn impl {model.config._attn_implementation}", flush=True)
cache = DynamicCache(config=model.config)
CKW = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
keep = []
t0 = time.perf_counter()
with torch.inference_mode():
    for s0 in range(0, len(ids), CHUNK):
        s1 = min(len(ids), s0 + CHUNK)
        need = max(s0, P - 1)  # first position of this chunk whose logits we keep
        nk = s1 - need if need < s1 else 1
        out = model(input_ids=torch.tensor([ids[s0:s1]]), use_cache=True, logits_to_keep=nk, **{CKW: cache})
        cache = getattr(out, CKW)
        if need < s1:
            keep.append(out.logits[0, -(s1 - need):].to(torch.bfloat16))
        print(f"  positions {s0}-{s1 - 1} done at {time.perf_counter() - t0:.0f}s", flush=True)
lg = torch.cat(keep)
assert lg.shape[0] == NC + 1, lg.shape
np.savez(OUT, tokens=np.array(ids, dtype=np.int64), n_prompt=P,
         logits=lg.view(torch.int16).numpy().view(np.uint16))
print(f"saved {OUT}: logits {tuple(lg.shape)} for positions {P - 1}..{P + NC - 1} in {time.perf_counter() - t0:.0f}s; "
      f"CPU next-token accuracy {float((lg[:-1].float().argmax(-1) == torch.tensor(ids[P:])).float().mean()):.3f}", flush=True)
print("LONG_REF_DONE", flush=True)
