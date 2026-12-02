# CPU reference for the phoenix-npu-llm engine: any HF causal LM in PyTorch bf16. A prompt (chat template
# when the tokenizer has one, else the raw text), the model's own greedy continuation (repetition penalty 1.1, as the
# engine tests use; stops at the model's end tokens), then one full forward over the whole sequence: the logits of
# every position (bf16 bits).
# Arguments: model_dir_name out.npz [n_new] [prompt] [stream] ["date=26 Jul 2024"]
# date=...: the chat template's date_string (Llama 3.x puts today's date into the prompt otherwise, so a reference made
# on another day has other prompt tokens than the server's chat template gives today); gen_server_test.py sends the
# same date as chat_template_kwargs.
#
# "stream" (3B models and up): the whole model in bf16 does not fit this PC's free memory, so the reference runs
# layer by layer over the memory-mapped checkpoint (ref_stream.py). On Qwen3-1.7B it gives the plain path's tokens
# and logits bit for bit.
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
DATE = next((a[5:] for a in sys.argv[1:] if a.startswith("date=")), None)
sys.argv = [a for a in sys.argv if not a.startswith("date=")]
name = sys.argv[1]
MODEL = name if os.path.isabs(name) else os.path.join(ROOT, "models", name)
OUT = sys.argv[2]
N_NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 24
PROMPTS = {"en": "Explain in three sentences why the sky is blue.",
           "ko": "대한민국의 수도는 어디이고, 그 도시의 특징을 세 문장으로 설명해 주세요."}
TEXT = sys.argv[4] if len(sys.argv) > 4 else "en"
TEXT = PROMPTS.get(TEXT, TEXT)  # "en" / "ko" (command files cannot carry Korean) or the text itself
torch.set_num_threads(8)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def load_model(path):
    """the model in bf16 from Transformers' own classes. One family the engine runs is not a Transformers model type
    and ships its own modelling code: Kanana-2 1.3B ("kanana2_tiny"). That code is not executed here; by its own
    description the model is Qwen3 with a second rotary table for the sliding-window layers, so the reference is
    Transformers' Qwen3 (layer types and window from the config, RoPE parameters of the full-attention layers) with
    the sliding layers' cos / sin replaced by those of a second Qwen3 rotary class."""
    import json
    cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
    if cfg.get("model_type") != "kanana2_tiny":
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3RotaryEmbedding
    drop = ("model_type", "auto_map", "architectures", "rope_parameters", "rope_scaling", "rope_theta", "transformers_version")
    base = {k: v for k, v in cfg.items() if k not in drop}
    base.setdefault("tie_word_embeddings", True)  # the checkpoint has no lm_head (Qwen3's own default is untied)
    rp = cfg["rope_parameters"]
    qcfg = AutoConfig.for_model("qwen3", **base, rope_parameters=dict(rp["full_attention"]))
    m = Qwen3ForCausalLM.from_pretrained(path, config=qcfg, dtype=torch.bfloat16)
    rot_s = Qwen3RotaryEmbedding(AutoConfig.for_model("qwen3", **base, rope_parameters=dict(rp["sliding_attention"])))

    def swap(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        kwargs = dict(kwargs)
        kwargs["position_embeddings"] = rot_s(h, torch.arange(h.shape[1])[None])
        return args, kwargs

    n = 0
    for layer, lt in zip(m.model.layers, qcfg.layer_types):
        if lt == "sliding_attention":
            layer.register_forward_pre_hook(swap, with_kwargs=True)
            n += 1
    print(f"kanana2_tiny as Qwen3: {n} sliding layers (window {qcfg.sliding_window}) with their own rotary table", flush=True)
    return m

STREAM = len(sys.argv) > 5 and sys.argv[5] == "stream"
tok = AutoTokenizer.from_pretrained(MODEL)
if STREAM:
    import ref_stream as rs
    rs.start_guard()
    model = rs.Stream(MODEL)
    print(f"stream mode: {type(model.layer).__name__} x {model.L} over the mapped checkpoint, attn {model.attn}, "
          f"available {rs.avail():.2f} GB", flush=True)
else:
    model = load_model(MODEL).eval()
if getattr(tok, "chat_template", None):
    ids = tok.apply_chat_template([{"role": "user", "content": TEXT}], add_generation_prompt=True, tokenize=True,
                                  enable_thinking=False, return_dict=True, return_tensors="pt",
                                  **({"date_string": DATE} if DATE else {}))["input_ids"][0].tolist()
else:
    ids = tok(TEXT)["input_ids"]
print(f"{type(model).__name__}, attn {model.config._attn_implementation}, prompt {len(ids)} tokens", flush=True)


def last_logits(seq):
    if STREAM:
        return model(seq, last_only=True)[0].float()
    return model(input_ids=torch.tensor([seq])).logits[0, -1].float()


def all_logits(seq):
    if STREAM:
        return model(seq)
    return model(input_ids=torch.tensor([seq])).logits[0].to(torch.bfloat16)


eos = set()
for src in (model.config, getattr(model, "generation_config", None)):
    e = getattr(src, "eos_token_id", None) if src is not None else None
    eos |= set(e if isinstance(e, (list, tuple)) else [e] if e is not None else [])
seq = list(ids)
t0 = time.perf_counter()
with torch.inference_mode():
    for _ in range(N_NEW):
        lg = last_logits(seq)
        prev = torch.tensor(seq)
        s = lg[prev]
        lg[prev] = torch.where(s > 0, s / 1.1, s * 1.1)
        seq.append(int(lg.argmax()))
        if seq[-1] in eos:
            break
    logits = all_logits(seq)
print(f"{len(seq)} positions in {time.perf_counter() - t0:.1f}s; continuation {tok.decode(seq[len(ids):])!r}", flush=True)
np.savez(OUT, tokens=np.array(seq, dtype=np.int64), n_prompt=len(ids),
         logits=logits.view(torch.int16).numpy().view(np.uint16))
print("saved", OUT, tuple(logits.shape), flush=True)
if STREAM:
    print(f"lowest available physical memory: {rs.LOW[0]:.2f} GB", flush=True)
print("GEN_REF_DONE", flush=True)
