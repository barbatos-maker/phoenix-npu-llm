# phoenix-npu-llm: a CPU reference that does not hold the model. The whole model in bf16 does not fit this
# PC's free memory from about 3B parameters: Transformers loads a 7 GB checkpoint into 7 GB of private memory, and
# the tools here stop when less than 2.5 GB is available. Stream runs the model layer by layer over the checkpoint
# mapped read-only: one instance of the family's own decoder layer class, whose parameters are pointed at layer i's
# tensors in the map, the family's rotary and norm classes, the embedding rows and the LM head (in row blocks)
# straight from the map. After every few layers the process hands its working set back: clean mapped pages go to
# the standby list, which counts as available memory and is read back without the disk while it lasts.
# The arithmetic is the full model's for families whose layers are all alike and take (hidden_states,
# attention_mask, position_ids, position_embeddings): llama, qwen3, mistral, granite ... On Qwen3-1.7B gen_ref.py
# gets the same tokens and bit-identical logits through Stream as through AutoModelForCausalLM.
#   w8=True: every weight matrix of the layers and the LM head goes through the engine's int8 format first (one bf16
#   scale per row per 64 inputs, values -127..127) and is used as bf16(q * scale): what int8 weights alone cost,
#   without the NPU.
import ctypes
import importlib
import json
import os
import struct
import threading
import time
import warnings

import numpy as np
import torch

LOW = [99.0]
BF = torch.bfloat16


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
        [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                           "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def avail():
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def _guard():
    while True:
        a = avail()
        LOW[0] = min(LOW[0], a)
        if a < 2.5:
            print(f"MEMORY GUARD: available {a:.2f} GB < 2.5 GB -> stopping", flush=True)
            os._exit(3)
        time.sleep(0.25)


def _trim():
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value)


def start_guard():
    threading.Thread(target=_guard, daemon=True).start()


def q8_roundtrip(W):
    """a bf16 matrix through the engine's int8 weight format and back (gen_engine.q8_into's arithmetic)"""
    N, K = W.shape
    wf = W.float().view(N, K // 64, 64)
    s_ = (wf.abs().amax(2).clamp_min(1e-12) / 127.0).to(BF)
    q = torch.round(wf / s_.float()[..., None]).clamp_(-127, 127)
    return (q * s_.float()[..., None]).view(N, K).to(BF)


def q8_bias_general(b):
    """a bias as the int8 format's general rule would store it (alone in its 64 columns: 127 x bf16(|b| / 127)).
    The engine does not do this: it stores a bias exactly (int8 1, the bias as the row's scale); this is the
    comparison case (bias8=True)"""
    s_ = (b.float().abs().clamp_min(1e-12) / 127.0).to(BF)
    return (torch.round(b.float() / s_.float()).clamp_(-127, 127) * s_.float()).to(BF)


class Stream:
    """the model as a function tokens -> logits, layer by layer over the memory-mapped checkpoint (see the header)"""

    def __init__(self, path, w8=False, bias8=False):
        from transformers import AutoConfig
        warnings.filterwarnings("ignore", message=".*non-writable.*")
        self.w8 = w8
        self.bias8 = bias8  # with w8: biases through the general int8 rule too (the engine keeps them exact)
        self.config = cfg = AutoConfig.from_pretrained(path)
        try:
            cfg._attn_implementation = "sdpa"  # what the full model gets by default
        except Exception:
            pass
        mt = cfg.model_type
        mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")

        def pick(suffix):
            return [getattr(mod, n) for n in dir(mod) if n.endswith(suffix) and not n.startswith("_")][0]

        idx = os.path.join(path, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        self.t = {}
        for fn in files:
            fp = os.path.join(path, fn)
            with open(fp, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for k, m in hdr.items():
                if k == "__metadata__":
                    continue
                assert m["dtype"] == "BF16", f"{k}: {m['dtype']} (the stream mode maps bf16 checkpoints)"
                mm = np.memmap(fp, dtype=np.int16, mode="r", offset=8 + n + m["data_offsets"][0], shape=tuple(m["shape"]))
                self.t[k] = torch.from_numpy(mm).view(BF)
        emb = [k for k in self.t if k.endswith("embed_tokens.weight")][0]
        self.p = emb[:-len("embed_tokens.weight")]
        self.E = self.t[emb]
        self.LM = self.E if getattr(cfg, "tie_word_embeddings", True) else self.t["lm_head.weight"]
        self.L = cfg.num_hidden_layers
        self.layer = pick("DecoderLayer")(cfg, 0).to(BF).eval()
        self.rot = pick("RotaryEmbedding")(cfg)
        self.norm = pick("RMSNorm")(cfg.hidden_size, eps=cfg.rms_norm_eps).to(BF).eval()
        self.norm.weight.data = self.t[self.p + "norm.weight"]
        self.attn = getattr(cfg, "_attn_implementation", "?")
        gc = os.path.join(path, "generation_config.json")
        self.generation_config = None
        if os.path.exists(gc):
            from types import SimpleNamespace
            self.generation_config = SimpleNamespace(eos_token_id=json.load(open(gc, encoding="utf-8")).get("eos_token_id"))

    def __call__(self, seq, last_only=False):
        """logits (bf16) of every position of seq, or of the last one only"""
        n = len(seq)
        x = self.E[torch.tensor(seq)][None]
        pos = torch.arange(n)[None]
        pe = self.rot(x, pos)
        mask = torch.full((n, n), torch.finfo(BF).min, dtype=BF).triu(1)[None, None]
        for i in range(self.L):
            for name, par in self.layer.named_parameters():
                w = self.t[f"{self.p}layers.{i}.{name}"]
                if self.w8 and w.dim() == 2:
                    w = q8_roundtrip(w)
                elif self.w8 and self.bias8 and name.endswith(".bias"):
                    w = q8_bias_general(w)
                par.data = w
            x = self.layer(x, attention_mask=mask, position_ids=pos, position_embeddings=pe)
            x = x[0] if isinstance(x, tuple) else x
            if i % 4 == 3:
                _trim()
        h = self.norm(x)[0]
        h = h[-1:] if last_only else h
        V = self.LM.shape[0]
        out = torch.empty(h.shape[0], V, dtype=BF)
        for r0 in range(0, V, 16384):
            w = self.LM[r0:r0 + 16384]
            out[:, r0:r0 + 16384] = torch.nn.functional.linear(h, q8_roundtrip(w) if self.w8 else w)
        _trim()
        return out
