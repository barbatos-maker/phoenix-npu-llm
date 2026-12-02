# phoenix-npu-llm: small random-weight models of a family with a CPU reference, to test gen_family's table entries on the
# NPU without downloading a model per entry. Each model is built by Transformers' own class of the
# family from a config with the shape feature under test (an odd number of query heads per KV head, the scalar
# multipliers, layers without RoPE, fused matrices with partial RoPE), saved as a normal checkpoint, and run on
# the CPU in bf16: the logits of every position of a random token sequence, in gen_ref.py's file format. Then
#   python gen_run.py --model <dir> [--w8] --ref <dir>\ref.npz --ref-prefill -1
# compares the engine with it, teacher-forced with and without the prefilled prompt.
#
# Random weights at the usual init (std 0.02) give attention scores near zero, i.e. uniform attention that would
# hide a wrong RoPE table or score scale. The q and k weights are therefore scaled up so that the scores have a
# standard deviation of about 3, and the norm weights are drawn from 0.6 .. 1.4.
#   python fam_synth.py [names ...] [--check]    (none = all; models go to synth\<name> next to this script;
#                                                --check: emulation and controls on the models already there)
# Before anything runs on the NPU, emulate() checks the family layer by itself on the CPU, and for each model a
# control switches the feature under test off to show that the check would see it.
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V, T, P = 4096, 56, 24  # vocabulary, sequence length, prompt length of the reference
BASE = dict(vocab_size=V, hidden_act="silu", tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0,
            max_position_embeddings=4096)
MODELS = {
    # Llama-3.2-3B's hidden size and heads (3072, 24 / 8 x 128): wide, and 3 query heads per KV head, which get a
    # zero query head each (also Kanana 1.5, Kanana nano, Phi-4-mini)
    "syn-llama-odd": ("llama", dict(hidden_size=3072, intermediate_size=2048, num_hidden_layers=2,
                                    num_attention_heads=24, num_key_value_heads=8, rms_norm_eps=1e-5)),
    # Granite's four scalars with a logits divisor that is not a power of two, 5 query heads per KV head (the heads
    # of Granite 4.1: 40 / 8 x 64)
    "syn-granite": ("granite", dict(hidden_size=1280, intermediate_size=2048, num_hidden_layers=3,
                                    num_attention_heads=40, num_key_value_heads=8, head_dim=64, rms_norm_eps=1e-5,
                                    embedding_multiplier=12.0, attention_multiplier=0.015625,
                                    residual_multiplier=0.22, logits_scaling=10.0)),
    # SmolLM3: layers 2 and 4 of 4 without RoPE
    "syn-smollm3": ("smollm3", dict(hidden_size=1024, intermediate_size=2048, num_hidden_layers=4,
                                    num_attention_heads=16, num_key_value_heads=4, head_dim=128, rms_norm_eps=1e-6,
                                    no_rope_layers=[1, 0, 1, 0])),
    # Phi-4-mini: fused q|k|v and gate|up, RoPE on the first 0.75 of each head, 3 query heads per KV head
    "syn-phi3": ("phi3", dict(hidden_size=1536, intermediate_size=2048, num_hidden_layers=2, num_attention_heads=12,
                              num_key_value_heads=4, rms_norm_eps=1e-5,
                              rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.75))),
    # Ministral 3's text decoder on its own (YaRN table from the family's class)
    "syn-ministral3": ("ministral3", dict(hidden_size=1024, intermediate_size=2048, num_hidden_layers=2,
                                          num_attention_heads=32, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-5,
                                          rope_parameters=dict(rope_type="yarn", rope_theta=1000000.0, factor=16.0,
                                                               original_max_position_embeddings=16384, beta_fast=32.0,
                                                               beta_slow=1.0, llama_4_scaling_beta=0.1))),
    # linear-layer biases. Qwen2.5-1.5B's heads (12 / 2 x 128: 6 query heads per KV head over 4 cache splits):
    # biases on q, k and v only, as every Qwen2 model has them
    "syn-qwen2": ("qwen2", dict(hidden_size=1536, intermediate_size=2048, num_hidden_layers=3, num_attention_heads=12,
                                num_key_value_heads=2, rms_norm_eps=1e-6)),
    # a Llama config with every bias it can have (q k v o, gate up down); an MLP width of exactly one object, so
    # that the 1 of the down projection's bias object needs an object of its own
    "syn-llama-bias": ("llama", dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=3,
                                     num_attention_heads=32, num_key_value_heads=8, head_dim=64, rms_norm_eps=1e-5,
                                     attention_bias=True, mlp_bias=True)),
    # syn-granite with all biases: they go through the scalar folds (q: attention multiplier, o / down: residual
    # multiplier) and the zero query head's rows
    "syn-granite-bias": ("granite", dict(hidden_size=1280, intermediate_size=2048, num_hidden_layers=3,
                                         num_attention_heads=40, num_key_value_heads=8, head_dim=64, rms_norm_eps=1e-5,
                                         embedding_multiplier=12.0, attention_multiplier=0.015625,
                                         residual_multiplier=0.22, logits_scaling=10.0, attention_bias=True,
                                         mlp_bias=True)),
    # Qwen2.5-0.5B's hidden size and heads (896, 14 / 2 x 64): below the engine's 1024, run with zero channels
    "syn-qwen2-small": ("qwen2", dict(hidden_size=896, intermediate_size=2048, num_hidden_layers=3,
                                      num_attention_heads=14, num_key_value_heads=2, rms_norm_eps=1e-6)),
}
SEEDS = {n: i for i, n in enumerate(sorted(list(MODELS)[:5]))}  # the first five keep the seeds they were built with
SEEDS.update({n: 5 + i for i, n in enumerate(list(MODELS)[5:])})


def build(name):
    from transformers import AutoConfig, AutoModelForCausalLM
    typ, kw = MODELS[name]
    out = os.path.join(HERE, "synth", name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(1234 + SEEDS[name])
    cfg = AutoConfig.for_model(typ, **{**BASE, **kw})
    model = AutoModelForCausalLM.from_config(cfg).eval()
    D = cfg.hidden_size
    HD = getattr(cfg, "head_dim", None) or D // cfg.num_attention_heads
    nq, nk = cfg.num_attention_heads * HD, cfg.num_key_value_heads * HD
    scale = getattr(cfg, "attention_multiplier", None) or HD ** -0.5
    # scores = q . k * scale with q_i, k_i ~ N(0, a^2 0.02^2 D): std = sqrt(HD) a^2 0.02^2 D scale -> 3
    a = math.sqrt(3.0 / (math.sqrt(HD) * 0.02 ** 2 * D * scale))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".bias"):                # below
                continue
            if p.dim() == 1:                       # norm weights
                p.uniform_(0.6, 1.4)
            elif n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(a)
            elif n.endswith("qkv_proj.weight"):
                p[:nq + nk].mul_(a)
        # biases (zero at init): a quarter of the standard deviation their layer's output has for a unit-RMS input
        par = dict(model.named_parameters())
        for n, p in par.items():
            if n.endswith(".bias"):
                w = par[n[:-len("bias")] + "weight"]
                p.normal_(0.0, 0.25 * float(w.std()) * math.sqrt(w.shape[1]))
    model = model.to(torch.bfloat16)
    model.save_pretrained(out, safe_serialization=True)
    g = torch.Generator().manual_seed(99)
    seq = torch.randint(3, V, (T,), generator=g)
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(input_ids=seq[None]).logits[0].to(torch.bfloat16)
    lf = logits.float()
    top2 = lf.topk(2, -1).values
    print(f"SYNTH {name}: {type(model).__name__}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"q/k scaled x{a:.2f}; {T} positions in {time.perf_counter() - t0:.1f}s, logits std {float(lf.std()):.3f}, "
          f"top-1 margin median {float((top2[:, 0] - top2[:, 1]).median()):.3f} -> {out}", flush=True)
    np.savez(os.path.join(out, "ref.npz"), tokens=seq.numpy().astype(np.int64), n_prompt=P,
             logits=logits.view(torch.int16).numpy().view(np.uint16))


# what each model's check is meant to catch, switched off on purpose: the emulation must then be far from the model
def _no_bias(*roles):
    return lambda s: setattr(s, "bias_off", set(roles))


CONTROLS = {"syn-qwen2": ("the q / k / v biases left out", _no_bias("q", "k", "v")),
            "syn-qwen2-small": ("the norms' mean over the padded width instead of the model's own",
                                lambda s: setattr(s, "norm_n", s.D)),
            "syn-llama-bias": [("the q / k / v biases left out", _no_bias("q", "k", "v")),
                               ("the o bias left out", _no_bias("o")),
                               ("the gate / up biases left out", _no_bias("w1", "w3")),
                               ("the down bias left out", _no_bias("w2"))],
            "syn-granite-bias": [("all biases left out", _no_bias("q", "k", "v", "o", "w1", "w3", "w2")),
                                 ("the o / down biases without the residual multiplier", "bias_unscaled")],
            "syn-granite": ("residual multiplier not folded", lambda s: s.scale.pop("o")),
            "syn-smollm3": ("RoPE in every layer", lambda s: setattr(s, "kinds", ["full"] * s.NL)),
            "syn-phi3": ("q / k rows not permuted for the partial RoPE", lambda s: setattr(s, "rope_perm", None)),
            "syn-llama-odd": ("the zero query heads' o columns at the end instead of per KV head", None)}


def emulate(name, control=None):
    """the engine's arithmetic on the CPU in fp32, from the weights as gen_family hands them to the packing code
    (fused matrices split, scalars folded, zero query heads, q / k rows in the cores' rotation layout) and its RoPE
    tables: pre-norm attention blocks only. Agreement with the model's own logits checks the family layer by
    itself, before anything runs on the NPU."""
    import torch.nn.functional as F
    from safetensors.torch import load_file

    import gen_family as gf
    import gen_spec as gs
    d = os.path.join(HERE, "synth", name)
    sd = load_file(os.path.join(d, "model.safetensors"))
    s = gs.Spec(d, list(sd))
    bad = gf.check_checkpoint(s, {k: tuple(v.shape) for k, v in sd.items()})
    assert not bad, bad
    assert not s.has_conv and not s.postnorm and not s.gate
    W = gf.Weights(s, lambda k: sd[k])
    rot = gf.Rotary(d, s)
    if control:
        what, fn = control
        if fn == "bias_unscaled":  # the checkpoint's own o / down biases instead of the folded ones
            bias0 = W.bias
            W.bias = lambda i, role: (sd[s.bias_name(i, role)] if role in ("o", "w2") else bias0(i, role))
        elif fn is not None:
            fn(s)
        else:  # the padded o matrix with its real columns first: heads no longer line up with q
            lay = W.layer

            def wrong(i, role):
                w = lay(i, role)
                if role == "o":
                    real = [h * (s.NH // s.NKV) * s.HD + j for h in range(s.NKV) for j in range(s.NH_ckpt // s.NKV * s.HD)]
                    z = torch.zeros_like(w)
                    z[:, :len(real)] = w[:, real]
                    return z
                return w

            W.layer = wrong
    ref = np.load(os.path.join(d, "ref.npz"))
    toks = torch.from_numpy(ref["tokens"])
    n, HD, half = len(toks), s.HD, s.HD // 2

    def rms(x, w):  # over the hidden size: the mean runs over the model's own channels (zero channels beyond)
        n = getattr(s, "norm_n", s.D_ckpt) if x.shape[-1] == s.D else x.shape[-1]
        return w.float() * (x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / n + s.eps))

    def rope(t, c, sn):
        return t * c[:, None] + torch.cat((-t[..., half:], t[..., :half]), -1) * sn[:, None]

    off = getattr(s, "bias_off", ())

    def lin(h, i, role):
        y = h @ W.layer(i, role).float().t()
        b = W.bias(i, role)
        return y if b is None or role in off else y + b.float()

    x = F.pad(sd[s.global_names()["embed"]][toks].float() * s.embed_scale, (0, s.D - s.D_ckpt))
    for i, kind in enumerate(s.kinds):
        h = rms(x, W.layer(i, "in_norm"))
        q = lin(h, i, "q").view(n, s.NH, HD)
        k = lin(h, i, "k").view(n, s.NKV, HD)
        v = lin(h, i, "v").view(n, s.NKV, HD)
        if s.qknorm:
            q, k = rms(q, W.layer(i, "q_norm")), rms(k, W.layer(i, "k_norm"))
        c, sn = rot(torch.arange(n), kind)
        q, k = rope(q, c, sn), rope(k, c, sn)
        mask = torch.ones(n, n, dtype=torch.bool).tril()
        if kind == "sliding" and s.window:
            mask &= ~torch.ones(n, n, dtype=torch.bool).tril(-s.window)
        a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           attn_mask=mask, scale=HD ** -0.5, enable_gqa=True)[0].transpose(0, 1)
        x = x + lin(a.reshape(n, s.NH * HD), i, "o")
        h = rms(x, W.layer(i, "mlp_norm"))
        x = x + lin(F.silu(lin(h, i, "w1")) * lin(h, i, "w3"), i, "w2")
    lm = sd[s.global_names()["embed"] if s.tied else s.global_names()["lm_head"]].float()
    lg = rms(x, W.final_norm())[:, :lm.shape[1]] @ lm.t()
    rl = torch.from_numpy(ref["logits"].view(np.int16)).view(torch.bfloat16).float()
    cos = F.cosine_similarity(lg.double(), rl.double(), dim=1)
    kl = F.kl_div(torch.log_softmax(lg.double(), -1), torch.log_softmax(rl.double(), -1), log_target=True,
                  reduction="none").sum(-1)
    am = int((lg.argmax(-1) == rl.argmax(-1)).sum())
    if control:
        print(f"CONTROL {name} ({control[0]}): argmax {am}/{n}, cos worst {float(cos.min()):.6f} mean "
              f"{float(cos.mean()):.6f}, KL mean {float(kl.mean()):.5f} -> "
              f"{'the check sees it' if float(cos.min()) < 0.99 else 'NOT SENSITIVE'}", flush=True)
        return
    print(f"EMULATE {name}: {s.describe()}", flush=True)
    print(f"EMULATE {name}: fp32 emulation of the engine's arithmetic vs the model's bf16 logits: argmax {am}/{n}, "
          f"cos worst {float(cos.min()):.6f} mean {float(cos.mean()):.6f}, KL mean {float(kl.mean()):.5f} max "
          f"{float(kl.max()):.5f} -> {'OK' if float(cos.min()) > 0.995 else 'MISMATCH'}", flush=True)


torch.set_num_threads(8)
sys.path.insert(0, HERE)
ONLY_CHECK = "--check" in sys.argv  # the models are there already: emulation and controls only
for nm in ([a for a in sys.argv[1:] if not a.startswith("--")] or list(MODELS)):
    if not ONLY_CHECK:
        build(nm)
    emulate(nm)
    cs = CONTROLS.get(nm, [])
    for c in (cs if isinstance(cs, list) else [cs]):
        emulate(nm, control=c)
print("FAM_SYNTH_DONE", flush=True)
