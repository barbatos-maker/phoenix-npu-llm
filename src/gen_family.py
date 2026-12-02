# phoenix-npu-llm decode engine: model families as data. What differs between the decoder-only
# families the core program already covers is host-side: the names of the config keys and of the weights, matrices
# stored fused, which of the kernel's compile-time switches a family sets, where the RoPE table comes from, and
# scalars the model code applies around the blocks. One table entry per family holds that; gen_spec.Spec reads its
# shapes through it, gen_engine packs weights through Weights and takes cos / sin from Rotary.
#
# An entry (FAMILIES[name], inheriting from its "base"):
#   module       transformers.models.<module>: the family's own RotaryEmbedding class (RoPE scaling variants come
#                with it) and, for families Transformers does not know, the config class to build one from
#   rotary       the name of that RotaryEmbedding class in the module (looked up by name, not searched for)
#   text_config  True: the model's config sits under "text_config" of a multimodal checkpoint's config.json
#   keys         config key aliases per size (first one present wins); "FF" may be a function of the config
#   flags        the kernel switches: postnorm (norms on both sides of a block), gate (per-head attention output
#                gate), qknorm (RMSNorm on each head's q and k)
#   kinds        function(config) -> per layer "full" / "sliding" / "conv" (None: all "full"). "sliding" is the
#                engine's second attention parameter set: its own window (0 = none) and its own RoPE table
#   window       function(config) -> window of the "sliding" layers
#   conv_L       (config key, default) of the short-conv kernel length
#   unsupported  config key -> message: refused when the key is set
#   bias         config key -> roles whose linear layer has a bias when the key is set ("*": always). The bias of
#                role r is stored next to its weight ("....weight" -> "....bias"; a fused matrix has a fused bias).
#                Any other ".bias" tensor under a layer prefix is refused (check_checkpoint): nothing would read it
#   layer        key prefix of layer i; names: role -> key under it; globals: embed / final_norm / lm_head
#                (lm_head: the checkpoint key equal to it or ending in "." + it, which must be unique)
#   fused        role -> (key, scheme): the role is a row range of a fused matrix ("qkv": q | k | v rows,
#                "halves": gate rows | up rows)
#   rope         per_kind: function(config, kind) -> config dict for that kind's rotary class (families with one
#                table per layer type that Transformers does not know); identity: kinds without rotation;
#                partial: config key of the rotated fraction of each head (leading dimensions);
#                max_pos: config key: positions beyond it would change the table or the scores (LongRoPE,
#                position-dependent query scaling), so the cache may not be longer
#   scalars      embed (token row x), att (scores x, instead of 1/sqrt(head)), residual (block outputs x),
#                logits_div (logits /): config keys. Folded on the host: embed into the token row, att into the q
#                weights (or the q-norm weights), residual into the o / down / conv-out weights, logits_div into
#                the final norm's weights
#
# Shape fixes that are not a family's property are applied to every family (Spec): an odd number of query heads
# per KV head gets one zero query head per KV head (zero rows in q, zero columns in o).
import copy
import importlib
import inspect
import math

LT = {"conv": "conv", "full_attention": "full", "sliding_attention": "sliding"}


def _layer_types(c):
    return [LT[t] for t in c["layer_types"]]


def _lfm2_kinds(c):
    if c.get("layer_types"):
        return [LT[t] for t in c["layer_types"]]
    att = c.get("full_attn_idxs")
    att = set(range(c["num_hidden_layers"])) if att is None else set(att)
    return ["full" if i in att else "conv" for i in range(c["num_hidden_layers"])]


def _lfm2_ff(c):  # Lfm2MLP.__init__
    ff = c.get("block_ff_dim") or c["intermediate_size"]
    if c.get("block_auto_adjust_ff_dim", True):
        ff = int(2 * ff / 3)
        mult = c.get("block_ffn_dim_multiplier", 1.0)
        if mult is not None:
            ff = int(mult * ff)
            m = c.get("block_multiple_of", 256)
            ff = m * ((ff + m - 1) // m)
    return ff


def _mistral_kinds(c):
    return ["sliding" if c.get("sliding_window") else "full"] * c["num_hidden_layers"]


def _smollm3_kinds(c):  # SmolLM3Config.__post_init__: a layer without RoPE is the only kind that may have a window
    n = c["num_hidden_layers"]
    nr = c.get("no_rope_layers")
    if nr is None:
        iv = c.get("no_rope_layer_interval", 4)
        nr = [int((i + 1) % iv != 0) for i in range(n)]
    return ["full" if r else "sliding" for r in nr]


def _smollm3_window(c):
    return (c.get("sliding_window") or 0) if c.get("use_sliding_window") else 0


def _kanana2_rope(c, kind):  # modeling_kanana2_tiny._rope_config_for: a Qwen3 rotary class per attention type
    lt = {"full": "full_attention", "sliding": "sliding_attention"}[kind]
    keep = ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings")
    return dict({k: c[k] for k in keep if k in c}, rope_parameters=dict(c["rope_parameters"][lt]))


def _rp(c, key):
    """a RoPE setting: a top-level config key in older configs, inside rope_parameters in newer ones"""
    v = c.get(key)
    return v if v is not None else (c.get("rope_parameters") or {}).get(key)


_KEYS = dict(D=["hidden_size"], FF=["intermediate_size"], NL=["num_hidden_layers"], NH=["num_attention_heads"],
             NKV=["num_key_value_heads"], HD=["head_dim"], V=["vocab_size"], eps=["rms_norm_eps", "norm_eps"],
             tied=["tie_word_embeddings", "tie_embedding"], act=["hidden_act"])
_BIAS = dict(attention_bias="linear-layer biases are not supported", mlp_bias="linear-layer biases are not supported")
_ATT_BIAS = dict(attention_bias=("q", "k", "v", "o"))                     # LlamaAttention and the classes copied from it
_LLAMA_BIAS = dict(_ATT_BIAS, mlp_bias=("w1", "w3", "w2"))                # + LlamaMLP
_ATT = dict(q="self_attn.q_proj.weight", k="self_attn.k_proj.weight", v="self_attn.v_proj.weight",
            o="self_attn.o_proj.weight")

FAMILIES = {
    "llama": dict(
        base=None, module="llama", rotary="LlamaRotaryEmbedding", text_config=False, keys=_KEYS,
        flags=dict(postnorm=False, gate=False, qknorm=False), kinds=None, window=None, conv_L=None,
        unsupported=dict(use_sliding_window="sliding-window configs of this family are not supported"),
        bias=_LLAMA_BIAS, layer="layers.{i}.",
        names=dict(_ATT, in_norm="input_layernorm.weight", mlp_norm="post_attention_layernorm.weight",
                   w1="mlp.gate_proj.weight", w3="mlp.up_proj.weight", w2="mlp.down_proj.weight"),
        globals=dict(embed="embed_tokens.weight", final_norm="norm.weight", lm_head="lm_head.weight"),
        fused={}, rope={}, scalars={}),
    "mistral": dict(base="llama", module="mistral", rotary="MistralRotaryEmbedding", kinds=_mistral_kinds, window=lambda c: c.get("sliding_window") or 0,
                    bias={}),
    # Qwen2 / Qwen2.5 and the models tuned from them (DeepSeek-R1-Distill-Qwen): Llama blocks, q / k / v always
    # with a bias, nothing else with one
    "qwen2": dict(base="llama", module="qwen2", rotary="Qwen2RotaryEmbedding", bias={"*": ("q", "k", "v")}),
    "qwen3": dict(base="llama", module="qwen3", rotary="Qwen3RotaryEmbedding", flags=dict(qknorm=True), bias=_ATT_BIAS,
                  names=dict(q_norm="self_attn.q_norm.weight", k_norm="self_attn.k_norm.weight")),
    "lfm3": dict(
        base="llama", module="lfm3", rotary="Lfm3RotaryEmbedding", flags=dict(postnorm=True, gate=True, qknorm=True),
        kinds=_layer_types, window=lambda c: c.get("sliding_window") or 0, conv_L=("conv_L_cache", 7), unsupported={},
        bias={},
        names=dict(in_norm="operator_norm.weight", post_mix="post_operator_norm.weight", mlp_norm="ffn_norm.weight",
                   post_mlp="post_ffn_norm.weight", w1="feed_forward.w1.weight", w3="feed_forward.w3.weight",
                   w2="feed_forward.w2.weight", conv_in="conv.in_proj.weight", conv_w="conv.conv.weight",
                   conv_out="conv.out_proj.weight", q_norm="self_attn.q_norm.weight", k_norm="self_attn.k_norm.weight",
                   g="self_attn.gate_proj.weight"),
        globals=dict(final_norm="embedding_norm.weight")),
    # LFM2 / LFM2.5: LFM3's short-conv and attention layers without the per-head gate and the post-norms
    "lfm2": dict(
        base="lfm3", module="lfm2", rotary="Lfm2RotaryEmbedding", flags=dict(postnorm=False, gate=False), kinds=_lfm2_kinds, window=None,
        conv_L=("conv_L_cache", 3),
        keys=dict(FF=_lfm2_ff), unsupported=dict(conv_bias="conv biases are not supported"),
        names=dict(post_mix=None, post_mlp=None, g=None, o="self_attn.out_proj.weight",
                   q_norm="self_attn.q_layernorm.weight", k_norm="self_attn.k_layernorm.weight")),
    # SmolLM3: Llama blocks, every fourth layer without RoPE
    "smollm3": dict(base="llama", module="smollm3", rotary="SmolLM3RotaryEmbedding", kinds=_smollm3_kinds, window=_smollm3_window,
                    unsupported={}, rope=dict(identity=("sliding",))),
    # Granite 3.x / 4.1: Llama blocks with four scalars
    "granite": dict(base="llama", module="granite", rotary="GraniteRotaryEmbedding",
                    scalars=dict(embed="embedding_multiplier", att="attention_multiplier",
                                 residual="residual_multiplier", logits_div="logits_scaling")),
    # Kanana-2 1.3B: Qwen3 blocks, window layers with their own RoPE table (not a Transformers model type)
    "kanana2_tiny": dict(base="qwen3", module="qwen3", rotary="Qwen3RotaryEmbedding", kinds=_layer_types, window=lambda c: c.get("sliding_window") or 0,
                         unsupported=dict(_BIAS), bias={}, rope=dict(per_kind=_kanana2_rope)),
    # Phi-3 / Phi-4-mini: q|k|v and gate|up stored fused, RoPE on the leading part of each head
    "phi3": dict(base="llama", module="phi3", rotary="Phi3RotaryEmbedding", keys=dict(HD=[]),
                 unsupported=dict(_BIAS, lm_head_bias="an LM head bias is not supported"), bias={},
                 names=dict(q=None, k=None, v=None, w1=None, w3=None),
                 fused=dict(q=("self_attn.qkv_proj.weight", "qkv"), k=("self_attn.qkv_proj.weight", "qkv"),
                            v=("self_attn.qkv_proj.weight", "qkv"), w1=("mlp.gate_up_proj.weight", "halves"),
                            w3=("mlp.gate_up_proj.weight", "halves")),
                 rope=dict(partial="partial_rotary_factor", max_pos="original_max_position_embeddings")),
    # Ministral 3 (the text decoder of a mistral3 checkpoint): Llama blocks; the query scaling by position is 1
    # below rope_parameters.original_max_position_embeddings
    "ministral3": dict(base="llama", module="ministral3", rotary="Ministral3RotaryEmbedding", text_config=True, kinds=_mistral_kinds,
                       window=lambda c: c.get("sliding_window") or 0, unsupported=dict(_BIAS), bias={},
                       rope=dict(max_pos="original_max_position_embeddings")),
}


def _resolve(name):
    d = FAMILIES[name]
    if d.get("base") is None:
        return copy.copy(d)
    out = _resolve(d["base"])
    for k, v in d.items():
        if k == "base":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("unsupported", "rope", "scalars", "fused", "bias"):
            m = dict(out[k])
            m.update(v)
            out[k] = {a: b for a, b in m.items() if b is not None}
        else:
            out[k] = v
    return out


class Family:
    def __init__(self, name):
        self.name = name
        self.d = _resolve(name)
        for k, v in self.d.items():
            setattr(self, k, v)

    def get(self, c, what, default=None):
        """a size from the config through the family's key aliases"""
        k = self.keys[what]
        if callable(k):
            return k(c)
        for a in k:
            if c.get(a) is not None:
                return c[a]
        return default

    def scalar(self, c, what):
        k = self.scalars.get(what)
        v = c.get(k) if k else None
        return 1.0 if v is None else float(v)

    def max_pos(self, c):
        k = self.rope.get("max_pos")
        return (k(c) if callable(k) else _rp(c, k)) if k else None


def family_of(cfg):
    """(Family, the model's own config dict) from a config.json; ValueError for an unknown model type"""
    t = cfg.get("model_type")
    c = cfg
    if t not in FAMILIES and isinstance(cfg.get("text_config"), dict):
        c = cfg["text_config"]
        t = c.get("model_type")
        if t in FAMILIES and not FAMILIES[t].get("text_config"):
            t = None
    if t not in FAMILIES:
        raise ValueError(f"model type {cfg.get('model_type')!r} is not supported ({', '.join(FAMILIES)})")
    return Family(t), c


def rope_perm(HD, R):
    """partial RoPE on the leading R dimensions of a head (pairs (i, i + R/2)) in the layout the cores rotate
    (pairs (j, j + HD/2)): new position -> original dimension, the same for every head's q and k rows"""
    h, H = R // 2, HD // 2
    rest = list(range(R, HD))
    return list(range(h)) + rest[:H - h] + list(range(h, R)) + rest[H - h:]


class Weights:
    """a model's weights by engine role, in the engine's shapes: a fused matrix split, scalars folded in, zero query
    heads added, q / k rows in the order the cores rotate. A model of a family without any of these gets the
    checkpoint tensors unchanged. bias(): a role's bias through the same row transforms."""

    def __init__(self, spec, get):
        self.s, self.get = spec, get
        self._fused = (None, None)
        self._fusedb = (None, None)

    def has(self, role):
        return role in self.s.fam.names or role in self.s.fam.fused

    def _raw(self, i, role):
        s = self.s
        fz = s.fam.fused.get(role)
        if fz is None:
            return self.get(s.names(i)[role])
        key = s.layer_prefix(i) + fz[0]
        if self._fused[0] != key:
            self._fused = (None, None)
            self._fused = (key, self.get(key))
        a, b = s.fused_rows(fz[1], role)
        return self._fused[1][a:b]

    def _rows(self, W, role):
        """what the family layer does to a role's rows (a matrix, its bias as one column, or a norm vector)"""
        import torch
        s = self.s
        HD = s.HD
        f = s.scale.get(role, 1.0)
        if f != 1.0:
            W = (W.float() * f).to(torch.bfloat16)
        if s.rope_perm is not None and role in ("q", "k", "q_norm", "k_norm"):
            p = torch.tensor(s.rope_perm)
            W = W[p] if W.dim() == 1 else W.reshape(-1, HD, W.shape[1])[:, p].reshape(W.shape)
        if s.NH != s.NH_ckpt and role in ("q", "g"):
            n = 1 if role == "g" else HD  # rows per head
            real, pad = s.NH_ckpt // s.NKV * n, s.NH // s.NKV * n
            Z = torch.zeros(s.NKV, pad, W.shape[1], dtype=W.dtype)
            Z[:, :real] = W.reshape(s.NKV, real, W.shape[1])
            W = Z.reshape(s.NKV * pad, W.shape[1])
        return W

    D_COLS = ("q", "k", "v", "g", "w1", "w3")                         # matrices that read the residual stream
    D_ROWS = ("o", "w2", "in_norm", "mlp_norm", "post_mix", "post_mlp")  # ... that write it; norm vectors over it

    def _wide(self, W, role):
        """zero channels up to the engine's hidden size (Spec.D > Spec.D_ckpt)"""
        import torch
        s = self.s
        if s.D == s.D_ckpt or role not in self.D_COLS + self.D_ROWS:
            return W
        if role in self.D_COLS:
            Z = torch.zeros(W.shape[0], s.D, dtype=W.dtype)
            Z[:, :s.D_ckpt] = W
        else:
            Z = torch.zeros(s.D, *W.shape[1:], dtype=W.dtype)
            Z[:s.D_ckpt] = W
        return Z

    def layer(self, i, role):
        import torch
        s = self.s
        W = self._rows(self._raw(i, role), role)
        if s.NH != s.NH_ckpt and role == "o":  # the zero query heads' columns
            real, pad = s.NH_ckpt // s.NKV * s.HD, s.NH // s.NKV * s.HD
            Z = torch.zeros(W.shape[0], s.NKV, pad, dtype=W.dtype)
            Z[:, :, :real] = W.reshape(W.shape[0], s.NKV, real)
            W = Z.reshape(W.shape[0], s.NKV * pad)
        return self._wide(W, role)

    def bias(self, i, role):
        """role's bias (one value per row of layer(i, role)), or None when its linear layer has none"""
        s = self.s
        if role not in s.bias:
            return None
        fz = s.fam.fused.get(role)
        key = s.bias_name(i, role)
        if fz is None:
            b = self.get(key)
        else:
            if self._fusedb[0] != key:
                self._fusedb = (key, self.get(key))
            a, e = s.fused_rows(fz[1], role)
            b = self._fusedb[1][a:e]
        b = self._rows(b.reshape(-1, 1), role).reshape(-1)
        return self._wide(b, role) if role in self.D_ROWS else b

    def final_norm(self):
        import torch
        w = self.get(self.s.global_names()["final_norm"])
        f = self.s.scale.get("final_norm", 1.0)
        return self._wide(w if f == 1.0 else (w.float() * f).to(torch.bfloat16), "in_norm")

    def done(self):
        self._fused = (None, None)
        self._fusedb = (None, None)


class Rotary:
    """cos / sin per position and layer kind, (n, head size) each in the half-split layout the cores and the prefill
    rotate (pair (j, j + head/2) uses column j), from the family's own HF rotary class"""

    def __init__(self, model_dir, spec):
        from transformers import AutoConfig
        fam = spec.fam
        self.spec, self.rope = spec, fam.rope
        m = fam.module
        mod = importlib.import_module(f"transformers.models.{m}.modeling_{m}")
        cls = getattr(mod, fam.rotary, None)
        if cls is None:
            raise ValueError(f"family {fam.name}: transformers.models.{m}.modeling_{m} has no {fam.rotary} "
                             "(the installed Transformers version names its rotary class differently)")
        self.rots = {}
        if self.rope.get("per_kind"):
            for kind in sorted(set(spec.kinds) - {"conv"}):
                self.rots[kind] = cls(AutoConfig.for_model(m, **self.rope["per_kind"](spec.c, kind)))
        else:
            cfg = AutoConfig.from_pretrained(model_dir)
            if spec.c is not spec.cfg:  # the text model's config inside a multimodal one
                cfg = cfg.text_config
            self.rots[None] = cls(cfg)
        self.takes_type = "layer_type" in inspect.signature(cls.forward).parameters

    def __call__(self, pos, kind):
        import torch
        HD = self.spec.HD
        n = pos.numel()
        if kind not in self.spec.kinds:  # a parameter set no layer uses: the other one's table
            kind = next(k for k in self.spec.kinds if k != "conv")
        if kind in self.rope.get("identity", ()):
            return torch.ones(n, HD), torch.zeros(n, HD)
        rot = self.rots.get(kind, self.rots.get(None))
        lt = {"full": "full_attention", "sliding": "sliding_attention"}[kind]
        kw = dict(layer_type=lt) if self.takes_type else {}
        c, s = rot(torch.zeros(1, 1, 8), position_ids=pos.view(1, -1), **kw)
        c, s = c[0].float(), s[0].float()
        R = c.shape[-1]
        if R == HD:
            return c, s
        # partial RoPE: R leading dimensions rotate, the rest pass through (cos 1, sin 0); see rope_perm
        h, H = R // 2, HD // 2
        C, S = torch.ones(n, HD), torch.zeros(n, HD)
        for o in (0, H):
            C[:, o:o + h] = c[:, :h]
            S[:, o:o + h] = s[:, :h]
        return C, S


def rope_dims(fam, c, HD):
    """rotated leading dimensions of a head (HD = all)"""
    k = fam.rope.get("partial")
    f = (_rp(c, k) if k else None) or 1.0
    return int(HD * f)


def att_scale(fam, c, HD):
    """what the q rows are multiplied by so that the cores' 1/sqrt(head) gives the family's score scale"""
    if not fam.scalars.get("att") or c.get(fam.scalars["att"]) is None:
        return 1.0
    return float(c[fam.scalars["att"]]) * math.sqrt(HD)


def check_checkpoint(spec, shapes):
    """problems (strings) of a checkpoint's {key: shape} against the family's weight names and the shapes the config
    implies; an empty list means every weight the engine will read is there with the expected shape"""
    s = spec
    D, FF, HD = s.D_ckpt, s.FF, s.HD
    nq, nk = s.NH_ckpt * HD, s.NKV * HD
    want = dict(in_norm=(D,), mlp_norm=(D,), post_mix=(D,), post_mlp=(D,), w1=(FF, D), w3=(FF, D), w2=(D, FF),
                q=(nq, D), k=(nk, D), v=(nk, D), o=(D, nq), q_norm=(HD,), k_norm=(HD,), g=(s.NH_ckpt, D),
                conv_in=(3 * D, D), conv_w=(D, 1, s.conv_L), conv_out=(D, D))
    fused = dict(qkv=(nq + 2 * nk, D), halves=(2 * FF, D))
    bad = []

    def need(key, shape):
        if key not in shapes:
            bad.append(f"missing {key}")
        elif tuple(shapes[key]) != tuple(shape):
            bad.append(f"{key} is {tuple(shapes[key])}, expected {tuple(shape)}")

    biases = [k for k in shapes if k.endswith(".bias")]
    for i, kind in enumerate(s.kinds):
        read = set()  # the bias keys of layer i the engine reads
        roles = ["in_norm", "mlp_norm", "w1", "w3", "w2"] + (["post_mix", "post_mlp"] if s.postnorm else [])
        if kind == "conv":
            roles += ["conv_in", "conv_w", "conv_out"]
        else:
            roles += ["q", "k", "v", "o"] + (["q_norm", "k_norm"] if s.qknorm else []) + (["g"] if s.gate else [])
        nm = s.names(i)
        for r in roles:
            fz = s.fam.fused.get(r)
            if fz:
                need(s.layer_prefix(i) + fz[0], fused[fz[1]])
            elif nm[r] is None:
                bad.append(f"layer {i}: the family description has no weight for {r}")
            else:
                need(nm[r], want[r])
            if r in s.bias:
                read.add(s.bias_name(i, r))
                need(s.bias_name(i, r), (fused[fz[1]] if fz else want[r])[:1])
        # a bias the family description does not enable for this layer (an o_proj / down_proj bias, a q / k / v bias
        # without the config key that turns it on, a conv bias): the engine would silently leave it out
        L = s.layer_prefix(i)
        for k in biases:
            if k.startswith(L) and k not in read:
                bad.append(f"{k}: a bias the family description does not read (refused instead of ignored)")
    gn = s.global_names()
    need(gn["embed"], (s.V, D))
    need(gn["final_norm"], (D,))
    if gn["lm_head"]:
        need(gn["lm_head"], (s.V, D))
    return bad
