# phoenix-npu-llm decode engine: model description, tuning knobs and the layout plan.
#
# Spec  -- what the model is, read from its HF config.json (sizes, layer kinds, which small ops it has) plus the
#          names of its weights in the checkpoint. Families: lfm3 (short-conv + gated attention, sandwich norms),
#          qwen3 (GQA with q/k norm, pre-norm), llama / mistral (same without q/k norm).
# Tune  -- what can be adjusted for speed or memory without touching the kernels (see TUNE_DOC).
# Plan  -- everything derived from the two: which rows each of the 8 lanes computes, buffer layouts, the order the
#          engine stores each matrix's rows in, and the compile-time constants of the core program (gen_kern.cc).
#
# Hardware shape used by the engine (fixed): 8 lanes = 4 columns x 2, each lane one DDR read channel -> memtile ->
# 2 cores; weights stream as 64 x 64 tiles; every output object is 64 values (32 from each core of the lane).
import json
import math
import os

import gen_family as gf


class NPUFault(RuntimeError):  # an NPU run did not complete; the device must not be used again in this process
    def __init__(self, msg, state=None):
        super().__init__(msg)
        self.state = state

LANES = 8
OBJN = 4096  # bf16 values per streamed object (int8 objects add 128 values of scales: 4224)
CORE_DM = 65536     # data memory of an AIE2 core (the program has its own 16 KB)
CORE_STACK = 0x800  # gen_design gives every core this stack
CORE_CONST = 128    # room for the core program's constant tables (.data / .rodata: up to ~108 bytes with the 24-byte
                    # vexp16 EXP_C table; keep new tables within the 128)

TUNE_DOC = {
    "tmax": "KV cache positions per attention layer (compile-time size; each split may hold up to 1023 blocks of 16)",
    "w8": "1 = int8 weights with a bf16 scale per row per 64 k (half the bytes, decode ~2x faster)",
    "w4": "1 = 4-bit weights (W4A16 g128) for transformer linears and the LM head (w4_lm); matrices with K % 256 != 0 "
    "stay int8 (implies w8=1: the same weight objects of 4224 values, so int4 and int8 matrices share one build)",
    "w4_w2": "with w4: quantize the MLP down projection to int4 (an MLP width FF % 256 == 128 is zero-padded to the "
    "next multiple of 256 in the down projection's input); 0 keeps w2 in int8 as a quality valve (default 1)",
    "w4_lm": "with w4: the LM head in int4 too when the hidden size is a multiple of 256, its top logits recomputed "
    "exactly on the host (w4_lm_topk); 0 keeps the LM head in int8 (default 1)",
    "w4_lm_topk": "with w4_lm: the K highest logits of every step are recomputed on the host from the checkpoint's "
    "bf16 LM head rows and the final normed hidden state the cores send back (default 64; 0 = no rescoring and no "
    "hidden-state transfer: plain int4 logits)",
    "in_depth": "objects buffered per lane between DDR and the memtile (default 4)",
    "core_depth": "objects buffered per core between the memtile and the core (default 2; core memory bound)",
    "split_qkvg / split_out / split_w13 / split_w2 / split_lm": "rows (64-row panels) per lane for that matrix, "
    "8 numbers; default = balanced. qkvg/out/w2 in steps of 1 panel, w13/lm in steps of 2",
    "prefill_rows": "prompt rows per NPU GEMM call in the prefill (multiple of 256)",
    "cpu_rows": "prompt rows per CPU pass in the prefill (bounds the f32 temporaries)",
    "prefill_attn": "f32 or bf16 attention on the CPU in the prefill (f32 is faster on this CPU)",
    "prefetch": "1 = make the next token's instruction stream while the current token runs",
    "batch": "sequences decoded together in one NPU run, 1 or 2: the weights are read once for both, so two "
    "requests share the DDR traffic (gen_server.py runs concurrent requests this way); 2 adds a second program",
    "shared_kv": "with batch=2, attention-only models: 1 = both rows of a batch-2 run use ONE sequence's KV cache "
    "(the state holds one sequence: half the KV memory of batch=2). Row 0 runs token t0 at position t, row 1 a draft "
    "token at t + 1 that attends to row 0's keys / values: a 2-token speculative verify step (Engine.step_verify) "
    "next to the batch-1 program on the same buffers. Same core program and weights as batch=2 (default 0)",
    "sexp": "1 = attention weights through a shorter exp (1e-5 instead of 1e-7 before they are rounded to bf16): with 2 "
    "query heads per core and head size 64 (Llama) decoding at thousands of cached positions gets ~5% faster; "
    "the logits move about as much as bf16 rounding does (default 0: the exact exp)",
    "res32": "the residual stream stays in f32 inside the cores and in the prompt path (rounded to bf16 only where a "
    "norm reads it) instead of being rounded at every add: closer to the exact computation at the same speed, for "
    "+2 bytes per hidden value and sequence of core data memory. Default auto: on when the 64 KB of core data "
    "memory take it, off otherwise; 1 = on (the model is refused if it does not fit), 0 = off",
}


def _ru(x, m):
    return -(-x // m) * m


class Spec:
    """A decoder-only model the engine can run, from its config.json and checkpoint key names. What is specific to
    the model's family (config keys, weight names, kernel switches, RoPE, scalars) comes from gen_family's table."""

    def __init__(self, model_dir, keys=None):
        self.dir = model_dir
        c0 = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        self.cfg = c0
        self.fam, c = gf.family_of(c0)
        self.c = c                                   # the text model's own config (a multimodal one nests it)
        fam = self.fam
        self.arch = fam.name
        self.D = fam.get(c, "D")
        self.FF = fam.get(c, "FF")
        self.NL = fam.get(c, "NL")
        self.NH = fam.get(c, "NH")
        self.NKV = fam.get(c, "NKV") or self.NH
        self.HD = fam.get(c, "HD") or self.D // self.NH
        self.V = fam.get(c, "V")
        self.eps = fam.get(c, "eps") or 1e-6
        self.tied = bool(fam.get(c, "tied", True))
        self.act = fam.get(c, "act", "silu")
        problems = [msg for k, msg in fam.unsupported.items() if c.get(k)]
        if problems:
            raise ValueError("this model does not fit the engine: " + "; ".join(dict.fromkeys(problems)))
        self.kinds = fam.kinds(c) if fam.kinds else ["full"] * self.NL
        self.window = (fam.window(c) if fam.window else 0) if "sliding" in self.kinds else 0
        self.conv_L = c.get(fam.conv_L[0], fam.conv_L[1]) if fam.conv_L else 0
        self.postnorm, self.gate, self.qknorm = fam.flags["postnorm"], fam.flags["gate"], fam.flags["qknorm"]
        self.has_conv = "conv" in self.kinds
        self.has_sliding = "sliding" in self.kinds
        # a hidden size below the engine's 1024 (every lane needs two panels of every matrix): zero channels up to
        # 1024. D is the engine's width from here on; the norms' mean still runs over the model's own D_ckpt values
        # (the added channels stay exactly zero: zero embedding columns, zero rows in every matrix that writes the
        # residual stream), which the core program gets as a constant (GK_DN)
        self.D_ckpt = self.D
        if self.D < 1024 and not self.has_conv:
            self.D = 1024
        # linear layers with a bias (roles), and the engine's matrices they belong to: a biased matrix is stored
        # with one more object of input columns whose first column is the bias (the cores' input there is 1)
        self.bias = {r for k, roles in fam.bias.items() if k == "*" or c.get(k) for r in roles}
        self.bias_mats = {m for m, roles in self.BIAS_MATS.items() if self.bias & set(roles)}
        # an odd number of query heads per KV head: one zero query head per KV head (zero rows in q, zero columns
        # in o), so that each of the lane's two cores takes half of them. NH is the engine's count from here on
        self.NH_ckpt = self.NH
        if self.NH % self.NKV == 0 and (self.NH // self.NKV) % 2:
            self.NH += self.NKV
        # scalars the family applies around its blocks, folded into weights (gen_family.Weights) or the token row
        self.embed_scale = fam.scalar(c, "embed")
        res, att = fam.scalar(c, "residual"), gf.att_scale(fam, c, self.HD)
        self.scale = {"q_norm" if self.qknorm else "q": att, "o": res, "w2": res,
                      "final_norm": 1.0 / fam.scalar(c, "logits_div")}
        if self.has_conv:
            self.scale["conv_out"] = res
        self.scale = {k: v for k, v in self.scale.items() if v != 1.0}
        rd = gf.rope_dims(fam, c, self.HD)
        self.rope_perm = gf.rope_perm(self.HD, rd) if rd != self.HD else None
        self.max_pos = fam.max_pos(c)                # None: no limit from the position scheme
        self.keys = keys
        self.prefix = ""
        if keys is not None:
            emb = [k for k in keys if k.endswith(fam.globals["embed"])]
            assert emb, "no embed_tokens in the checkpoint"
            self.prefix = emb[0][: -len(fam.globals["embed"])]
        # the untied LM head's checkpoint key: a multimodal checkpoint may prefix it ("language_model.lm_head.weight")
        self.lm_head = self.find_lm_head(keys) if keys is not None and not self.tied else fam.globals["lm_head"]
        self.check()

    # ---- weight names (relative to the checkpoint prefix) ----
    ROLES = ("in_norm", "post_mix", "mlp_norm", "post_mlp", "w1", "w3", "w2", "conv_in", "conv_w", "conv_out",
             "q", "k", "v", "o", "q_norm", "k_norm", "g")
    BIAS_MATS = dict(qkv=("q", "k", "v", "g"), o=("o",), w13=("w1", "w3"), w2=("w2",))  # matrix -> roles in it

    def layer_prefix(self, i):
        return self.prefix + self.fam.layer.format(i=i)

    def names(self, i):
        """per-layer role -> checkpoint key; None if the model has no such weight of its own (absent, or a part of
        a fused matrix: gen_family.Weights reads those)"""
        L = self.layer_prefix(i)
        return {r: (L + self.fam.names[r] if r in self.fam.names else None) for r in self.ROLES}

    def bias_name(self, i, role):
        """checkpoint key of a role's bias: next to its weight (a fused matrix has a fused bias)"""
        fz = self.fam.fused.get(role)
        w = self.layer_prefix(i) + (fz[0] if fz else self.fam.names[role])
        assert w.endswith(".weight"), w
        return w[:-len("weight")] + "bias"

    def fused_rows(self, scheme, role):
        """row range of a role inside a fused matrix of the checkpoint"""
        nq, nk = self.NH_ckpt * self.HD, self.NKV * self.HD
        if scheme == "qkv":
            return {"q": (0, nq), "k": (nq, nq + nk), "v": (nq + nk, nq + 2 * nk)}[role]
        if scheme == "halves":
            return {"w1": (0, self.FF), "w3": (self.FF, 2 * self.FF)}[role]
        raise ValueError(scheme)

    def find_lm_head(self, keys):
        """the one checkpoint key equal to the family's LM head name or ending in "." + it (the name itself when
        none is: check_checkpoint reports it missing); ValueError when several are"""
        g = self.fam.globals["lm_head"]
        hits = sorted(k for k in keys if k == g or k.endswith("." + g))
        if len(hits) > 1:
            raise ValueError(f"this model does not fit the engine: {len(hits)} LM head weights in the checkpoint "
                             f"({', '.join(hits)}), which one to use is ambiguous")
        return hits[0] if hits else g

    def global_names(self):
        p, g = self.prefix, self.fam.globals
        return dict(embed=p + g["embed"], final_norm=p + g["final_norm"], lm_head=None if self.tied else self.lm_head)

    # ---- what the engine needs from the shapes ----
    def check(self):
        D, HD = self.D, self.HD
        problems = []
        if HD not in (64, 128):
            problems.append(f"head size {HD} (the attention kernels take 64 or 128)")
        if self.NKV not in (1, 2, 4, 8):
            problems.append(f"{self.NKV} KV heads (needs 1, 2, 4 or 8: one KV head per lane group)")
        if self.NH % self.NKV or (self.NH // self.NKV) % 2:
            problems.append(f"{self.NH} query heads / {self.NKV} KV heads (each KV head's query heads split over 2 cores)")
        dmax = OBJN // 2 if self.postnorm else OBJN
        if D % 128 or D > dmax:
            problems.append(f"hidden size {D} (multiple of 128, at most {dmax}: the input vector is one streamed object"
                            + (", and with norms on both sides of a block two norm-weight vectors share one)"
                               if self.postnorm else ")"))
        if D < 1024:
            problems.append(f"hidden size {D} (at least 1024: each of the 8 lanes computes at least two 64-row panels "
                            "of every matrix)")
        if self.FF % 128:
            problems.append(f"intermediate size {self.FF} (multiple of 128)")
        if self.FF < 1024:
            problems.append(f"intermediate size {self.FF} (at least 1024: every lane gets gate / up rows)")
        if self.NH * HD > 4096:
            problems.append("attention width above 4096")
        if self.has_conv and D % 1024:
            problems.append("short-conv layers need a hidden size multiple of 1024 (64-channel units per core)")
        if self.act not in ("silu", "swish"):
            problems.append(f"MLP activation {self.act} (only SiLU-gated MLPs)")
        if self.bias and self.has_conv:
            problems.append("linear-layer biases in a model with short-conv layers")
        if problems:
            raise ValueError("this model does not fit the engine: " + "; ".join(problems))

    def describe(self):
        extra = ""
        if self.D != self.D_ckpt:
            extra += f", {self.D - self.D_ckpt} zero channels added to the model's {self.D_ckpt}"
        if self.NH != self.NH_ckpt:
            extra += f", {self.NH - self.NH_ckpt} zero query heads added"
        if self.rope_perm is not None:
            extra += f", RoPE on {gf.rope_dims(self.fam, self.c, self.HD)} of {self.HD} head dimensions"
        if self.bias:
            extra += ", biases on " + " ".join(r for r in self.ROLES if r in self.bias)
        if self.scale or self.embed_scale != 1.0:
            sc = dict(self.scale, **({"embed": self.embed_scale} if self.embed_scale != 1.0 else {}))
            extra += ", scalars folded: " + " ".join(f"{k} x{v:.6g}" for k, v in sc.items())
        return (f"{self.arch}: hidden {self.D}, MLP {self.FF}, {self.NL} layers "
                f"({self.kinds.count('conv')} conv, {self.kinds.count('full')} full, {self.kinds.count('sliding')} sliding"
                f"{f' window {self.window}' if self.window else ''}), heads {self.NH}/{self.NKV} x {self.HD}, vocab {self.V}, "
                f"{'post-norms, ' if self.postnorm else ''}{'gate, ' if self.gate else ''}{'q/k norm, ' if self.qknorm else ''}"
                f"{'tied' if self.tied else 'untied'} embeddings" + extra)


class Tune:
    DEFAULTS = dict(tmax=4096, w8=0, w4=0, w4_w2=1, w4_lm=1, w4_lm_topk=64, in_depth=4, core_depth=2, split_qkvg=None,
                    split_out=None,
                    split_w13=None, split_w2=None, split_lm=None, kv_splits=None, prefill_rows=2048, cpu_rows=2048,
                    prefill_attn="f32", prefetch=1, batch=1, sexp=0, res32=None, shared_kv=0)

    def __init__(self, **kw):
        for k, v in self.DEFAULTS.items():
            setattr(self, k, kw.pop(k, v))
        # res32: None = auto until a Plan decides (Plan writes 0 or 1 back, so every later use and the compile key agree)
        self.res32 = None if self.res32 in (None, "auto") else int(self.res32)
        # w4 runs on the int8 engine (same object size, int8 LM head), so it always comes with w8
        self.w4, self.w4_w2 = int(self.w4), int(self.w4_w2)
        self.w4_lm, self.w4_lm_topk = int(self.w4_lm), int(self.w4_lm_topk)
        if self.w4_lm_topk < 0:
            raise ValueError(f"w4_lm_topk={self.w4_lm_topk} (0 = no rescoring, or the number of top logits to recompute)")
        if self.w4:
            self.w8 = 1
        self.shared_kv = int(self.shared_kv)
        if self.shared_kv not in (0, 1):
            raise ValueError(f"shared_kv={self.shared_kv} (0 or 1)")
        if kw:
            raise ValueError(f"unknown tuning knobs: {sorted(kw)} (known: {sorted(self.DEFAULTS)})")

    @classmethod
    def parse(cls, items, **base):
        """['name=value', ...] from the command line; lists as 6,6,6,6,8,8,8,8"""
        kw = dict(base)
        for it in items or []:
            k, v = it.split("=", 1)
            if "," in v:
                kw[k] = [int(x) for x in v.split(",")]
            elif v.lstrip("-").isdigit():
                kw[k] = int(v)
            else:
                kw[k] = v
        return cls(**kw)

    def as_dict(self):
        # batch=1, sexp=0, shared_kv=0, w4=0 and (with w4) w4_w2=1, w4_lm=1, w4_lm_topk=64 left out: the plan (and its
        # compile cache key) stays what it was before those knobs; w4_w2 / w4_lm are left out without w4 and
        # w4_lm_topk without w4 and w4_lm (they change nothing then); res32 left out only while it is still auto (a
        # Plan has not decided yet). What is left out is rebuilt as its default, which gives the same plan
        return {k: getattr(self, k) for k in self.DEFAULTS
                if not (k == "batch" and int(self.batch) == 1) and not (k == "sexp" and not int(self.sexp))
                and not (k == "shared_kv" and not self.shared_kv)
                and not (k == "w4" and not self.w4) and not (k == "w4_w2" and (not self.w4 or self.w4_w2 == 1))
                and not (k == "w4_lm" and (not self.w4 or self.w4_lm == 1))
                and not (k == "w4_lm_topk" and (not self.w4 or not self.w4_lm or self.w4_lm_topk == 64))
                and not (k == "res32" and self.res32 is None)}


def unfit(msg):
    raise ValueError("this model does not fit the engine: " + msg)


def split_lanes(total, step, given=None, name=""):
    """total panels over the 8 lanes in multiples of step, as even as possible (more on the later lanes)"""
    if given is not None:
        assert len(given) == LANES and sum(given) == total and all(g % step == 0 and g > 0 for g in given), \
            f"{name}: {given} must be {LANES} positive multiples of {step} summing to {total}"
        return list(given)
    units = total // step
    assert units * step == total and units >= LANES, f"{name}: {total} panels cannot be split in steps of {step}"
    base, extra = divmod(units, LANES)
    return [(base + (1 if l >= LANES - extra else 0)) * step for l in range(LANES)]


def starts(pl):
    return [sum(pl[:i]) for i in range(len(pl) + 1)]


class Plan:
    """Layouts and compile-time constants for one (Spec, Tune)."""

    def __init__(self, spec: Spec, tune: Tune):
        res32 = tune.res32
        try:
            self._layout(spec, tune)
        except Exception:
            tune.res32 = res32  # a refused plan leaves the tune as it came (auto stays auto)
            raise

    def _layout(self, spec, tune):
        s, t = spec, tune
        self.spec, self.tune = s, t
        self.w4 = int(t.w4)
        self.w8 = 1 if self.w4 else int(t.w8)
        self.OBJ = OBJN + 128 if self.w8 else OBJN
        self.KPO = 128 if self.w8 else 64  # k per weight object (int8 / bf16; an int4 matrix: 256, see kpo)
        D, FF, HD = s.D, s.FF, s.HD
        self.QPK = s.NH // s.NKV                    # query heads per KV head
        self.QPC = self.QPK // 2                    # query heads per core
        self.S = t.kv_splits or LANES // s.NKV      # lanes (cache splits) per KV head
        if s.NKV * self.S != LANES:
            unfit(f"{s.NKV} KV heads x {self.S} cache splits (kv_splits) must be the {LANES} lanes")
        # gen_kern.cc #error guards: refuse here at Plan time instead of at the C++ compile
        if self.S > 4:
            unfit(f"{self.S} cache splits per KV head (kv_splits, at most 4: the o_proj combine keeps 2 S + 1 "
                  "vectors of split state on the 2 KB core stack)")
        if self.QPC > 8:
            unfit(f"{s.NH} query heads over {s.NKV} KV heads = {self.QPK} per KV head, {self.QPC} per core (at most "
                  "8 per core: the softmax state holds m l of at most 8 heads per core)")
        self.QD = s.NH * HD                         # attention output width (o_proj input)
        self.GRP = _ru(self.QPK * HD + 2 * HD + (self.QPK if s.gate else 0), 128)  # q|k|v|g rows per KV head
        # w4: which matrices are int4 (g128). An int4 object holds two 128-k groups (256 k) in the same 4224 values
        # as an int8 object (per group and core half: 32 rows x 128 k packed in 2048 bytes, then 32 bf16 scales), so
        # a matrix is int4 only when its input width is whole 256-k objects. The conv matrices stay int8; w4_w2=0
        # keeps the down projection in int8 too, w4_lm=0 the LM head.
        # FF_W2: the down projection's input width without its bias object. An int4 down projection whose MLP width
        # is 128 short of a multiple of 256 (Kanana-2: 5760) reads FF_W2 = FF + 128 inputs: zero weight columns, and
        # zero activations behind the FF that gate/up write (the host keeps them zero in M; the prompt path pads its
        # input). The last 128-k group is then all zeros on both sides: quant_groups gives it scale 0 and q 0, so it
        # adds exactly 0. Gate/up and everything else keep FF
        self.FF_W2 = _ru(FF, 256) if self.w4 and int(t.w4_w2) else FF
        self.W4M = dict(
            qkv=int(bool(self.w4 and D % 256 == 0)),
            o=int(bool(self.w4 and self.QD % 256 == 0)),
            w13=int(bool(self.w4 and D % 256 == 0)),
            w2=int(bool(self.w4 and int(t.w4_w2) and self.FF_W2 % 256 == 0)),
            conv1=0, conv2=0,
            lm=int(bool(self.w4 and int(t.w4_lm) and D % 256 == 0)),
        )
        # an int4 LM head: the host recomputes the LM_TOPK highest logits exactly (gen_engine.Engine.logits) from the
        # final normed hidden state, which the cores keep before they quantize it and lane 0 sends to the H region of
        # each sequence's activations after the logits (HDRAIN: one more core phase and one more drain)
        self.LM_TOPK = int(t.w4_lm_topk) if self.W4M["lm"] else 0
        self.HDRAIN = int(self.LM_TOPK > 0)
        # every matrix of the decode program int4 (no conv matrices, nothing left in int8): the core program drops its
        # int8 GEMV branch (gen_kern.cc GK_W4_ALL)
        self.W4_ALL = int(bool(self.w4 and not s.has_conv and all(self.W4M[m] for m in ("qkv", "o", "w13", "w2", "lm"))))
        # a biased matrix: one more object of input columns (kpo of them) per panel, the bias in its first column
        self.KB = {m: (self.kpo(m) if m in s.bias_mats else 0) for m in s.BIAS_MATS}
        self.K_QKV, self.K_O, self.K_W13, self.K_W2 = D + self.KB["qkv"], self.QD + self.KB["o"], D + self.KB["w13"], \
            self.FF_W2 + self.KB["w2"]
        assert self.GRP <= OBJN
        if s.NKV * self.GRP < 1024:
            unfit(f"{s.NKV} KV heads x {self.GRP} q/k/v rows each = {s.NKV * self.GRP} rows (at least 1024: every lane "
                  "computes at least two 64-row panels of the q/k/v matrix)")
        # the prompt path (gen_engine.Prefill) asserts these too; refusing here stops such a shape before any
        # compile or weight load instead of at the first long prompt
        if D % 256:
            unfit(f"hidden size {D} (multiple of 256: the prefill GEMM computes 256 output columns at a time)")
        if (s.NKV * self.GRP) % 256:
            unfit(f"{s.NKV} KV heads x {self.GRP} q/k/v rows each = {s.NKV * self.GRP} rows (multiple of 256: the "
                  "prefill GEMM computes 256 output columns at a time)")
        if int(t.prefill_rows) <= 0 or int(t.prefill_rows) % 256:
            unfit(f"prefill_rows={t.prefill_rows} (a positive multiple of 256: the prefill GEMM takes 256 prompt rows "
                  "at a time)")
        if int(t.cpu_rows) <= 0:
            unfit(f"cpu_rows={t.cpu_rows} (must be positive: the prefill CPU pass needs at least one row)")
        self.Vp = _ru(s.V, 64 * 2 * LANES)          # vocab padded to whole panel pairs on every lane
        self.HC = HD // 64                          # 64-value chunks per head
        self.BP = OBJN // (2 * HD)                  # cached positions per KV block object (16 or 32)
        self.APL = 128 * (self.QPC * self.HC + 1)   # attention partials per lane: o units + [m l] unit
        self.AP = LANES * self.APL
        self.NAP = -(-self.AP // OBJN)
        self.AP_LAST = self.AP - OBJN * (self.NAP - 1)
        self.NCOPY2 = -(-self.K_W2 // OBJN)         # objects carrying the w2 input (and the 1 of its bias object)
        # per-lane panels (64 rows) of each matrix
        self.P_CONV1 = [3 * D // (64 * LANES)] * LANES if s.has_conv else [2] * LANES  # [B|C|x] of the lane's channels
        self.P_QKVG = split_lanes(s.NKV * self.GRP // 64, 1, t.split_qkvg, "split_qkvg")
        self.P_OUT = split_lanes(D // 64, 1, t.split_out, "split_out")
        self.P_W13 = split_lanes(2 * FF // 64, 2, t.split_w13, "split_w13")
        self.P_W2 = split_lanes(D // 64, 1, t.split_w2, "split_w2")
        self.P_LM = split_lanes(self.Vp // 64, 2, t.split_lm, "split_lm")
        if s.has_conv:
            assert self.P_CONV1[0] % 2 == 0 and 3 * D // LANES <= OBJN
        # one layer's weights (bf16 elements): the MLP at the same offsets in both kinds
        O = self.OBJ
        mat = self.mat
        # norm objects. Sandwich-norm models: [post-norm of the previous op | input norm], D values each, so D <= 2048.
        # Pre-norm models: the input-norm weights alone at offset 0 (D up to 4096). NORM_IN is where they start
        self.NORM_IN = D if s.postnorm else 0
        self.W_NORM_IN = 0
        self.W_NORM_FFN = O                 # the mixer's post-norm and the MLP norm, same format
        self.W_MISC = 2 * O                 # conv: 8 lanes x [taps][lane channels]; attention: [q_norm | k_norm]
        self.W_W13 = self.W_MISC + (LANES * O if s.has_conv else O)
        self.W_W2 = self.W_W13 + mat(2 * FF, self.K_W13, "w13")
        self.W_MAT1 = self.W_W2 + mat(D, self.K_W2, "w2")
        self.W_MAT2_CONV = self.W_MAT1 + mat(3 * D, D, "conv1")
        self.W_MAT2_ATT = self.W_MAT1 + mat(s.NKV * self.GRP, self.K_QKV, "qkv")
        self.W_SIZE = {"conv": self.W_MAT2_CONV + mat(D, D, "conv2"), "full": self.W_MAT2_ATT + mat(D, self.K_O, "o")}
        self.W_SIZE["sliding"] = self.W_SIZE["full"]
        self.W_LM = O                       # after the final norm's object (same format)
        self.W_SIZE_LM = self.W_LM + mat(self.Vp, D, "lm")
        # layers in WA (first half) and WB (rest)
        self.SPLIT = (s.NL + 1) // 2
        self.woff, acc = [], [0, 0]
        for i, k in enumerate(s.kinds):
            b = 0 if i < self.SPLIT else 1
            self.woff.append(acc[b])
            acc[b] += self.W_SIZE[k]
        self.WAN = self.WBN = max(acc)
        # activations (bf16 elements), each region on a 4096 boundary; object reads may run past a region
        # (H, the final normed hidden state for the host's top-K rescoring, only with HDRAIN: behind the rest, so the
        # other regions stay where they are)
        lay, pos = {}, 0
        for name, n in (("F", D), ("PAR", 2 * O), ("BCX", 3 * D if s.has_conv else 0), ("Y", D), ("O", D),
                        ("M", self.K_W2),  # the MLP activations (FF, zeros up to FF_W2; with a down-projection bias a
                        #                    1 behind them: host)
                        ("QKV", s.NKV * self.GRP), ("AP", self.AP), ("LOG", 2 * self.Vp)  # logits: f32
                        ) + ((("H", D),) if self.HDRAIN else ()):
            lay[name] = pos
            pos += _ru(max(n, 1), OBJN)
        self.A = lay
        self.A_PAR_S = lay["PAR"] + O
        self.B = int(t.batch)
        if s.has_conv and s.gate and self.w8:
            unfit("int8 on a short-conv model with an attention output gate exceeds the 16 KB core program memory "
                  "with the integer GEMV path; use bf16")
        assert self.B in (1, 2), "batch: 1 or 2 sequences (core data memory)"
        # shared_kv: the two rows of a batch-2 run are one sequence at positions t and t + 1 (a 2-token verify step),
        # so the state holds ONE sequence (NSEQ) and kv_off gives both rows the same cache. ACT keeps a region per row.
        # Refused for short-conv models: a conv state is a running summary, row 1 would need row 0's updated state
        # inside the same layer (an attention row reads row 0's new key / value back from DDR, see gen_design)
        self.SHKV = int(t.shared_kv)
        if self.SHKV and self.B != 2:
            unfit(f"shared_kv=1 with batch={self.B} (shared_kv needs batch=2: two rows of one sequence per run)")
        if self.SHKV and s.has_conv:
            unfit(f"shared_kv=1 on a model with short-conv layers ({s.kinds.count('conv')} of {s.NL}): a conv state "
                  "cannot be shared by two positions of one run; use shared_kv=0")
        self.NSEQ = 1 if self.SHKV else self.B  # sequences of recurrent state (KV caches, conv states)
        self.ACTS = pos                 # one sequence's activations; sequence b at b * ACTS (b = 0: the batch-1 layout)
        self.ACTN = self.B * pos + O
        # recurrent state: conv states then KV caches
        self.CONV = [i for i, k in enumerate(s.kinds) if k == "conv"]
        self.ATT = [i for i, k in enumerate(s.kinds) if k != "conv"]
        self.CONV_STN = LANES * O
        self.KVN = s.NKV * t.tmax * 2 * HD
        self.ST_KV = len(self.CONV) * self.CONV_STN
        self.STS = self.ST_KV + len(self.ATT) * self.KVN  # one sequence's state; sequence b at b * STS
        self.STN = self.NSEQ * self.STS + O  # (+ O: the int8 kv_taps over-read behind the last sequence)
        # core buffers. Batched (B = 2): xl holds B inputs side by side (stride XS: D, QD or one K slice of FF), the
        # down projection runs in W2S K slices (2 to 4, W2KT[h] K tiles each, the bias object at the end of the last)
        # so its inputs fit, the row sums of the earlier slices wait in scr (PA), and the B output units of a panel
        # group are staged in scr before they go out
        B = self.B
        auto32 = t.res32 is None                 # auto: f32 residual if the core data memory takes it (checked below)
        # batched: the sequences' GEMV inputs sit XS_* apart in xl; an input with a bias object is that much longer
        # (one sequence: the 1 goes where the previous output or the attention partials were, which are used up)
        self.XS_D = D + (max(self.KB["qkv"], self.KB["w13"]) if B > 1 else 0)
        self.XS_QD = self.QD + (self.KB["o"] if B > 1 else 0)
        self.XL_V = _ru(B * self.XS_D, 64)
        self.XL_AP = _ru(B * self.XS_QD, 64)
        qpc = self.QPC
        a_o = 256 + qpc * HD + HD + HD + 32
        # conv scratch: B | C | x | the state's L-1 slots | y | the new state, each the core's D/16 channels
        self.SCRN = max(_ru((2 * s.conv_L + 2) * D // 16, 64) if s.has_conv else 0,
                        _ru(a_o + max(qpc * HD, 2 * HD) + 2 * qpc * HD + 32 + 4 * 32, 64))  # .. | m l | 4 score vectors
        self.PW2MAX = max(self.P_W2)
        self.SCR_STG = 0                         # B staged output units (32 values each; LM: 2 per panel, B * 64)
        self.SCR_PA = _ru(B * 64, 64)            # f32 [B][PW2MAX panels][32 rows] (bf16 offset)
        if B > 1:
            self.SCRN = max(self.SCRN, _ru(self.SCR_PA + 2 * B * self.PW2MAX * 32, 64))
        assert t.tmax % self.BP == 0
        if s.max_pos and t.tmax > s.max_pos:
            unfit(f"a cache of {t.tmax} positions: this family's position scheme changes beyond {s.max_pos} positions "
                  f"(LongRoPE factors or position-dependent query scaling); use tmax <= {s.max_pos}")
        if B == 1:
            if auto32:
                t.res32 = 1
            self.W2S = 1
            self.W2KT = [self.kt(self.K_W2, "w2")]
            self.XS_FF = FF
            self._set_part()
            self.XRN = B * D * (2 if int(t.res32) else 1)  # residual stream per core (bf16-sized slots)
            self.XLN = _ru(max(OBJN * self.NCOPY2, self.XL_AP + self.AP, self.XL_V + D, self.QD, D), 64)
            cd = self.core_data()
            if cd["total"] > CORE_DM and auto32:  # does not fit with the f32 residual: this build keeps it in bf16
                t.res32 = 0
                self.XRN = B * D
                cd = self.core_data()
        else:
            # every (res32, W2S) pair whose slices fit one object each, in order of preference: f32 residual first,
            # then fewer K slices (fewer passes); the first pair whose core data memory fits is taken
            w2s_opts = [(w2s, kts) for w2s in (2, 3, 4) for kts in [self._w2_slices(w2s)] if kts]
            if not w2s_opts:
                unfit(f"two sequences per run (batch=2): even split in 4 K slices, the MLP width ({FF}"
                      + (", and the input of its bias object" if self.KB["w2"] else "") + f") does not fit one object "
                      f"of {OBJN} values per slice; this model runs one sequence per run (batch=1)")
            r32_opts = (1, 0) if auto32 else (int(t.res32),)
            tried = []
            for cand in [(r32, w2s, kts) for r32 in r32_opts for w2s, kts in w2s_opts]:
                self._set_w2(*cand)
                cd = self.core_data()
                if cd["total"] <= CORE_DM:
                    break
                tried.append((cd["total"], cand))
            else:  # nothing fits: report the smallest shape of the last residual choice
                self._set_w2(*min((tc for tc in tried if tc[1][0] == r32_opts[-1]), key=lambda tc: tc[0])[1])
                cd = self.core_data()
        assert self.XLN >= 32 * HD, "the current token's k / v go through a 16-position block in the core input buffer"
        self.res32 = int(t.res32)
        if cd["total"] > CORE_DM:
            hint = (f"; core_depth=1 would free {self.OBJ * 2 * (int(t.core_depth) - 1)} bytes" if int(t.core_depth) > 1
                    and cd["total"] - self.OBJ * 2 * (int(t.core_depth) - 1) <= CORE_DM else "")
            unfit(f"core data memory: this shape needs {cd['total']} of {CORE_DM} bytes per core ("
                  + ", ".join(f"{k} {v}" for k, v in cd.items() if k != "total") + ")" + hint)

    def core_data(self):
        """bytes of one core's 64 KB data memory, as the linker places them (checked against the link scripts of the
        TinyLlama int8 two-sequence build and the LFM3 bf16 build: 53,248 and 45,440 bytes of buffers and stack, plus
        0 - 84 bytes of constants): the input FIFO (core_depth objects), the two 32-value output units, xl, the
        residual stream (f32 with res32: twice the bytes), the f32 part buffer (PARTN floats: bf16 keeps 32 x 16
        accumulators per sequence; int8 keeps 4 x 16 accumulators for either batch plus the activation scales),
        scratch, the state words, the stack"""
        d = dict(input_fifo=int(self.tune.core_depth) * self.OBJ * 2, output_fifo=2 * 32 * 2, xl=self.XLN * 2,
                 residual=self.XRN * 2, accumulators=self.PARTN * 4, scratch=self.SCRN * 2,
                 state_words=32 * 4, stack=CORE_STACK, constants=CORE_CONST)
        d["total"] = sum(d.values())
        return d

    def conv_off(self, i, b=0):
        assert 0 <= b < self.B, b
        return (0 if self.SHKV else b) * self.STS + self.CONV.index(i) * self.CONV_STN

    def kv_off(self, i, b=0):
        """layer i's KV cache of batch row b (shared_kv: every row reads and writes sequence 0's cache)"""
        assert 0 <= b < self.B, b
        return (0 if self.SHKV else b) * self.STS + self.ST_KV + self.ATT.index(i) * self.KVN

    def act(self, name, b=0):
        return b * self.ACTS + (self.A_PAR_S if name == "PAR_S" else self.A[name])

    def wbuf(self, i):
        return 0 if i < self.SPLIT else 1

    def kpo(self, mat=None):
        """k per weight object of a matrix (gen_spec matrix names: qkv o w13 w2 conv1 conv2 lm): 256 for an int4
        one, else KPO (int8 128, bf16 64)"""
        return 256 if mat and self.W4M.get(mat) else self.KPO

    def kt(self, K, mat=None):
        """weight objects per 64-row panel of a matrix with input width K"""
        return K // self.kpo(mat)

    def panel(self, K, mat=None):
        """elements of one 64-row panel"""
        return self.kt(K, mat) * self.OBJ

    def mat(self, N, K, mat=None):
        """elements of an N x K matrix (bf16: N * K; int8: N * K * 33 / 64; int4: about half of int8)"""
        return (N // 64) * self.panel(K, mat)

    def _w2_slices(self, w2s):
        """K tiles of each of the w2s down-projection slices (B = 2), or None if they do not fit: the MLP's K tiles
        split as evenly as possible (the extra tiles on the earlier slices), the bias object (if any) added to the
        last, so the largest slice is as small as it can be; each slice's input must fit one object"""
        q, r = divmod(self.kt(self.FF_W2, "w2"), w2s)
        if q < 1:
            return None
        kts = [q + (1 if h < r else 0) for h in range(w2s)]
        kts[-1] += self.kt(self.KB["w2"], "w2")
        return kts if max(kts) * self.kpo("w2") <= OBJN else None

    def _set_w2(self, r32, w2s, kts):
        """B = 2: the residual format and the down projection's K slices, and the core buffers they size"""
        B, D = self.B, self.spec.D
        self.tune.res32 = r32
        self.XRN = B * D * (2 if r32 else 1)  # residual stream per core (bf16-sized slots)
        self.W2S, self.W2KT = w2s, kts
        self.XS_FF = max(kts) * self.kpo("w2")  # the largest slice's input (with the 1 of a bias object)
        self.XLN = _ru(max(B * self.XS_FF, self.XL_AP + self.AP, self.XL_V + B * D), 64)
        self._set_part()

    def _set_part(self):
        """the GEMV's f32 part buffer (PARTN floats) and, with int8 weights, GMAX: the most 64-k groups of any GEMV
        input. bf16: 32 rows x 16 lanes of accumulators per sequence. int8: 4 row blocks x 16 floats ([b0: 8 rows |
        b1: 8 rows], one or two sequences), then from float 64 each sequence's group-64 activation scales (GMAX
        apart). B = 2 sizes it from the xl strides (XS_FF depends on the down projection's K slices)"""
        if not self.w8:
            self.GMAX, self.PARTN = 0, self.B * 32 * 16
            return
        ks = (self.K_QKV, self.K_O, self.K_W13, self.K_W2) if self.B == 1 else (self.XS_D, self.XS_QD, self.XS_FF)
        assert all(k % 64 == 0 for k in ks), f"GEMV inputs {ks}: whole 64-k groups"
        self.GMAX = max(ks) // 64
        self.PARTN = _ru(64 + self.B * self.GMAX, 16)

    def macros(self):
        """compile-time constants of gen_kern.cc"""
        s = self.spec
        conv_nout = (s.D // 16 // 64) * s.conv_L if s.has_conv else 0  # y units + state units per core

        def arr(v):
            return "{" + ",".join(str(int(x)) for x in v) + "}"

        m = dict(GK_D=s.D, GK_QD=self.QD, GK_FF=s.FF, GK_HD=s.HD, GK_QPC=self.QPC, GK_S=self.S, GK_NL=s.NL,
                 GK_KINDS=arr([1 if k == "conv" else 0 for k in s.kinds]), GK_EPS=f"{s.eps:.9g}f",
                 GK_POSTNORM=int(s.postnorm), GK_GATE=int(s.gate), GK_QKNORM=int(s.qknorm),
                 GK_HAS_CONV=int(s.has_conv), GK_CONV_L=s.conv_L or 1, GK_CONV_NOUT=conv_nout,
                 GK_NAP=self.NAP, GK_AP_LAST=self.AP_LAST, GK_APL=self.APL, GK_XL_AP=self.XL_AP, GK_XL_V=self.XL_V,
                 GK_NCOPY2=self.NCOPY2,
                 GK_NOBJ_MAT1_CONV=arr(self.P_CONV1), GK_NOBJ_MAT1_ATT=arr(self.P_QKVG),
                 GK_NOBJ_OUT=arr(self.P_OUT), GK_NOBJ_W13=arr([p // 2 for p in self.P_W13]),
                 GK_NOBJ_W2=arr(self.P_W2), GK_NOBJ_LM=arr(self.P_LM))  # LM: one panel group per panel (two 64-value f32 objects)
        for mname, macro in (("qkv", "GK_BQ"), ("o", "GK_BO"), ("w13", "GK_B13"), ("w2", "GK_B2")):
            if self.KB[mname]:
                m[macro] = 1
        if self.B > 1 and s.bias_mats:
            m.update(GK_XS_D=self.XS_D, GK_XS_QD=self.XS_QD)
        if s.D != s.D_ckpt:
            m["GK_DN"] = s.D_ckpt
        if self.FF_W2 != s.FF:  # the down projection's zero-padded input width (only then: other builds keep their macros)
            m["GK_FF_W2"] = self.FF_W2
        if self.w8:
            m["DEC_W8"] = 1
            m["GK_GMAX"] = self.GMAX
        if self.w4:  # which matrices the core program reads as int4 (g128)
            m.update(DEC_W4=1, GK_W4_QKV=self.W4M["qkv"], GK_W4_O=self.W4M["o"], GK_W4_W13=self.W4M["w13"],
                     GK_W4_W2=self.W4M["w2"])
            # set only when on (the kernel's default is 0), so a w4_lm=0 build keeps its earlier macros and object
            if self.W4M["lm"]:
                m["GK_W4_LM"] = 1
            if self.W4_ALL:
                m["GK_W4_ALL"] = 1
            if self.HDRAIN:
                m["GK_LM_HDRAIN"] = 1
        if int(self.tune.sexp):
            m["GK_SEXP"] = 1
        if int(self.tune.res32):
            m["GK_RES32"] = 1
        if self.B > 1:
            m.update(GK_B=self.B, GK_W2S=self.W2S, GK_SCR_STG=self.SCR_STG, GK_SCR_PA=self.SCR_PA,
                     GK_PW2MAX=self.PW2MAX)
            # K tiles per down-projection slice: one number when they are all equal (no table in the program)
            if len(set(self.W2KT)) == 1:
                m["GK_W2KT_EQ"] = self.W2KT[0]
            else:
                m["GK_W2KT"] = arr(self.W2KT)
        return m

    def summary(self):
        return dict(lanes_qkvg=self.P_QKVG, lanes_out=self.P_OUT, lanes_w13=self.P_W13, lanes_w2=self.P_W2,
                    lanes_lm=self.P_LM, kv_splits=self.S, q_heads_per_core=self.QPC, vocab_padded=self.Vp,
                    weights_GiB=round((self.WAN + self.WBN + self.W_SIZE_LM) * 2 / 2**30, 2),
                    state_MiB=round(self.STN * 2 / 2**20, 1), core_xl=self.XLN, core_scr=self.SCRN, batch=self.B,
                    res32=self.res32,
                    core_data_bytes=self.core_data()["total"]) | (dict(w2_kt=self.W2KT) if self.B > 1 else {}) \
            | (dict(w4=self.w4, w4_mats=[m for m, v in self.W4M.items() if v], w4_all=self.W4_ALL) if self.w4 else {}) \
            | (dict(lm_topk=self.LM_TOPK) if self.W4M["lm"] else {}) \
            | (dict(ff_w2=self.FF_W2) if self.FF_W2 != self.spec.FF else {}) \
            | (dict(shared_kv=1, state_seqs=self.NSEQ) if self.SHKV else {})

