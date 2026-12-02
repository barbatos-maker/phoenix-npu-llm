# Fast CPU-only unit tests of gen_server.py: no NPU, no pyxrt / torch / transformers (stdlib + numpy only).
# A fake engine, tokenizer and logits stand in for gen_engine.Engine / the Hugging Face tokenizer / torch.Tensor; the
# real Worker loop and the real HTTP server (make_server on 127.0.0.1, a free port) run in threads and are driven with
# real HTTP requests. Engine calls can be held on threading.Event gates, so every concurrent case (batch of two, a
# queued request, a fault while the NPU run is in flight) is reached deterministically, without sleeps.
# Checks:
#   import hygiene     importing gen_server loads none of gen_engine / pyxrt / torch / transformers
#   weight format      the load log label and /health int8 / int4 come from the parsed Tune: --tune w4=1 without
#                      --w4 is int4, --w4 --tune w4=0 is int8
#   params             sampling parameter validation (ValueError and HTTP 400), generation_config fallbacks (also null)
#   top_p 0            temperature 1 with top_p 0 always picks the most likely token
#   extreme sampling   temperature 1e-40 / huge penalties pick greedily; a batch-2 partner request is not failed
#   stop               the earliest stop match wins (also split across tokens), streaming and not
#   slots              batch-2 slot choice by kept prefix, cache_prompt false, conv models keep only a full prefix
#   non-finite         NaN / +Inf logits fail only that request, reset its slot, the server stays healthy
#   sub-BO solo        with sub_ok a request alone in slot 1 runs batch-1 steps on q=1 (no dummy for slot 0, whose
#                      kept state survives: long attention cache, conv model); without it step2 + dummy(0); NaN in a
#                      solo slot-1 step resets only slot 1; /health sub_bo
#   NPU fault          during decode and during the prompt: every request answered (503 / SSE error), /health 503
#                      with queued 0
#   prefill error      an ordinary exception in the prompt run: HTTP 500 for that request, server stays healthy
#   admit + fault      admit after fail_fast, and fail_fast while a prompt chunk hangs: one error, slot empty
#   memory guard       fail_fast while an NPU run hangs: every request answered at once, clean exit afterwards
#   access control     foreign Origin 403, non-JSON 415, API key 401 (GET /health needs none)
#   chunked prefill    --prefill-chunk 8: a 33-token prompt joining a decoding request runs in chunks (0,8) .. (24,32),
#                      at most one chunk between decode steps, then shares step2; --prefill-chunk 0: one chunk; conv
#                      model; a prefilling slot as the batch-2 dummy (attention: overwritten position, conv: restart
#                      from 0) with the engine's continuation rules checked; feed fallback; /health prefilling
#   client EOF         a client gone while queued is answered as cancelled in admit with no engine call; gone during a
#                      prompt chunk: cancelled before the next chunk, slot idle, the chunks done stay cached and the
#                      same prompt again continues from them; open and pipelining clients are not cancelled
#   chunk error        an ordinary exception in slot 1's prompt chunk fails only that request (500)
#   detokenize         IncDecoder against decode: byte-level BPE (2/3/4-byte characters over 1..4 tokens, cut
#                      mid-character), SentencePiece spaces, skipped specials, rewriting decoders; stop strings over
#                      HTTP (flush does not undo the cut)
#   slot eviction      with sub-BOs an unrelated short request (sharing only a system header, or nothing) takes the
#                      empty / smaller slot and the long chat in slot 0 stays whole (its continuation keeps all of it,
#                      no reset); without sub-BOs the old rule (most kept, lower index); pick_slot scores and ties
#   solo prefill       a lone prompt runs in one chunk (--prefill-chunk-solo 0) or in solo-size chunks; a queued
#                      request or a decoding partner switches to --prefill-chunk pieces; B == 1 with a queued request
#                      stays unchunked
#   decode EOF         a client gone during decode (non-streaming, and streaming with every delta held back) is
#                      cancelled before the next step; the slot keeps the positions fed; the next request continues it
#   fast sampler       sample() against sample_ref: identical picks and rng draws on random logits (V 4096 and
#                      151936, penalties, top-k / top-p / min-p, greedy), with plain arguments too; bf16-rounded
#                      (tied) logits pick the same value; incremental Penalties equal rebuilt ones; greedy draws none
#   memory debounce    the guard ignores short dips, acts after 8 low samples or at once under the hard floor, feeds
#                      every sample to the worker; the soft band answers new completions 503 + Retry-After
#                      (low_memory), /health low_memory, an active request completes
#   sockets            a second server on a live port fails at once; TCP_NODELAY on accepted connections; requests
#                      before the worker is set get 503 (status loading); /admin/shutdown ends an active stream
#                      with an error event and [DONE]; main() in a child process: 503 while loading, a second
#                      instance exits at once, shutdown mid-stream exits 0 with GEN_SERVER_DONE
#   console            log() through a LogPump whose console is blocked: requests, /health and fail_fast go on;
#                      lines come out in order once it unblocks; QuickEdit off is a no-op off Windows; text-mode
#                      subprocess output with invalid UTF-8 decodes with backslash escapes (text_io_guard, idempotent)
#   OpenAI compat      non-object body, bad n, non-object stream_options: 400 JSON; include_usage: null usage on
#                      chunks, usage on the finish chunk, then the choices [] usage chunk; cached_tokens == cache_n;
#                      context_length_exceeded
#   prompt lookup      spec_draft.PromptLookup: longest suffix first, most recent occurrence, misses, edge lengths,
#                      min_n / max_n checks, the incremental index against brute force on random histories
#   spec loop          spec_draft.spec_generate on a toy KV model: the same tokens as plain greedy decoding (drafts kept
#                      and rejected, end tokens, budgets), no run past the positions held, never more runs, tmax
#   --spec server      a shared_kv fake engine (logits a function of the state's tokens) against the same model
#                      without step_verify: identical replies (greedy, penalties, stop strings, streaming, the cache
#                      end, a continuation), verify runs counted in timings, sampled requests never verify, one slot,
#                      no step2, /health spec
#   --spec options     parse_tune / parse_args (--spec-ngram), Tune shared_kv checks, Plan invariants on synthetic
#                      configs (layout == batch 1, state halved, kv_off aliased, same macros as batch 2), refusals
#                      (batch 1, short-conv model)
#   python gen_server_unit.py [-v]      (-v: print the server's log lines after the results)
# Prints PASS / FAIL per check, ends with GEN_SERVER_UNIT_DONE (exit 0) or GEN_SERVER_UNIT_FAILED (exit 1).
import contextlib
import http.client
import io
import itertools
import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BANNED = ("gen_engine", "pyxrt", "torch", "transformers")
HANG = 5.0  # seconds: the longest any wait may take before the check counts as hung
gs = None  # gen_server, loaded by test_import_hygiene
NPUFault = None
ORIG_LOG = None  # gen_server.log before the tests replace it
LOGS = []
FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS {name}", flush=True)
    else:
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""), flush=True)
        FAILS.append(name)
    return bool(cond)


# ------------------------------------------------------------------ fakes
EOS = 2
PIECES = ["hello ", "EN", "D", "1 middle END2 tail", "END1 middle END2 tail"]  # multi-character tokens 128..
VOCAB = 128 + len(PIECES)


class FakeTokenizer:
    """characters 32..126 and newline are their own token ids, ids < 32 are special (skipped in decode), ids 128..
    are the multi-character PIECES (decode only)"""
    eos_token_id = EOS

    def __init__(self, chat_template="fake-template"):
        self.chat_template = chat_template
        self.template_kwargs = []

    def __call__(self, text):
        return {"input_ids": [ord(c) if (32 <= ord(c) < 127 or c == "\n") else ord("?") for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            i = int(i)
            if i >= 128:
                out.append(PIECES[i - 128])
            elif i >= 32 or i == 10:
                out.append(chr(i))
            elif not skip_special_tokens:
                out.append(f"<{i}>")
        return "".join(out)

    @staticmethod
    def render(msgs):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in msgs) + "<assistant>"

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, return_dict=True, **kw):
        self.template_kwargs.append(kw)
        ids = self(self.render(msgs))["input_ids"]
        return {"input_ids": ids} if return_dict else ids

    @staticmethod
    def piece(s):
        return 128 + PIECES.index(s)


class FakeSpec:
    def __init__(self, V, has_conv=False, cfg=None):
        self.V, self.has_conv = V, has_conv
        self.cfg = cfg if cfg is not None else {"eos_token_id": EOS}

    def describe(self):
        return f"fake spec (V {self.V}, conv {self.has_conv})"


class FakeLogits:
    """the part of torch.Tensor the server uses: .numpy() (a float32 copy here) and .argmax() (warm-up)"""

    def __init__(self, a):
        self._a = np.asarray(a, dtype=np.float32)

    def numpy(self):
        return self._a.copy()

    def argmax(self):
        return int(np.argmax(self._a))


class Gate:
    """an engine hook for call number `index` of one kind: sets `entered`, waits for `go` (if block), then raises exc"""

    def __init__(self, index, exc=None, block=True):
        self.index, self.exc, self.block = index, exc, block
        self.entered, self.go = threading.Event(), threading.Event()

    def __call__(self, i):
        if i != self.index:
            return
        self.entered.set()
        if self.block and not self.go.wait(HANG):
            raise RuntimeError("test gate was never released")
        if self.exc is not None:
            raise self.exc


class FakeEngine:
    """gen_engine.Engine as the worker sees it. Every step / step2 takes the slot's next scripted item: a token id
    (logits peaked on it), a float (NaN / Inf: non-finite logits) or an exception (raised by the call). An exhausted
    plan gives EOS. The reply of a request (see reply(), keyed by the prompt's text) is picked when its prompt goes in
    (prefill_chunk, or feed with last=True) and picked again at the first decode step of a new prompt: the first step
    after a reset / prefill_chunk / feed, a step at a position other than the one after the slot's previous step, or
    a step whose state text is a scripted prompt and whose token is not the one the previous logits peaked on. So a
    prompt that needs no prefill chunk at all (all positions kept but the last) still gets its own reply.
    calls records every engine call in order, resets every reset's q (None = all). sub_ok: batch-1 steps on
    sequence 1 allowed (sub-BO slot sharing; default: B == 2), else step(q=1) raises like the real engine.
    prefill_chunk checks the real engine's continuation rules (start <= positions held, start == positions held for
    conv models, the same tokens before start); a broken rule is recorded in violations and raised"""

    KINDS = ("feed", "prefill_chunk", "step", "step2")

    def __init__(self, tok, B=2, tmax=256, has_conv=False, V=VOCAB, sub_ok=None):
        self.tok, self.B, self.tmax = tok, B, tmax
        self.sub_ok = (B == 2) if sub_ok is None else bool(sub_ok)
        self.spec = FakeSpec(V, has_conv)
        self.t_insts = []
        self.replies = {}
        self.default = self.expand(["ok", EOS])
        self.plan = [[] for _ in range(B)]
        self.hist = [[] for _ in range(B)]  # the positions the slot's state holds
        self.fresh = [True] * B  # the next step starts a new prompt's reply
        self.next_pos = [None] * B  # the position after the slot's previous step
        self.peak = [None] * B  # the token the slot's previous logits peaked on
        self.calls, self.resets = [], []
        self.violations = []
        self.hooks = {k: [] for k in self.KINDS}
        self.n = {k: 0 for k in self.KINDS}
        self.gates = []
        self.active_call = None

    def expand(self, items):
        out = []
        for it in items:
            out.extend(self.tok(it)["input_ids"] if isinstance(it, str) else [it])
        return out

    def reply(self, prompt_text, *items):
        self.replies[prompt_text] = self.expand(items)

    def gate(self, kind, index, exc=None, block=True):
        g = Gate(index, exc, block)
        self.hooks[kind].append(g)
        self.gates.append(g)
        return g

    def _enter(self, kind):
        i = self.n[kind]
        self.n[kind] += 1
        self.active_call = kind
        for h in self.hooks[kind]:
            h(i)

    def _pick(self, q, ids):
        self.plan[q] = list(self.replies.get(self.tok.decode(list(ids)), self.default))

    def _logits(self, q):
        it = self.plan[q].pop(0) if self.plan[q] else EOS
        if isinstance(it, BaseException):
            self.peak[q] = None
            raise it
        lg = np.full(self.spec.V, -4.0, dtype=np.float32)
        if isinstance(it, float):
            lg[ord("?")] = 4.0
            lg[7] = it  # one non-finite value is enough to fail the request
            self.peak[q] = None
        else:
            lg[it] = 4.0
            self.peak[q] = int(it)
        return FakeLogits(lg)

    def _decode_step(self, q, tok, pos):
        """the slot's state takes tok at pos; a new prompt's first step picks its reply"""
        if pos > len(self.hist[q]):
            self.violations.append(f"step q={q} at {pos} past the {len(self.hist[q])} positions held")
        self.hist[q] = self.hist[q][:pos] + [tok]
        scripted = self.tok.decode(self.hist[q]) in self.replies
        if self.fresh[q] or pos != self.next_pos[q] or (scripted and tok != self.peak[q]):
            self._pick(q, self.hist[q])
        self.fresh[q] = False
        self.next_pos[q] = pos + 1

    def reset(self, q=None):
        self.calls.append(("reset", q))
        self.resets.append(q)
        for x in (range(self.B) if q is None else [q]):
            self.hist[x], self.plan[x], self.fresh[x], self.next_pos[x] = [], [], True, None

    def feed(self, ids, start=0, q=0, last=True):
        ids = list(ids)
        self.calls.append(("feed", q, start, len(ids), last))
        try:
            self._enter("feed")
            self.hist[q] = self.hist[q][:start] + (ids[start:] if last else ids[start:-1])
            if last:
                self._pick(q, ids)
                self.fresh[q], self.next_pos[q] = False, len(ids)
                return self._logits(q)
            self.fresh[q] = True
            return None
        finally:
            self.active_call = None

    def prefill_chunk(self, ids, start, end, q=0, gemm=None):
        ids = list(ids)
        self.calls.append(("prefill_chunk", int(start), int(end), int(q)))
        try:
            self._enter("prefill_chunk")
            held = self.hist[q]
            bad = None
            if not (0 <= start <= end <= len(ids)) or end > self.tmax:
                bad = f"bad chunk ({start}, {end}) of a {len(ids)}-token prompt"
            elif start > len(held) or (self.spec.has_conv and start != len(held)):
                bad = f"chunk from {start} but slot {q} holds {len(held)} positions (conv {self.spec.has_conv})"
            elif held[:start] != ids[:start]:
                bad = f"chunk from {start} continues a state holding other tokens"
            if bad is not None:
                self.violations.append(bad)
                raise AssertionError(bad)
            self.hist[q] = held[:start] + ids[start:end]
            self._pick(q, ids)
            self.fresh[q] = True
            return None
        finally:
            self.active_call = None

    def step(self, tok, pos, q=0):
        self.calls.append(("step", int(tok), int(pos), int(q)))
        if q and not self.sub_ok:
            raise ValueError("batch-1 step on q != 0 requires sub-BO support (sub_ok=False)")
        try:
            self._enter("step")
            self._decode_step(q, int(tok), int(pos))
            return self._logits(q)
        finally:
            self.active_call = None

    def step2(self, toks, poss):
        self.calls.append(("step2", [int(t) for t in toks], [int(p) for p in poss]))
        try:
            self._enter("step2")
            for q in range(2):
                self._decode_step(q, int(toks[q]), int(poss[q]))
            return [self._logits(0), self._logits(1)]
        finally:
            self.active_call = None

    def calls_after(self, mark):
        return self.calls[mark:]

    def chunks(self, q=None):
        """(start, end) of every prefill_chunk call (of slot q)"""
        return [(c[1], c[2]) for c in self.calls if c[0] == "prefill_chunk" and (q is None or c[3] == q)]


class FeedOnlyEngine(FakeEngine):
    """an engine without prefill_chunk: the worker falls back to feed(..., last=False) per chunk"""

    def __getattribute__(self, name):
        if name == "prefill_chunk":
            raise AttributeError(name)
        return super().__getattribute__(name)


# ------------------------------------------------------------------ HTTP client
class Resp:
    def __init__(self, status, headers, body):
        self.status, self.headers, self.body = status, headers, body

    def json(self):
        return json.loads(self.body)

    def events(self):
        ev = []
        for block in self.body.decode("utf-8").split("\n\n"):
            block = block.strip()
            if block:
                assert block.startswith("data: "), block
                d = block[6:]
                ev.append(d if d == "[DONE]" else json.loads(d))
        return ev

    def sse(self):
        """(text, finish_reason, error messages, ends with [DONE])"""
        ev = self.events()
        text, reason, errors = "", None, []
        for e in ev:
            if e == "[DONE]":
                continue
            if "error" in e:
                errors.append(e["error"]["message"])
                continue
            ch = e["choices"][0]
            text += ch.get("text") or (ch.get("delta") or {}).get("content") or ""
            reason = ch.get("finish_reason") or reason
        return text, reason, errors, bool(ev) and ev[-1] == "[DONE]"

    def text(self):
        ch = self.json()["choices"][0]
        return ch["message"]["content"] if "message" in ch else ch["text"]


def call(port, method, path, body=None, headers=None, raw=None, timeout=HANG):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        h = {}
        data = raw
        if body is not None:
            data = json.dumps(body).encode("utf-8")  # NaN / Infinity as Python's json writes them
        if data is not None:
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        return Resp(r.status, {k.lower(): v for k, v in r.getheaders()}, r.read())
    finally:
        c.close()


def post(port, path, body, **kw):
    return call(port, "POST", path, body, **kw)


def get(port, path, **kw):
    return call(port, "GET", path, **kw)


class Bg:
    """a call in a thread; get() fails the check instead of hanging"""

    def __init__(self, fn, *a, **kw):
        self.res, self.exc = None, None
        self.t = threading.Thread(target=self._run, args=(fn, a, kw), daemon=True)
        self.t.start()

    def _run(self, fn, a, kw):
        try:
            self.res = fn(*a, **kw)
        except BaseException as e:  # noqa: BLE001  (re-raised by get)
            self.exc = e

    def get(self, timeout=HANG):
        self.t.join(timeout)
        if self.t.is_alive():
            raise AssertionError(f"request did not finish within {timeout}s")
        if self.exc is not None:
            raise self.exc
        return self.res


# ------------------------------------------------------------------ worker + server rig
class SubmitWatch:
    """wraps worker.submit to count requests handed to the worker (so a test knows a request is queued)"""

    def __init__(self, w):
        self.cv = threading.Condition()
        self.n = 0
        self.jobs = []
        self.orig = w.submit
        w.submit = self.submit

    def submit(self, job):
        r = self.orig(job)
        with self.cv:
            self.jobs.append(job)
            self.n += 1
            self.cv.notify_all()
        return r

    def wait(self, n, timeout=HANG):
        with self.cv:
            if not self.cv.wait_for(lambda: self.n >= n, timeout):
                raise AssertionError(f"only {self.n} of {n} requests reached the worker")


class Rig:
    """a Worker on a fake engine, its loop in a thread, and the real HTTP server on 127.0.0.1 (free port)"""

    def __init__(self, eng, tok, gcfg=None, cfg=None, warmup=False, serve=True, loop=True):
        self.eng = eng
        self.cfg = cfg or SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64)
        self.fatal, self.fatal_ev = [], threading.Event()
        self.loop_exc = []
        self.w = gs.Worker(self.cfg, engine=eng, tokenizer=tok, gcfg=gcfg or {}, avail_gb=lambda: 50.0,
                           start_thread=False, warmup=warmup, on_fatal=self._on_fatal)
        self.watch = SubmitWatch(self.w)
        self.thread = self.srv = self.st = None
        if loop:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        if serve:
            self.srv = gs.make_server(self.w, self.cfg, name="unit-model", avail_gb=lambda: 50.0)
            self.port = self.srv.server_address[1]
            self.st = threading.Thread(target=self.srv.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
            self.st.start()

    def _on_fatal(self, code, reason):
        self.fatal.append((code, reason))
        self.fatal_ev.set()

    def _loop(self):
        try:
            self.w.loop()
        except BaseException as e:  # noqa: BLE001  (a crash of the loop is a test failure)
            self.loop_exc.append(e)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for g in self.eng.gates:
            g.go.set()
        if self.srv is not None:
            self.srv.shutdown()
            self.srv.server_close()
            self.st.join(HANG)
        if self.thread is not None:
            self.w.q.put(None)
            self.thread.join(HANG)
        return False


def comp(prompt, **kw):
    return dict(prompt=prompt, **kw)


# ------------------------------------------------------------------ tests
def test_import_hygiene():
    global gs, NPUFault, ORIG_LOG
    before = [m for m in BANNED if m in sys.modules]
    check("nothing heavy loaded before the import", not before, f"already loaded: {before}")
    sys.path.insert(0, HERE)
    import gen_server
    import gen_spec
    gs, NPUFault = gen_server, gen_spec.NPUFault
    after = [m for m in BANNED if m in sys.modules]
    check("import gen_server loads none of gen_engine / pyxrt / torch / transformers", not after, f"loaded: {after}")
    check("import has no side effects (no worker, no server, no options)",
          gs.W is None and gs.SRV is None and gs.args is None)
    check("gen_server.NPUFault is gen_spec.NPUFault", gs.NPUFault is gen_spec.NPUFault)
    # quiet: the worker's log lines and tracebacks go to LOGS (printed with -v)
    ORIG_LOG = gs.log
    gs.log = lambda *a: LOGS.append(" ".join(str(x) for x in a))
    gs.traceback = SimpleNamespace(print_exc=lambda: LOGS.append(traceback.format_exc()))


def test_weight_format():
    # the parsed Tune decides the format; --tune knobs win over the --w8 / --w4 flags
    cases = [(dict(), "bf16"), (dict(w8=True), "int8"), (dict(w4=True), "int4"),
             (dict(tune=["w4=1"]), "int4"), (dict(w8=True, w4=True, tune=["w4=0"]), "int8"),
             (dict(w4=True, tune=["w4=0"]), "int8")]
    for kw, want in cases:
        got = gs.weight_format(gs.parse_tune(SimpleNamespace(**kw)))
        check(f"format of {kw}: {want}", got == want, f"got {got}")
    check("Tune.parse(['w4=1'], w8=0, w4=0): w4 on, w8 forced on",
          (lambda t: (t.w8, t.w4) == (1, 1))(gs.Tune.parse(["w4=1"], w8=0, w4=0)))
    check("Tune.parse(['w4=0'], w8=1, w4=1): w4 off, w8 stays",
          (lambda t: (t.w8, t.w4) == (1, 0))(gs.Tune.parse(["w4=0"], w8=1, w4=1)))
    # /health int8 / int4 follow the same Tune (the injected engine does not change them)
    for kw, i8, i4 in [(dict(tune=["w4=1"]), True, True), (dict(w4=True, tune=["w4=0"]), True, False),
                       (dict(), False, False)]:
        tok = FakeTokenizer()
        eng = FakeEngine(tok, B=2)
        with Rig(eng, tok, cfg=SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64, **kw), loop=False) as r:
            h = get(r.port, "/health")
            d = h.json() if h.status == 200 else {}
            check(f"/health for {kw}: int8 {i8}, int4 {i4}",
                  h.status == 200 and d.get("int8") is i8 and d.get("int4") is i4, f"HTTP {h.status} {d}")


def test_params_validation():
    P = gs.Params
    bad = [
        dict(max_tokens=0), dict(max_tokens=-1), dict(max_tokens=1.5), dict(max_tokens=True),
        dict(max_completion_tokens=0),
        dict(temperature=-0.1), dict(temperature=float("nan")), dict(temperature=float("inf")),
        dict(temperature=True), dict(temperature="0.5"),
        dict(top_p=-0.01), dict(top_p=1.01), dict(top_p=float("nan")),
        dict(min_p=-0.1), dict(min_p=1.5), dict(top_k=-1), dict(top_k=1.5),
        dict(repetition_penalty=0.0), dict(repetition_penalty=-1.0),
        dict(seed=-1), dict(seed=1.5), dict(seed=True),
        dict(stop=123), dict(stop=["ok", 42]),
        dict(temperature=10 ** 400), dict(frequency_penalty=-(10 ** 400)),  # int -> float OverflowError
    ]
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("long", "abcdefgh", EOS)
    with Rig(eng, tok) as r:
        for b in bad:
            try:
                P(b, {}, 64)
                raised = False
            except ValueError:
                raised = True
            res = post(r.port, "/v1/completions", comp("params", **b))
            check(f"{json.dumps(b)} -> ValueError and HTTP 400", raised and res.status == 400,
                  f"raised {raised}, HTTP {res.status} {res.body[:120]!r}")
        check("max_completion_tokens wins over max_tokens",
              P(dict(max_tokens=5, max_completion_tokens=3), {}, 64).max_tokens == 3)
        res = post(r.port, "/v1/completions", comp("long", max_tokens=6, max_completion_tokens=3))
        d = res.json() if res.status == 200 else {}
        check("HTTP: max_completion_tokens 3 over max_tokens 6 -> 3 tokens, finish length",
              res.status == 200 and d["usage"]["completion_tokens"] == 3 and d["choices"][0]["finish_reason"] ==
              "length" and d["choices"][0]["text"] == "abc", f"HTTP {res.status} {res.body[:200]!r}")
        check("default max_tokens from the server option", P({}, {}, 64).max_tokens == 64)
        res = post(r.port, "/v1/completions", comp("params", top_p=0.0, temperature=1.0))
        check("HTTP: top_p 0 accepted", res.status == 200, f"HTTP {res.status}")
    p = P(dict(top_p=0.0, temperature=1.0), {"do_sample": True, "top_p": 0.8}, 64)
    check("top_p 0.0 stays 0.0 (not 1.0, not the generation_config value)", p.top_p == 0.0, f"top_p {p.top_p}")
    gcfg = {"do_sample": True, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.05,
            "repetition_penalty": 1.1}
    want = dict(temperature=0.7, top_k=20, top_p=0.8, min_p=0.05, rep=1.1)
    for name, body in (("omitted", {}), ("None", {k: None for k in ("temperature", "top_k", "top_p", "min_p",
                                                                   "repetition_penalty", "max_tokens", "seed")})):
        p = P(body, gcfg, 64)
        got = dict(temperature=p.temperature, top_k=p.top_k, top_p=p.top_p, min_p=p.min_p, rep=p.rep)
        check(f"generation_config fallbacks when the keys are {name}", got == want and p.max_tokens == 64 and
              p.seed is None, f"{got}")
    p = P(dict(temperature=0, top_k=0, top_p=0.0, min_p=0.0), gcfg, 64)
    got = dict(temperature=p.temperature, top_k=p.top_k, top_p=p.top_p, min_p=p.min_p)
    check("explicit 0 / 0.0 overrides generation_config", got == dict(temperature=0.0, top_k=0, top_p=0.0, min_p=0.0),
          f"{got}")
    p = P({}, {"do_sample": False, "temperature": 0.7}, 64)
    check("do_sample false in generation_config -> greedy (temperature 0)", p.temperature == 0.0)
    p = P({}, {"do_sample": True, "temperature": None}, 64)
    check("do_sample true, generation_config temperature null -> 1.0", p.temperature == 1.0, f"{p.temperature}")
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    with Rig(eng, tok, gcfg={"do_sample": True, "temperature": None}) as r:
        # temperature 1.0 samples over the whole vocabulary: seeded, and only a valid completion is asserted (not
        # the peaked "ok"), so the check cannot depend on the draw
        res = post(r.port, "/v1/completions", comp("null temperature", seed=0))
        check("HTTP: generation_config temperature null -> 200",
              res.status == 200 and isinstance(res.text(), str) and
              res.json()["choices"][0].get("finish_reason") in ("stop", "length"),
              f"HTTP {res.status} {res.body[:200]!r}")


def test_sample_top_p_zero():
    rs = np.random.default_rng(1234)
    base = rs.normal(0, 1, 200).astype(np.float32)
    base[42], base[17] = 6.0, 5.999  # a close second place
    p = gs.Params(dict(temperature=1.0, top_p=0.0), {}, 16)
    picks = {gs.sample(base.copy(), set(), [], p, np.random.default_rng(i)) for i in range(50)}
    check("temperature 1, top_p 0: argmax in all 50 runs", picks == {42}, f"picked {sorted(picks)}")
    # the same logits with top_p 1 do sample (so the check above is not vacuous)
    two = np.full(200, -30.0, dtype=np.float32)
    two[42], two[17] = 6.0, 5.999
    p1 = gs.Params(dict(temperature=1.0, top_p=1.0), {}, 16)
    picks = {gs.sample(two.copy(), set(), [], p1, np.random.default_rng(i)) for i in range(50)}
    check("temperature 1, top_p 1 on the same top two: both sampled", picks == {17, 42}, f"picked {sorted(picks)}")


def test_sample_extreme():
    """tiny temperatures / huge penalties: greedy pick instead of NaN probabilities (rng.choice would raise)"""
    base = np.full(200, -3.0, dtype=np.float32)
    base[42], base[17] = 6.0, 5.999
    P = gs.Params
    cases = [
        ("temperature 1e-40", dict(temperature=1e-40), [], 42),
        ("temperature 1e-310", dict(temperature=1e-310), [], 42),
        ("temperature 1e-40, top_k 5", dict(temperature=1e-40, top_k=5), [], 42),
        ("temperature 1e-40, frequency_penalty 1e308", dict(temperature=1e-40, frequency_penalty=1e308), [42, 42], 17),
        ("temperature 1, frequency_penalty 1e308, top_p 0.9",
         dict(temperature=1.0, frequency_penalty=1e308, top_p=0.9), [42, 42], 17),
        ("temperature 1, presence_penalty -1e308", dict(temperature=1.0, presence_penalty=-1e308), [5], 5),
        ("temperature 1e-40, repetition_penalty 1e-300", dict(temperature=1e-40, repetition_penalty=1e-300), [], 42),
    ]
    # an overflow / invalid-value warning escaping sample() fails the case (underflow to 0 in exp is normal)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for name, body, out, want in cases:
            try:
                got = gs.sample(base.copy(), set(out) | {42, 17}, list(out), P(body, {}, 16),
                                np.random.default_rng(0))
                err = None
            except Exception as e:  # noqa: BLE001
                got, err = None, f"{type(e).__name__}: {e}"
            check(f"sample, {name}: picks {want} without raising", err is None and got == want, f"got {got}, {err}")

    # over HTTP: the extreme request joins a running one; the batch-2 run must not fail either of them
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("normal", "fine", EOS)
    eng.reply("extreme", "ab", EOS)
    g = eng.gate("step", 0)  # holds the normal request in slot 0 until the extreme one is queued
    with Rig(eng, tok) as r:
        a = Bg(post, r.port, "/v1/completions", comp("normal"))
        check("extreme: normal request admitted", g.entered.wait(HANG))
        b = Bg(post, r.port, "/v1/completions", comp("extreme", temperature=1e-40, frequency_penalty=1e308))
        r.watch.wait(2)
        g.go.set()
        ra, rb = a.get(), b.get()
        check("extreme: the request decoded together with it completes (200, slot 0)",
              ra.status == 200 and ra.text() == "fine" and ra.json()["timings"]["slot"] == 0,
              f"HTTP {ra.status} {ra.body[:200]!r}")
        check("extreme: temperature 1e-40 + frequency_penalty 1e308 completes greedily (200, slot 1)",
              rb.status == 200 and rb.text() == "ab" and rb.json()["timings"]["slot"] == 1,
              f"HTTP {rb.status} {rb.body[:200]!r}")
        check("extreme: the two shared a batch-2 run", any(c[0] == "step2" for c in eng.calls))
        h = get(r.port, "/health")
        check("extreme: /health stays 200", h.status == 200, f"HTTP {h.status}")
        check("extreme: worker loop alive", r.thread.is_alive() and r.w.fault is None)


def test_stop_earliest_match():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    pc = FakeTokenizer.piece
    eng.reply("stop-one-token", pc("hello "), pc("END1 middle END2 tail"), EOS)  # both stops appear in one step
    eng.reply("stop-split", pc("hello "), pc("EN"), pc("D"), pc("1 middle END2 tail"), EOS)  # END1 over 3 tokens
    eng.reply("stop-chars", "hello END1 middle END2 tail", EOS)  # one character per token
    msgs = [dict(role="user", content="stop-split")]
    eng.reply(FakeTokenizer.render(msgs), pc("hello "), pc("EN"), pc("D"), pc("1 middle END2 tail"), EOS)
    stop = ["END2", "END1"]
    with Rig(eng, tok) as r:
        for pr in ("stop-one-token", "stop-split", "stop-chars"):
            res = post(r.port, "/v1/completions", comp(pr, stop=stop))
            ok = res.status == 200
            check(f"{pr}: non-streaming cut at END1", ok and res.text() == "hello " and
                  res.json()["choices"][0]["finish_reason"] == "stop", f"HTTP {res.status} {res.body[:200]!r}")
            res = post(r.port, "/v1/completions", comp(pr, stop=stop, stream=True))
            text, reason, errors, done = res.sse()
            check(f"{pr}: streaming cut at END1", res.status == 200 and text == "hello " and reason == "stop" and
                  not errors and done, f"text {text!r} reason {reason} errors {errors} done {done}")
        res = post(r.port, "/v1/chat/completions", dict(messages=msgs, stop=stop))
        check("chat, non-streaming: cut at END1", res.status == 200 and res.text() == "hello " and
              res.json()["choices"][0]["finish_reason"] == "stop", f"HTTP {res.status} {res.body[:200]!r}")
        mark = len(eng.calls)
        res = post(r.port, "/v1/chat/completions", dict(messages=msgs, stop=stop, stream=True))
        text, reason, errors, done = res.sse()
        check("chat, streaming: cut at END1", text == "hello " and reason == "stop" and not errors and done,
              f"text {text!r} reason {reason} errors {errors}")
        later = eng.calls_after(mark)
        check("chat, streaming: the repeated prompt keeps all but its last position (no reset, no prefill chunk)",
              later and later[0][0] == "step" and later[0][3] == 0 and
              not any(c[0] in ("reset", "prefill_chunk", "feed") for c in later), f"{later[:3]}")
        check("chat template called with enable_thinking off by default",
              bool(tok.template_kwargs) and tok.template_kwargs[-1].get("enable_thinking") is False)


def test_slot_selection_and_reuse():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    pa, pb = "conversation A: tell me about alpha please. ", "conversation B: tell me about bravo please. "
    eng.reply(pa, "alpha reply", EOS)
    eng.reply(pb, "bravo reply", EOS)
    g = eng.gate("step", 0)  # holds A in slot 0 until B is queued, so B goes to slot 1
    with Rig(eng, tok) as r:
        w = r.w
        a = Bg(post, r.port, "/v1/completions", comp(pa))
        check("A admitted and stepping", g.entered.wait(HANG))
        b = Bg(post, r.port, "/v1/completions", comp(pb))
        r.watch.wait(2)
        g.go.set()
        ra, rb = a.get(), b.get()
        check("A in slot 0, B in slot 1", ra.status == 200 and rb.status == 200 and
              ra.json()["timings"]["slot"] == 0 and rb.json()["timings"]["slot"] == 1,
              f"{ra.body[:200]!r} {rb.body[:200]!r}")
        check("both slots keep their conversation",
              w.slots[0].cached == tok(pa + "alpha reply")["input_ids"] and
              w.slots[1].cached == tok(pb + "bravo reply")["input_ids"])
        n1 = len(w.slots[1].cached)
        mark = len(eng.calls)
        res = post(r.port, "/v1/completions", comp(pb + "bravo reply and then some more"))
        t = res.json()["timings"] if res.status == 200 else {}
        check("continuation of B goes to slot 1 and keeps its whole state",
              t.get("slot") == 1 and t.get("cache_n") == n1 and n1 >= 16, f"timings {t}, cached {n1}")
        later = eng.calls_after(mark)
        check("no reset(1) for the continuation", ("reset", 1) not in later, f"{later[:4]}")
        check("prompt chunk starts at the kept position",
              any(c[0] == "prefill_chunk" and c[3] == 1 and c[1] == n1 for c in later),
              f"{[c for c in later if c[0] == 'prefill_chunk']}")
        mark = len(eng.calls)
        res = post(r.port, "/v1/completions", comp(pa + "alpha reply and more", cache_prompt=False))
        t = res.json()["timings"] if res.status == 200 else {}
        later = eng.calls_after(mark)
        check("cache_prompt false: cache_n 0 and its slot reset",
              res.status == 200 and t.get("cache_n") == 0 and ("reset", t.get("slot")) in later,
              f"timings {t}, calls {later[:3]}")
        # plan_reuse directly (attention model)
        s = gs.Slot()
        s.cached = list(range(40, 80))
        P = gs.Params
        check("plan_reuse: full prefix keeps all", w.plan_reuse(s, s.cached + [5, 6], P({}, {}, 8)) == 40)
        check("plan_reuse: prompt equal to the state keeps all but the last",
              w.plan_reuse(s, list(s.cached), P({}, {}, 8)) == 39)
        check("plan_reuse: 16 matching tokens kept", w.plan_reuse(s, s.cached[:16] + [1, 2], P({}, {}, 8)) == 16)
        check("plan_reuse: 15 matching tokens are not worth keeping",
              w.plan_reuse(s, s.cached[:15] + [1, 2], P({}, {}, 8)) == 0)
        check("plan_reuse: cache_prompt false keeps nothing",
              w.plan_reuse(s, s.cached + [5], P(dict(cache_prompt=False), {}, 8)) == 0)

    # models with conv layers: only a prompt that starts with the whole kept state may keep it
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=1, has_conv=True)
    pc = "conv conversation: hello there, my friend. "
    eng.reply(pc, "conv reply", EOS)
    with Rig(eng, tok) as r:
        w = r.w
        res = post(r.port, "/v1/completions", comp(pc))
        cached = list(w.slots[0].cached)
        check("conv: first request cached", res.status == 200 and cached == tok(pc + "conv reply")["input_ids"])
        mark = len(eng.calls)
        partial = pc + "conv rep" + "X and a different tail"
        res = post(r.port, "/v1/completions", comp(partial))
        t = res.json()["timings"] if res.status == 200 else {}
        check("conv: partial prefix (c < len(cached)) -> cache_n 0 and reset",
              t.get("cache_n") == 0 and ("reset", 0) in eng.calls_after(mark), f"timings {t}")
        cached = list(w.slots[0].cached)
        mark = len(eng.calls)
        res = post(r.port, "/v1/completions", comp(tok.decode(cached) + " next turn"))
        t = res.json()["timings"] if res.status == 200 else {}
        check("conv: full prefix (c == len(cached)) -> cache_n == len(cached), no reset",
              t.get("cache_n") == len(cached) >= 16 and ("reset", 0) not in eng.calls_after(mark),
              f"timings {t}, cached {len(cached)}")
        s = gs.Slot()
        s.cached = list(range(40, 80))
        P = gs.Params
        check("conv plan_reuse: partial prefix -> 0", w.plan_reuse(s, s.cached[:30] + [1, 2], P({}, {}, 8)) == 0)
        check("conv plan_reuse: full prefix -> len(cached)", w.plan_reuse(s, s.cached + [1], P({}, {}, 8)) == 40)
        check("conv plan_reuse: prompt equal to the state -> 0", w.plan_reuse(s, list(s.cached), P({}, {}, 8)) == 0)


def _nan_http(stream):
    tag = "stream" if stream else "non-stream"
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("nan-x", "a", float("nan"))  # the 2nd step (the batch-2 run) goes non-finite for slot 0
    eng.reply("nan-y", "fine", EOS)
    g = eng.gate("step", 0)  # holds x until y is queued: the next run is a batch-2 step
    with Rig(eng, tok) as r:
        w = r.w
        served0 = w.served
        x = Bg(post, r.port, "/v1/completions", comp("nan-x", stream=stream))
        check(f"{tag}: x admitted", g.entered.wait(HANG))
        y = Bg(post, r.port, "/v1/completions", comp("nan-y"))
        r.watch.wait(2)
        g.go.set()
        ry, rx = y.get(), x.get()  # y finishes after the step that failed x (and reset slot 0)
        check(f"{tag}: slot 1 request completes (200, slot 1)", ry.status == 200 and ry.text() == "fine" and
              ry.json()["timings"]["slot"] == 1, f"HTTP {ry.status} {ry.body[:200]!r}")
        if stream:
            text, reason, errors, done = rx.sse()
            check(f"{tag}: slot 0 request gets an SSE error and [DONE]", rx.status == 200 and len(errors) == 1 and
                  "non-finite" in errors[0] and done and reason is None, f"{rx.body[:300]!r}")
        else:
            check(f"{tag}: slot 0 request gets HTTP 500", rx.status == 500 and
                  "non-finite" in rx.json()["error"]["message"], f"HTTP {rx.status} {rx.body[:200]!r}")
        i2 = next((i for i, c in enumerate(eng.calls) if c[0] == "step2"), None)
        check(f"{tag}: the failing step was a batch-2 run", i2 is not None)
        check(f"{tag}: reset(0) after the failing run", i2 is not None and ("reset", 0) in eng.calls[i2:])
        check(f"{tag}: slot 0 state dropped", w.slots[0].cached == [] and w.slots[0].job is None)
        check(f"{tag}: only the good request counted as served", w.served == served0 + 1, f"served {w.served}")
        h = get(r.port, "/health")
        check(f"{tag}: /health stays 200", h.status == 200 and h.json()["status"] == "ok", f"{h.body[:200]!r}")
        res = post(r.port, "/v1/completions", comp("after the bad one"))
        check(f"{tag}: follow-up request on slot 0 succeeds", res.status == 200 and res.text() == "ok" and
              res.json()["timings"]["slot"] == 0, f"HTTP {res.status} {res.body[:200]!r}")
        check(f"{tag}: worker loop still alive", r.thread.is_alive() and w.fault is None)


def test_nonfinite_logits_guard():
    _nan_http(stream=False)
    _nan_http(stream=True)

    # driven by hand (no loop thread): a cancelled request whose step goes non-finite
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("cancel-nan", float("nan"))
    eng.reply("cancel-ok", "abc", EOS)
    eng.reply("inf-0", float("inf"))
    eng.reply("inf-1", "fine", EOS)
    eng.reply("ninf", float("-inf"))
    with Rig(eng, tok, serve=False, loop=False) as r:
        w, P = r.w, gs.Params
        job = gs.Job(tok("cancel-nan")["input_ids"], P({}, {}, 8), False)
        ok = w.admit(job)
        check("cancel: admitted without an engine call (slot prefilling)",
              ok and w.slots[0].state == "prefilling" and not eng.calls, f"{eng.calls}")
        w.prefill_turn(0)
        check("cancel: prefill_turn runs the prompt, slot decoding", w.slots[0].state == "decoding" and
              eng.calls == [("reset", 0), ("prefill_chunk", 0, len(job.ids) - 1, 0)], f"{eng.calls}")
        job.cancel = True
        mark = len(eng.calls)
        w.step([0])
        what, msg = job.out.get_nowait()
        check("cancelled + non-finite: request failed", what == "error" and "non-finite" in msg, f"{what} {msg}")
        check("cancelled + non-finite: reset(0) still called", ("reset", 0) in eng.calls_after(mark))
        check("cancelled + non-finite: cached == []", w.slots[0].cached == [] and w.slots[0].job is None)
        job = gs.Job(tok("cancel-ok")["input_ids"], P({}, {}, 8), False)
        w.admit(job)
        w.prefill_turn(0)
        job.cancel = True
        mark = len(eng.calls)
        w.step([0])
        what, res = job.out.get_nowait()
        check("cancelled + finite (contrast): finished as cancelled, state kept, no reset",
              what == "done" and res["reason"] == "cancelled" and w.slots[0].cached != [] and
              ("reset", 0) not in eng.calls_after(mark), f"{what}")
        # +Inf in a batch-2 run: the slot of j0 fails, the other goes on (with sub-BOs j0 takes the empty slot 1,
        # not slot 0 with the cached state of cancel-ok)
        j0 = gs.Job(tok("inf-0")["input_ids"], P({}, {}, 8), False)
        j1 = gs.Job(tok("inf-1")["input_ids"], P({}, {}, 8), False)
        w.admit(j0)
        w.admit(j1)
        q0 = next(q for q, s in enumerate(w.slots) if s.job is j0)
        q1 = 1 - q0
        w.prefill_turn(0)
        w.prefill_turn(1)
        check("+Inf: two slots active and decoding", w.slots[q1].job is j1 and
              [s.state for s in w.slots] == ["decoding", "decoding"])
        mark = len(eng.calls)
        w.step([0, 1])
        what, msg = j0.out.get_nowait()
        check("+Inf: j0 request failed", what == "error" and "non-finite" in msg, f"{what} {msg}")
        check("+Inf: reset of j0's slot, its state dropped",
              ("reset", q0) in eng.calls_after(mark) and w.slots[q0].cached == [] and w.slots[q0].job is None)
        for _ in range(10):
            if w.slots[q1].job is None:
                break
            w.step([q1])
        what, res = j1.out.get_nowait()
        check("+Inf: the other request completes", what == "done" and res["text"] == "fine", f"{what} {res}")
        j = gs.Job(tok("ninf")["input_ids"], P({}, {}, 8), False)
        w.admit(j)
        w.prefill_turn(next(q for q, s in enumerate(w.slots) if s.job is j))
        w.step([q for q, s in enumerate(w.slots) if s.job])
        what, msg = j.out.get_nowait()
        check("-Inf: request failed too", what == "error" and "non-finite" in msg, f"{what} {msg}")


PA_LONG = "conversation A: " + "alpha " * 100  # 616 tokens: a kept state of over 512 positions
PA_CONV = "conv conversation A: hello there, my friend. "
PB = "conversation B: tell me about bravo please. "
RB = "bravo reply that runs on alone"


def _spy_dummy(w):
    """records the q of every Worker.dummy call (an idle slot run in a batch-2 step)"""
    seen, orig = [], w.dummy

    def spy(q):
        seen.append(q)
        return orig(q)

    w.dummy = spy
    return seen


def _a_then_b(r, eng, pa, pb):
    """A in slot 0 (held on its first step until B is queued) and B in slot 1. With a short reply for A and a longer
    one for B, A finishes in a batch-2 run and B then decodes alone in slot 1. Returns both responses"""
    g = eng.gate("step", 0)
    a = Bg(post, r.port, "/v1/completions", comp(pa))
    assert g.entered.wait(HANG), "A never stepped"
    b = Bg(post, r.port, "/v1/completions", comp(pb))
    r.watch.wait(2)
    g.go.set()
    return a.get(), b.get()


def _last_step2(eng):
    return max((i for i, c in enumerate(eng.calls) if c[0] == "step2"), default=None)


def _continue_a(r, eng, want0, tag):
    """a continuation of A must go back to slot 0, keep all of its state and not reset it"""
    n0 = len(want0)
    mark = len(eng.calls)
    res = post(r.port, "/v1/completions", comp(eng.tok.decode(want0) + " and more please"))
    t = res.json()["timings"] if res.status == 200 else {}
    later = eng.calls_after(mark)
    check(f"{tag}: continuation of A goes to slot 0 with cache_n == {n0}, no reset(0)",
          res.status == 200 and t.get("slot") == 0 and t.get("cache_n") == n0 and ("reset", 0) not in later and
          any(c[0] == "prefill_chunk" and c[3] == 0 and c[1] == n0 for c in later),
          f"HTTP {res.status} timings {t}, {later[:3]}")


def _sub_solo_ok(tag, pa, has_conv):
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, tmax=2048, has_conv=has_conv, sub_ok=True)
    eng.reply(pa, "hi", EOS)
    eng.reply(PB, RB, EOS)
    with Rig(eng, tok) as r:
        w = r.w
        dummies = _spy_dummy(w)
        ra, rb = _a_then_b(r, eng, pa, PB)
        check(f"{tag}: A (slot 0) and B (slot 1) complete", ra.status == 200 and rb.status == 200 and
              ra.text() == "hi" and rb.text() == RB and ra.json()["timings"]["slot"] == 0 and
              rb.json()["timings"]["slot"] == 1, f"HTTP {ra.status} {ra.body[:120]!r} / {rb.status} {rb.body[:120]!r}")
        i2 = _last_step2(eng)
        solo = [c for c in eng.calls[i2 + 1:] if c[0] in ("step", "step2")] if i2 is not None else []
        check(f"{tag}: A and B shared batch-2 runs, then B's solo steps are batch-1 steps on q=1 (no step2)",
              i2 is not None and len(solo) == len(RB) - 1 and all(c[0] == "step" and c[3] == 1 for c in solo),
              f"step2 at {i2}, solo {solo[:4]}")
        check(f"{tag}: no dummy run of slot 0", dummies == [], f"dummy calls {dummies}")
        want0 = tok(pa + "hi")["input_ids"]
        long0 = f" ({len(want0)} > 512 positions)" if len(want0) > 512 else ""
        check(f"{tag}: slot 0 keeps A's conversation{long0}", w.slots[0].cached == want0,
              f"cached {len(w.slots[0].cached)}, want {len(want0)}")
        check(f"{tag}: slot 1 keeps B's conversation", w.slots[1].cached == tok(PB + RB)["input_ids"])
        h = get(r.port, "/health")
        d = h.json() if h.status == 200 else {}
        check(f"{tag}: /health sub_bo true", d.get("sub_bo") is True and d.get("cached") == [len(want0), len(PB + RB)],
              f"HTTP {h.status} {d}")
        _continue_a(r, eng, want0, tag)
        check(f"{tag}: worker loop alive", r.thread.is_alive() and w.fault is None and not r.loop_exc)


def test_sub_bo_slot1_solo():
    # a) sub-BOs: B alone in slot 1 runs the batch-1 program on q=1; slot 0's kept state survives
    _sub_solo_ok("sub_ok, attention, long slot 0", PA_LONG, has_conv=False)
    _sub_solo_ok("sub_ok, conv model", PA_CONV, has_conv=True)

    # b) no sub-BOs: B alone in slot 1 falls back to batch-2 runs with slot 0 as a dummy
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, sub_ok=False)
    pa = "conversation A: tell me about alpha please. "
    eng.reply(pa, "hi", EOS)
    eng.reply(PB, RB, EOS)
    with Rig(eng, tok) as r:
        w = r.w
        dummies = _spy_dummy(w)
        ra, rb = _a_then_b(r, eng, pa, PB)
        check("no sub_ok: A and B complete (200)", ra.status == 200 and rb.status == 200 and ra.text() == "hi" and
              rb.text() == RB and rb.json()["timings"]["slot"] == 1,
              f"HTTP {ra.status} {ra.body[:120]!r} / {rb.status} {rb.body[:120]!r}")
        check("no sub_ok: no batch-1 step on q=1", not any(c[0] == "step" and c[3] == 1 for c in eng.calls),
              f"{[c for c in eng.calls if c[0] == 'step']}")
        want0 = tok(pa + "hi")["input_ids"]
        dummy_runs = [c for c in eng.calls if c[0] == "step2" and c[1][0] == 0 and c[2][0] == len(want0)]
        check("no sub_ok: B's solo steps are step2 runs with slot 0 as dummy(0)",
              dummies and set(dummies) == {0} and len(dummy_runs) == len(dummies) == len(RB) - 1,
              f"dummy calls {dummies}, dummy step2 runs {len(dummy_runs)}")
        check("no sub_ok: short attention state of slot 0 kept by the dummy", w.slots[0].cached == want0)
        h = get(r.port, "/health")
        d = h.json() if h.status == 200 else {}
        check("no sub_ok: /health sub_bo false", h.status == 200 and d.get("sub_bo") is False, f"HTTP {h.status} {d}")

    # c) non-finite logits in a solo slot-1 step (sub_ok): only slot 1 is failed and reset
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, tmax=2048, sub_ok=True)
    eng.reply(PA_LONG, "hi", EOS)
    eng.reply(PB, "xy", float("nan"))  # 'x', 'y' in the batch-2 runs, NaN in B's first solo step
    with Rig(eng, tok) as r:
        w = r.w
        ra, rb = _a_then_b(r, eng, PA_LONG, PB)
        check("solo NaN: A completes (200, slot 0)", ra.status == 200 and ra.text() == "hi" and
              ra.json()["timings"]["slot"] == 0, f"HTTP {ra.status} {ra.body[:120]!r}")
        check("solo NaN: B gets HTTP 500", rb.status == 500 and "non-finite" in rb.json()["error"]["message"] and
              "slot 1" in rb.json()["error"]["message"], f"HTTP {rb.status} {rb.body[:200]!r}")
        i2 = _last_step2(eng)
        want0 = tok(PA_LONG + "hi")["input_ids"]
        check("solo NaN: slot 1 dropped, slot 0 untouched",
              w.slots[1].cached == [] and w.slots[1].job is None and w.slots[0].cached == want0 and
              w.slots[0].job is None, f"cached {[len(s.cached) for s in w.slots]}")
        h = get(r.port, "/health")
        d = h.json() if h.status == 200 else {}
        check("solo NaN: /health 200, sub_bo true, cached [A, 0]", h.status == 200 and d.get("sub_bo") is True and
              d.get("cached") == [len(want0), 0], f"HTTP {h.status} {d}")
        _continue_a(r, eng, want0, "solo NaN")  # the loop runs it after the reset of slot 1
        later = eng.calls[i2 + 1:] if i2 is not None else []
        # the calls before the continuation's prompt
        upto = later[:next((i for i, c in enumerate(later) if c[0] == "prefill_chunk"), len(later))]
        check("solo NaN: the failing run was a batch-1 step on q=1, then reset(1) and no reset(0)",
              [c[0] for c in upto] == ["step", "reset"] and upto[0][3] == 1 and upto[1] == ("reset", 1),
              f"{upto}")
        check("solo NaN: worker loop alive", r.thread.is_alive() and w.fault is None and not r.loop_exc)


def _two_active_one_queued(r, eng, g1, g2):
    """x (stream) in slot 0, y (non-stream) in slot 1, the batch-2 run held at g2, z (non-stream) queued"""
    x = Bg(post, r.port, "/v1/completions", comp("x" * 4, stream=True))
    assert g1.entered.wait(HANG), "x never stepped"
    y = Bg(post, r.port, "/v1/completions", comp("y" * 4))
    r.watch.wait(2)
    g1.go.set()
    assert g2.entered.wait(HANG), "the batch-2 run never started"
    z = Bg(post, r.port, "/v1/completions", comp("z" * 4))
    r.watch.wait(3)
    check("setup: two active (stream + non-stream) and one queued",
          r.w.slots[0].job is not None and r.w.slots[1].job is not None and r.w.slots[0].job.stream and
          not r.w.slots[1].job.stream and r.w.q.qsize() == 1, f"queued {r.w.q.qsize()}")
    return x, y, z


def _fault_replies(eng):
    eng.reply("x" * 4, "x" * 30, EOS)
    eng.reply("y" * 4, "y" * 30, EOS)
    eng.reply("z" * 4, "zz", EOS)


def _check_all_failed(x, y, z, code, timeout):
    rx, ry, rz = x.get(timeout), y.get(timeout), z.get(timeout)
    text, reason, errors, done = rx.sse()
    check("stream request: SSE error then [DONE]", rx.status == 200 and len(errors) == 1 and done and reason is None,
          f"{rx.body[:300]!r}")
    for nm, res in (("active non-stream", ry), ("queued", rz)):
        check(f"{nm} request: HTTP {code}", res.status == code and res.json()["error"]["type"] == "server_error",
              f"HTTP {res.status} {res.body[:200]!r}")


def _check_unhealthy(r, code, word):
    h = get(r.port, "/health")
    d = h.json()
    check(f"/health: 503 unhealthy, exit_code {code}, reason names {word}",
          h.status == 503 and d.get("status") == "unhealthy" and d.get("exit_code") == code and
          word in d.get("reason", ""), f"HTTP {h.status} {d}")
    check("/health: queued 0 (the loop's wake-up sentinel is not a request)", d.get("queued") == 0, f"{d}")
    res = post(r.port, "/v1/completions", comp("anything"))
    check("new /v1/completions: 503", res.status == 503, f"HTTP {res.status}")
    res = post(r.port, "/v1/chat/completions", dict(messages=[dict(role="user", content="hi")]))
    check("new /v1/chat/completions: 503", res.status == 503, f"HTTP {res.status}")
    res = post(r.port, "/tokenize", dict(content="abc"))
    check("new /tokenize: 503", res.status == 503, f"HTTP {res.status}")


def test_npu_fault_decode():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    _fault_replies(eng)
    g1 = eng.gate("step", 0)
    g2 = eng.gate("step2", 0, exc=NPUFault("fake NPU run did not complete"))
    with Rig(eng, tok) as r:
        x, y, z = _two_active_one_queued(r, eng, g1, g2)
        g2.go.set()  # the batch-2 run raises NPUFault
        _check_all_failed(x, y, z, 503, 3.0)
        r.thread.join(HANG)
        check("worker thread exits", not r.thread.is_alive() and not r.loop_exc, f"{r.loop_exc}")
        check("no NPU call after the fault", eng.calls[-1][0] == "step2", f"{eng.calls[-3:]}")
        check("on_fatal called once with code 4",
              r.fatal_ev.wait(HANG) and len(r.fatal) == 1 and r.fatal[0][0] == 4 and "NPUFault" in r.fatal[0][1],
              f"{r.fatal}")
        check("worker.exit_code == 4", r.w.exit_code == 4)
        check("slots emptied", all(s.job is None and s.cached == [] for s in r.w.slots))
        _check_unhealthy(r, 4, "NPUFault")


def test_npu_fault_prefill():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.gate("prefill_chunk", 0, exc=NPUFault("fake prefill fault"), block=False)
    with Rig(eng, tok) as r:
        res = Bg(post, r.port, "/v1/completions", comp("prefill fault")).get(3.0)
        check("client gets HTTP 503", res.status == 503 and "NPUFault" in res.json()["error"]["message"],
              f"HTTP {res.status} {res.body[:200]!r}")
        r.thread.join(HANG)
        check("worker thread exits", not r.thread.is_alive() and not r.loop_exc)
        check("on_fatal (4, ...) once", len(r.fatal) == 1 and r.fatal[0][0] == 4, f"{r.fatal}")
        check("no step after the failed prompt", eng.n["step"] == 0 and eng.n["step2"] == 0)
        _check_unhealthy(r, 4, "NPUFault")


def test_generic_prefill_error():
    """an ordinary exception (not NPUFault) during the prompt fails that request only; the server stays healthy"""
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.gate("prefill_chunk", 0, exc=RuntimeError("fake prefill bug"), block=False)
    with Rig(eng, tok) as r:
        res = Bg(post, r.port, "/v1/completions", comp("prefill bug")).get(3.0)
        check("client gets HTTP 500 (not a hang)", res.status == 500 and
              "fake prefill bug" in res.json()["error"]["message"], f"HTTP {res.status} {res.body[:200]!r}")
        check("no fault, on_fatal not called", r.w.fault is None and not r.fatal, f"{r.w.fault} {r.fatal}")
        check("slots emptied", all(s.job is None and s.cached == [] for s in r.w.slots))
        h = get(r.port, "/health")
        check("/health stays 200", h.status == 200 and h.json()["status"] == "ok", f"HTTP {h.status} {h.body[:200]!r}")
        res = post(r.port, "/v1/completions", comp("after the bug"))
        check("next request succeeds", res.status == 200 and res.text() == "ok", f"HTTP {res.status} {res.body[:200]!r}")
        res = post(r.port, "/v1/completions", comp("after the bug", stream=True))
        text, reason, errors, done = res.sse()
        check("next streaming request succeeds", text == "ok" and reason == "stop" and not errors and done,
              f"text {text!r} reason {reason} errors {errors}")
        check("worker loop still alive", r.thread.is_alive() and not r.loop_exc)


def test_admit_fault_branches():
    """admit() after fail_fast, and fail_fast while the prompt run (prefill_turn) of an admitted request is in
    flight"""
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    with Rig(eng, tok, serve=False, loop=False) as r:
        w = r.w
        w.fail_fast(4, "fake fault before admit")
        job = gs.Job(tok("late")["input_ids"], gs.Params({}, {}, 8), False)
        mark = len(eng.calls)
        ok = w.admit(job)
        check("admit after fail_fast: returns False", ok is False)
        got = job.out.get_nowait() if not job.out.empty() else None
        check("admit after fail_fast: the job gets the fault as an error",
              got == ("error", "fake fault before admit") and job.out.empty(), f"{got}")
        check("admit after fail_fast: no engine call, no slot taken",
              eng.calls_after(mark) == [] and all(s.job is None for s in w.slots), f"{eng.calls_after(mark)}")

    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    g = eng.gate("prefill_chunk", 0)  # the prompt run hangs until released
    with Rig(eng, tok, serve=False, loop=False) as r:
        w = r.w
        job = gs.Job(tok("in flight")["input_ids"], gs.Params({}, {}, 8), False)
        check("fault during prefill: admit takes a slot without an engine call",
              w.admit(job) is True and w.slots[0].job is job and w.slots[0].state == "prefilling" and not eng.calls,
              f"{eng.calls}")
        a = Bg(w.prefill_turn, 0)
        check("fault during prefill: prefill_chunk entered (after reset(0))", g.entered.wait(HANG) and
              eng.calls[:2] == [("reset", 0), ("prefill_chunk", 0, len(job.ids) - 1, 0)], f"{eng.calls}")
        check("fault during prefill: the job holds a slot", w.slots[0].job is job)
        w.fail_fast(3, "memory guard: fake")
        check("fault during prefill: slot emptied at once", all(s.job is None and s.cached == [] and
                                                                s.state == "idle" for s in w.slots))
        got = job.out.get(timeout=HANG)
        check("fault during prefill: the job gets the error while prefill_chunk still hangs",
              got == ("error", "memory guard: fake") and eng.active_call == "prefill_chunk", f"{got}")
        mark = len(eng.calls)
        g.go.set()
        a.get()
        check("fault during prefill: exactly one reply for the job", job.out.empty())
        check("fault during prefill: slot still empty and idle, no engine call after prefill_chunk",
              all(s.job is None and s.cached == [] and s.state == "idle" for s in w.slots) and
              eng.calls_after(mark) == [], f"{eng.calls_after(mark)}")
        check("fault during prefill: a later prefill_turn makes no engine call",
              w.prefill_turn(0) is None and eng.calls_after(mark) == [], f"{eng.calls_after(mark)}")
        check("fault during prefill: on_fatal once with code 3", len(r.fatal) == 1 and r.fatal[0][0] == 3,
              f"{r.fatal}")


def test_memory_guard_fail_fast():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    _fault_replies(eng)
    g1 = eng.gate("step", 0)
    g2 = eng.gate("step2", 0)  # this NPU run hangs until released
    with Rig(eng, tok) as r:
        x, y, z = _two_active_one_queued(r, eng, g1, g2)
        t0 = time.perf_counter()
        # the memory guard thread's path: low memory with a running worker -> worker.fail_fast(3, "memory guard: ...")
        gs._guard(SimpleNamespace(min_free_gb=2.5), lambda: 1.0, worker=lambda: r.w)
        check("fail_fast returns while the NPU run hangs", time.perf_counter() - t0 < 1.0 and
              eng.active_call == "step2")
        _check_all_failed(x, y, z, 503, 2.0)
        check("all answered while step2 is still blocked", eng.active_call == "step2" and not g2.go.is_set())
        check("on_fatal called once with code 3, memory guard reason",
              len(r.fatal) == 1 and r.fatal[0][0] == 3 and r.fatal[0][1].startswith("memory guard:"), f"{r.fatal}")
        check("worker.exit_code == 3", r.w.exit_code == 3)
        check("the queue holds only fail_fast's wake-up sentinel", r.w.q.qsize() == 1, f"qsize {r.w.q.qsize()}")
        _check_unhealthy(r, 3, "memory guard")
        n_calls = len(eng.calls)
        g2.go.set()  # the hung run returns: its results must be dropped and the loop must end
        r.thread.join(HANG)
        check("worker thread exits cleanly after step2 returns", not r.thread.is_alive() and not r.loop_exc,
              f"{r.loop_exc}")
        check("no engine call after the hung run (no reset, no step)", len(eng.calls) == n_calls,
              f"{eng.calls[n_calls:]}")
        check("slots stay empty", all(s.job is None and s.cached == [] for s in r.w.slots))
        check("on_fatal still called only once", len(r.fatal) == 1)


def test_http_access_control():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    key = "unit-test-key"
    cfg = SimpleNamespace(host="127.0.0.1", port=0, max_tokens=8, api_key=key,
                          allow_origin=["http://allowed.example"])
    auth = {"Authorization": f"Bearer {key}"}
    with Rig(eng, tok, cfg=cfg, warmup=True) as r:
        h = get(r.port, "/health")
        check("GET /health without a key: 200", h.status == 200 and h.json()["status"] == "ok", f"HTTP {h.status}")
        res = post(r.port, "/v1/completions", comp("hi"))
        check("POST without a key: 401", res.status == 401 and res.headers.get("www-authenticate") == "Bearer",
              f"HTTP {res.status}")
        res = post(r.port, "/v1/completions", comp("hi"), headers={"Authorization": "Bearer wrong"})
        check("POST with a wrong key: 401", res.status == 401, f"HTTP {res.status}")
        res = get(r.port, "/v1/models")
        check("GET /v1/models without a key: 401", res.status == 401, f"HTTP {res.status}")
        res = post(r.port, "/v1/completions", comp("hi"), headers=auth)
        check("POST with the key: 200", res.status == 200 and res.text() == "ok", f"HTTP {res.status} {res.body!r}")
        res = post(r.port, "/v1/completions", comp("hi"), headers={**auth, "Origin": "http://evil.example"})
        check("foreign Origin (with the key): 403", res.status == 403, f"HTTP {res.status}")
        res = get(r.port, "/health", headers={"Origin": "http://evil.example"})
        check("foreign Origin on GET /health: 403", res.status == 403, f"HTTP {res.status}")
        res = post(r.port, "/v1/completions", comp("hi"), headers={**auth, "Origin": "http://allowed.example"})
        check("allowed Origin: 200 with Access-Control-Allow-Origin", res.status == 200 and
              res.headers.get("access-control-allow-origin") == "http://allowed.example", f"HTTP {res.status}")
        res = call(r.port, "POST", "/v1/completions", raw=b'{"prompt": "hi"}',
                   headers={**auth, "Content-Type": "text/plain"})
        check("Content-Type text/plain: 415", res.status == 415, f"HTTP {res.status}")
        h = get(r.port, "/health")
        check("/health still 200 afterwards", h.status == 200, f"HTTP {h.status}")


# ------------------------------------------------------------------ chunked prefill, client EOF, detokenization
PA_SHORT = "A: go"  # 5 tokens: one prompt chunk
RA12 = "abcdefghijkl"  # 12 tokens of reply
PB33 = "B: " + "0123456789" * 3  # 33 tokens: positions 0..31 in 4 chunks of 8, position 32 runs with the first step
RB4 = "wxyz"


def cfg_chunk(n, solo=None, **kw):
    """--prefill-chunk n; a request alone is chunked the same way unless solo is given (--prefill-chunk-solo)"""
    return SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64, prefill_chunk=n,
                           prefill_chunk_solo=n if solo is None else solo, **kw)


class Spy:
    """wraps a Worker method: note(args, result) is appended to calls after each call, then ev is set"""

    def __init__(self, w, name, note=lambda a, r: a):
        self.calls, self.ev = [], threading.Event()
        orig = getattr(w, name)

        def f(*a):
            res = orig(*a)
            self.calls.append(note(a, res))
            self.ev.set()
            return res

        setattr(w, name, f)


def raw_open(port, body, path="/v1/completions", extra=b""):
    """a raw client connection that has sent one complete POST (then `extra` pipelined bytes); returns the socket"""
    c = socket.create_connection(("127.0.0.1", port), timeout=HANG)
    data = json.dumps(body).encode("utf-8")
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n\r\n").encode("ascii")
    c.sendall(head + data + extra)
    return c


def read_headers(c):
    buf = b""
    while b"\r\n\r\n" not in buf:
        d = c.recv(4096)
        if not d:
            break
        buf += d
    return buf


def read_all(c):
    buf = b""
    while True:
        d = c.recv(65536)
        if not d:
            return buf
        buf += d


def wait_eof(job):
    """True once the server side of the job's connection turns readable (the client's FIN / RST has arrived). Reads
    nothing and sets nothing, so the worker's own check_disconnect still makes the call"""
    r, _, _ = select.select([job.sock], [], [], HANG)
    return bool(r)


def _between_decodes(calls, q_dec=0):
    """the number of prefill_chunk calls between consecutive decode runs (step on q_dec, or step2)"""
    counts, n, seen = [], 0, False
    for c in calls:
        if c[0] == "prefill_chunk":
            n += 1
        elif (c[0] == "step" and c[3] == q_dec) or c[0] == "step2":
            if seen:
                counts.append(n)
            seen, n = True, 0
    return counts


def _interleave(tag, chunk, has_conv=False, health=False, solo=None):
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, has_conv=has_conv)
    eng.reply(PA_SHORT, RA12, EOS)
    eng.reply(PB33, RB4, EOS)
    pa, pb = tok(PA_SHORT)["input_ids"], tok(PB33)["input_ids"]
    g = eng.gate("step", 0)  # A's first decode step, held until B is queued
    gh = eng.gate("prefill_chunk", 3) if health else None  # B's third chunk (A's prompt is chunk call 0)
    with Rig(eng, tok, cfg=cfg_chunk(chunk, solo)) as r:
        w = r.w
        turns = Spy(w, "prefill_turn", lambda a, res: (a[0], w.slots[a[0]].state, w.slots[a[0]].prefill_pos))
        a = Bg(post, r.port, "/v1/completions", comp(PA_SHORT))
        check(f"{tag}: A admitted, prompt in one chunk, decoding", g.entered.wait(HANG) and
              w.slots[0].state == "decoding" and eng.chunks(0) == [(0, 4)], f"chunks {eng.chunks(0)}")
        if health:
            h = get(r.port, "/health")
            d = h.json() if h.status == 200 else {}
            check(f"{tag}: /health while A decodes alone: active 1, prefilling 0",
                  d.get("active") == 1 and d.get("prefilling") == 0, f"HTTP {h.status} {d}")
        mark = len(eng.calls)
        b = Bg(post, r.port, "/v1/completions", comp(PB33))
        r.watch.wait(2)
        g.go.set()
        if health:
            ok = gh.entered.wait(HANG)
            h = get(r.port, "/health")
            d = h.json() if h.status == 200 else {}
            check(f"{tag}: /health while B is held in its third chunk: active 2, prefilling 1",
                  ok and h.status == 200 and d.get("active") == 2 and d.get("prefilling") == 1 and
                  w.slots[1].state == "prefilling" and w.slots[1].prefill_pos == 16 and
                  w.slots[0].state == "decoding", f"HTTP {h.status} {d}")
            gh.go.set()
        ra, rb = a.get(), b.get()
        check(f"{tag}: A and B complete (200, slots 0 / 1)",
              ra.status == 200 and rb.status == 200 and ra.text() == RA12 and rb.text() == RB4 and
              ra.json()["timings"]["slot"] == 0 and rb.json()["timings"]["slot"] == 1,
              f"HTTP {ra.status} {ra.body[:150]!r} / {rb.status} {rb.body[:150]!r}")
        later = eng.calls_after(mark)
        if chunk == 8:
            want = [("reset", 1), ("prefill_chunk", 0, 8, 1), ("step", ord("a"), 5, 0),
                    ("prefill_chunk", 8, 16, 1), ("step", ord("b"), 6, 0),
                    ("prefill_chunk", 16, 24, 1), ("step", ord("c"), 7, 0),
                    ("prefill_chunk", 24, 32, 1), ("step2", [ord("d"), pb[32]], [8, 32])]
            check(f"{tag}: B's prompt in 4 chunks (0,8) (8,16) (16,24) (24,32)",
                  eng.chunks(1) == [(0, 8), (8, 16), (16, 24), (24, 32)], f"{eng.chunks(1)}")
        else:
            want = [("reset", 1), ("prefill_chunk", 0, 32, 1), ("step2", [ord("a"), pb[32]], [5, 32])]
            check(f"{tag}: B's prompt in one chunk (0,32)", eng.chunks(1) == [(0, 32)], f"{eng.chunks(1)}")
        check(f"{tag}: exact engine call order after B is queued", later[:len(want)] == want,
              f"got {later[:len(want)]}")
        between = _between_decodes(later)
        check(f"{tag}: at most one prefill chunk between consecutive decode runs of A",
              between and max(between) <= 1, f"{between}")
        b_turns = [t for t in turns.calls if t[0] == 1]
        check(f"{tag}: B prefilling after every chunk but its last, then decoding",
              len(b_turns) == len(eng.chunks(1)) and all(t[1] == "prefilling" for t in b_turns[:-1]) and
              b_turns[-1][1] == "decoding" and b_turns[-1][2] == 32, f"{b_turns}")
        i_last = later.index(want[-2])
        check(f"{tag}: right after B's last chunk B shares a step2 run with A (B's last prompt token at 32)",
              later[i_last + 1] == want[-1] and later[i_last + 1][0] == "step2", f"{later[i_last:i_last + 2]}")
        n2 = sum(1 for c in later if c[0] == "step2")
        before = [c for c in later[:i_last] if c[0] == "step"]
        after = [c for c in later[i_last + 1:] if c[0] == "step"]
        # A runs len(RA12) + 1 decode steps (its EOS included): 1 before B was queued, then these
        check(f"{tag}: B decodes in step2 runs only, A alone in batch-1 steps on q=0 before and after them",
              n2 == len(RB4) + 1 and all(c[3] == 0 for c in before + after) and
              1 + len(before) + n2 + len(after) == len(RA12) + 1,
              f"step2 runs {n2}, A solo steps {len(before)} + {len(after)}")
        check(f"{tag}: state continuity: slot 1 holds exactly B's prompt + reply, slot 0 A's, no engine rule broken",
              eng.hist[1] == pb + tok(RB4)["input_ids"] and eng.hist[0] == pa + tok(RA12)["input_ids"] and
              not eng.violations, f"violations {eng.violations}")
        check(f"{tag}: both slots keep their conversation", w.slots[0].cached == pa + tok(RA12)["input_ids"] and
              w.slots[1].cached == pb + tok(RB4)["input_ids"] and all(x.state == "idle" for x in w.slots))
        check(f"{tag}: worker loop alive", r.thread.is_alive() and w.fault is None and not r.loop_exc)


def _prefill_dummy(tag, has_conv):
    """sub_ok False: slot 1 decoding alone runs batch-2 with slot 0 (prefilling) as the dummy. Attention: token 0 at
    slot 0's next prompt position, overwritten by the next chunk. Conv: the dummy restarts slot 0's prompt from
    position 0, so with slot 1 decoding slot 0's next turn runs the rest of its prompt in one chunk (chunking it would
    restart it on every decode step of slot 1 and starve it); then both decode in step2 runs"""
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, has_conv=has_conv, sub_ok=False)
    ps = "S: hi"
    eng.reply(PB33, RB4, EOS)
    eng.reply(ps, "uvw", EOS)
    pb, pss = tok(PB33)["input_ids"], tok(ps)["input_ids"]
    with Rig(eng, tok, cfg=cfg_chunk(8), serve=False, loop=False) as r:
        w = r.w
        jl = gs.Job(pb, gs.Params({}, {}, 16), False)
        js = gs.Job(pss, gs.Params({}, {}, 16), False)
        w.submit(jl)
        w.submit(js)
        r.thread = threading.Thread(target=r._loop, daemon=True)  # both queued before the first turn
        r.thread.start()
        rl, rs = jl.out.get(timeout=HANG), js.out.get(timeout=HANG)
        check(f"{tag}: both requests complete", rl[0] == "done" and rl[1]["text"] == RB4 and rs[0] == "done" and
              rs[1]["text"] == "uvw" and rl[1]["timings"]["slot"] == 0, f"{rl} {rs}")
        if has_conv:
            # one restart by the dummy, then the rest of slot 0's prompt (0..31) in one chunk while slot 1 decodes,
            # and both decode together; B finishes alone once S is done
            want = [("reset", 0), ("prefill_chunk", 0, 8, 0),
                    ("reset", 1), ("prefill_chunk", 0, 4, 1), ("step2", [0, pss[4]], [0, 4]),
                    ("reset", 0), ("prefill_chunk", 0, 32, 0), ("step2", [pb[32], ord("u")], [32, 5]),
                    ("step2", [ord("w"), ord("v")], [33, 6]), ("step2", [ord("x"), ord("w")], [34, 7]),
                    ("step", ord("y"), 35, 0), ("step", ord("z"), 36, 0)]
            check(f"{tag}: slot 0 not starved: restarted once by the dummy, then its whole prompt in one chunk",
                  eng.chunks(0) == [(0, 8), (0, 32)] and eng.resets.count(0) == 2, f"chunks {eng.chunks(0)}")
            check(f"{tag}: slot 1 keeps S's conversation", w.slots[1].cached == pss + tok("uvw")["input_ids"])
        else:
            want = [("reset", 0), ("prefill_chunk", 0, 8, 0),
                    ("reset", 1), ("prefill_chunk", 0, 4, 1), ("step2", [0, pss[4]], [8, 4]),
                    ("prefill_chunk", 8, 16, 0), ("step2", [0, ord("u")], [16, 5]),
                    ("prefill_chunk", 16, 24, 0), ("step2", [0, ord("v")], [24, 6]),
                    ("prefill_chunk", 24, 32, 0), ("step2", [pb[32], ord("w")], [32, 7])]
            want += [("step", ord(c), 33 + i, 0) for i, c in enumerate(RB4)]  # B alone: its reply, then EOS
        check(f"{tag}: exact engine calls (dummy runs of the prefilling slot 0 between its chunks)",
              eng.calls == want, f"got {eng.calls}")
        check(f"{tag}: every chunk continued the state the engine held; slot 0 ends with exactly B's prompt + reply",
              not eng.violations and eng.hist[0] == pb + tok(RB4)["input_ids"], f"{eng.violations}")
        check(f"{tag}: slot 0 keeps B's conversation", w.slots[0].cached == pb + tok(RB4)["input_ids"])


def test_chunked_prefill_interleave():
    _interleave("chunk 8", 8, health=True)
    _interleave("chunk 0 (whole prompt)", 0)
    _interleave("chunk 8, conv model", 8, has_conv=True)
    _prefill_dummy("dummy, attention", has_conv=False)
    _prefill_dummy("dummy, conv model", has_conv=True)

    # an engine without prefill_chunk: feed(..., last=False) per chunk
    tok = FakeTokenizer()
    eng = FeedOnlyEngine(tok, B=2)
    eng.reply(PB33, RB4, EOS)
    pb = tok(PB33)["input_ids"]
    with Rig(eng, tok, cfg=cfg_chunk(8)) as r:
        check("feed fallback: the engine has no prefill_chunk", not hasattr(eng, "prefill_chunk"))
        res = post(r.port, "/v1/completions", comp(PB33))
        feeds = [c for c in eng.calls if c[0] == "feed"]
        check("feed fallback: 200 and the reply", res.status == 200 and res.text() == RB4,
              f"HTTP {res.status} {res.body[:150]!r}")
        check("feed fallback: positions start..end-1 per chunk (feed of ids[:end + 1], last=False)",
              feeds == [("feed", 0, 0, 9, False), ("feed", 0, 8, 17, False), ("feed", 0, 16, 25, False),
                        ("feed", 0, 24, 33, False)], f"{feeds}")
        check("feed fallback: state holds B's prompt + reply",
              eng.hist[0] == pb + tok(RB4)["input_ids"] and not eng.violations)

    # prefill_chunk option parsing
    check("--prefill-chunk default 512", gs.parse_args(["--model", "m"]).prefill_chunk == 512 and
          gs.DEFAULTS["prefill_chunk"] == 512)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gs.parse_args(["--model", "m", "--prefill-chunk", "-1"])
        rejected = False
    except SystemExit:
        rejected = True
    check("--prefill-chunk -1 rejected", rejected)


def _queued_disconnect(stream):
    tag = "queued, stream" if stream else "queued, non-stream"
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("hold A", "a", EOS)
    eng.reply("hold B", EOS)
    g = eng.gate("step", 0)
    g2 = eng.gate("step2", 0)  # both slots busy until released
    with Rig(eng, tok) as r:
        w = r.w
        canc = Spy(w, "cancelled")
        a = Bg(post, r.port, "/v1/completions", comp("hold A"))
        assert g.entered.wait(HANG), "A never stepped"
        b = Bg(post, r.port, "/v1/completions", comp("hold B"))
        r.watch.wait(2)
        g.go.set()
        check(f"{tag}: both slots busy (batch-2 run held)", g2.entered.wait(HANG) and
              all(x.job is not None and x.state == "decoding" for x in w.slots))
        c = raw_open(r.port, comp("queued C", stream=stream))
        r.watch.wait(3)
        jc = r.watch.jobs[2]
        check(f"{tag}: C waits in the queue with its connection", w.q.qsize() == 1 and jc.sock is not None and
              not jc.cancel, f"queued {w.q.qsize()}")
        if stream:
            hdr = read_headers(c)
            check(f"{tag}: C got the SSE headers", hdr.startswith(b"HTTP/1.1 200"), f"{hdr[:60]!r}")
        c.close()
        check(f"{tag}: the server side sees C's EOF", wait_eof(jc))
        mark = len(eng.calls)
        g2.go.set()
        ra, rb = a.get(), b.get()
        check(f"{tag}: A and B complete", ra.status == 200 and ra.text() == "a" and rb.status == 200 and
              rb.text() == "", f"HTTP {ra.status} {ra.body[:120]!r} / {rb.status} {rb.body[:120]!r}")
        ok = canc.ev.wait(HANG)
        with w._fault_lock:  # admit has returned
            pass
        check(f"{tag}: C answered as cancelled by admit", ok and canc.calls and canc.calls[0][0] is jc and jc.cancel,
              f"{canc.calls}")
        check(f"{tag}: zero engine calls for C (no reset, no prefill_chunk, no step)", eng.calls_after(mark) == [],
              f"{eng.calls_after(mark)}")
        check(f"{tag}: no stale slot state (both idle, conversations of A and B kept, queue empty)",
              all(x.job is None and x.state == "idle" for x in w.slots) and
              w.slots[0].cached == tok("hold A")["input_ids"] + [ord("a")] and
              w.slots[1].cached == tok("hold B")["input_ids"] and w.q.qsize() == 0 and w.served == 2,
              f"cached {[len(x.cached) for x in w.slots]}, served {w.served}")
        res = post(r.port, "/v1/completions", comp("after C"))
        check(f"{tag}: server keeps serving", res.status == 200 and res.text() == "ok",
              f"HTTP {res.status} {res.body[:120]!r}")


def _prefill_disconnect(stream):
    tag = "mid-prefill, stream" if stream else "mid-prefill, non-stream"
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply(PB33, RB4, EOS)
    g = eng.gate("prefill_chunk", 1)  # chunk 1: positions 8..15
    with Rig(eng, tok, cfg=cfg_chunk(8)) as r:
        w = r.w
        fin = Spy(w, "finish")
        d = raw_open(r.port, comp(PB33, stream=stream))
        check(f"{tag}: D held in chunk 1", g.entered.wait(HANG) and eng.chunks(0) == [(0, 8), (8, 16)] and
              w.slots[0].state == "prefilling", f"{eng.chunks(0)}")
        jd = r.watch.jobs[0]
        if stream:
            read_headers(d)
        d.close()
        check(f"{tag}: the server side sees D's EOF", wait_eof(jd))
        mark = len(eng.calls)
        g.go.set()
        ok = fin.ev.wait(HANG)
        with w._fault_lock:  # prefill_turn has dropped the slot state
            pass
        check(f"{tag}: D finished as cancelled before chunk 2", ok and fin.calls[:1] == [(0, "cancelled")] and
              jd.cancel, f"{fin.calls}")
        check(f"{tag}: no further chunk or decode step", eng.calls_after(mark) == [] and
              eng.chunks(0) == [(0, 8), (8, 16)], f"{eng.calls_after(mark)}")
        pb = tok(PB33)["input_ids"]
        check(f"{tag}: slot 0 idle, keeping the 16 positions its two chunks put in the state",
              w.slots[0].job is None and w.slots[0].state == "idle" and w.slots[0].cached == pb[:16] and
              w.served == 1, f"cached {len(w.slots[0].cached)}")
        h = get(r.port, "/health")
        dh = h.json() if h.status == 200 else {}
        check(f"{tag}: /health 200, active 0, prefilling 0, cached [16, 0]",
              dh.get("status") == "ok" and dh.get("active") == 0 and dh.get("prefilling") == 0 and
              dh.get("cached") == [16, 0], f"HTTP {h.status} {dh}")
        mark = len(eng.calls)
        res = post(r.port, "/v1/completions", comp(PB33))
        later = eng.calls_after(mark)
        check(f"{tag}: the same prompt again: 200, cache_n 16, no reset, only chunks (16,24) (24,32)",
              res.status == 200 and res.text() == RB4 and res.json()["timings"]["cache_n"] == 16 and
              res.json()["timings"]["slot"] == 0 and ("reset", 0) not in later and
              [c[1:3] for c in later if c[0] == "prefill_chunk"] == [(16, 24), (24, 32)] and not eng.violations,
              f"HTTP {res.status} {res.body[:120]!r} {later[:4]} {eng.violations}")
        check(f"{tag}: worker loop alive", r.thread.is_alive() and w.fault is None and not r.loop_exc)


def test_client_disconnect_eof():
    _queued_disconnect(stream=False)
    _queued_disconnect(stream=True)
    _prefill_disconnect(stream=False)
    _prefill_disconnect(stream=True)

    # contrast: open clients waiting for a multi-chunk prompt are not cancelled
    for stream in (False, True):
        tag = "open client, stream" if stream else "open client, non-stream"
        tok = FakeTokenizer()
        eng = FakeEngine(tok, B=2)
        eng.reply(PB33, RB4, EOS)
        g = eng.gate("prefill_chunk", 1)
        with Rig(eng, tok, cfg=cfg_chunk(8)) as r:
            w = r.w
            fin = Spy(w, "finish")
            x = Bg(post, r.port, "/v1/completions", comp(PB33, stream=stream))
            ok = g.entered.wait(HANG)
            r.watch.wait(1)
            jx = r.watch.jobs[0]
            check(f"{tag}: check_disconnect is False while the client waits", ok and jx.check_disconnect() is False and
                  not jx.cancel)
            g.go.set()
            res = x.get()
            text = res.sse()[0] if stream else (res.text() if res.status == 200 else None)
            check(f"{tag}: completes with the full reply after 4 chunks", res.status == 200 and text == RB4 and
                  eng.chunks(0) == [(0, 8), (8, 16), (16, 24), (24, 32)] and fin.calls == [(0, "stop")],
                  f"HTTP {res.status} {res.body[:150]!r} chunks {eng.chunks(0)} {fin.calls}")

    # pipelined bytes of a next request are data, not EOF: sent after the server has read the request (so they sit in
    # the socket, not in the handler's read buffer) while the prompt is held in chunk 0
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply(PB33, RB4, EOS)
    g = eng.gate("prefill_chunk", 0)
    with Rig(eng, tok, cfg=cfg_chunk(8)) as r:
        c = raw_open(r.port, comp(PB33))
        ok = g.entered.wait(HANG)
        jp = r.watch.jobs[0]
        c.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        check("pipelined: the next request's bytes wait in the server's socket", ok and wait_eof(jp) and
              jp.sock.recv(1, socket.MSG_PEEK) == b"G")
        g.go.set()
        data = read_all(c)
        c.close()
        check("pipelined: the request completes (not cancelled), then the pipelined GET /health is answered",
              data.startswith(b"HTTP/1.1 200") and data.count(b"HTTP/1.1 200") == 2 and
              b'"text": "' + RB4.encode() + b'"' in data and b'"status": "ok"' in data and not jp.cancel and
              eng.chunks(0) == [(0, 8), (8, 16), (16, 24), (24, 32)], f"{data[:300]!r}")


def test_prefill_chunk_error_isolation():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply(PA_SHORT, RA12, EOS)
    eng.reply(PB33, RB4, EOS)
    pa = tok(PA_SHORT)["input_ids"]
    g = eng.gate("step", 0)
    eng.gate("prefill_chunk", 2, exc=RuntimeError("fake chunk bug"), block=False)  # B's 2nd chunk (A's prompt: 0)
    with Rig(eng, tok, cfg=cfg_chunk(8)) as r:
        w = r.w
        a = Bg(post, r.port, "/v1/completions", comp(PA_SHORT, stream=True))
        check("A decoding in slot 0", g.entered.wait(HANG))
        b = Bg(post, r.port, "/v1/completions", comp(PB33))
        r.watch.wait(2)
        g.go.set()
        rb, ra = b.get(), a.get()
        check("B (slot 1, failing chunk): HTTP 500 with the error", rb.status == 500 and
              "fake chunk bug" in rb.json()["error"]["message"] and rb.json()["error"]["type"] == "server_error",
              f"HTTP {rb.status} {rb.body[:200]!r}")
        text, reason, errors, done = ra.sse()
        check("A (slot 0, decoding): full streamed reply, no error", ra.status == 200 and text == RA12 and
              reason == "stop" and not errors and done, f"text {text!r} reason {reason} errors {errors}")
        check("no fault, on_fatal not called", w.fault is None and not r.fatal, f"{w.fault} {r.fatal}")
        i_bad = eng.calls.index(("prefill_chunk", 8, 16, 1))
        check("no chunk of slot 1 after the failing one, no reset of slot 0 after A started",
              eng.chunks(1) == [(0, 8), (8, 16)] and eng.calls.count(("reset", 0)) == 1 and
              not any(c[0] == "prefill_chunk" for c in eng.calls[i_bad + 1:]), f"{eng.chunks(1)}")
        check("slot 1 idle with cached == [], slot 0 keeps A's conversation",
              w.slots[1].job is None and w.slots[1].state == "idle" and w.slots[1].cached == [] and
              w.slots[0].cached == pa + tok(RA12)["input_ids"] and w.slots[0].state == "idle")
        h = get(r.port, "/health")
        d = h.json() if h.status == 200 else {}
        check("/health 200, active 0, prefilling 0", h.status == 200 and d.get("status") == "ok" and
              d.get("active") == 0 and d.get("prefilling") == 0, f"HTTP {h.status} {d}")
        res = post(r.port, "/v1/completions", comp(PB33))
        check("B again: 200 with its reply", res.status == 200 and res.text() == RB4,
              f"HTTP {res.status} {res.body[:150]!r}")
        check("worker loop alive", r.thread.is_alive() and not r.loop_exc)


class ByteTok:
    """byte-level BPE stand-in: ids 0..2 special (2 = EOS), 3..258 one byte each, 259.. the byte strings `merges`
    (which may split a UTF-8 character); decode turns an unfinished / invalid byte sequence into U+FFFD"""
    eos_token_id = EOS
    chat_template = None

    def __init__(self, merges=()):
        self.merges = list(merges)
        self.V = 259 + len(self.merges)

    def __call__(self, text):
        return {"input_ids": [3 + x for x in text.encode("utf-8")]}

    def piece(self, b):
        return 259 + self.merges.index(b)

    def decode(self, ids, skip_special_tokens=False):
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i < 3:
                if not skip_special_tokens:
                    buf += f"<{i}>".encode("ascii")
            elif i < 259:
                buf.append(i - 3)
            else:
                buf += self.merges[i - 259]
        return buf.decode("utf-8", "replace")


E2, H3, G4 = "\u00e9", "\ud55c", "\U0001F600"  # 2-, 3- and 4-byte UTF-8 characters
FFFD = "\ufffd"


def byte_dec(pieces):
    return lambda ids: b"".join(pieces[i] for i in ids).decode("utf-8", "replace")


def sp_dec(pieces, specials=(), cleanup=False):
    """SentencePiece-style decode: U+2581 is a space, the leading space of the decoded text is dropped; ids in
    specials are skipped (skip_special_tokens=True); cleanup: a rewrite that deletes the space before 's and ,"""
    def dec(ids):
        t = "".join(pieces[i] for i in ids if i not in specials).replace("\u2581", " ")
        t = t[1:] if t.startswith(" ") else t
        if cleanup:
            t = t.replace(" 's", "'s").replace(" ,", ",")
        return t
    return dec


def inc_run(ids, dec):
    d = gs.IncDecoder()
    texts = [d.step(ids[:k], dec) for k in range(1, len(ids) + 1)]
    return texts, d.flush(ids, dec)


def inc_err(ids, dec):
    """None when IncDecoder matches decode on ids: after each token the text equals decode of the longest prefix
    that does not end in an unfinished character, it never shrinks, and flush gives decode(ids). Else a message"""
    texts, final = inc_run(ids, dec)
    full = dec(ids)
    if final != full:
        return f"ids {ids}: flush {final!r} != decode {full!r}"
    prev, held = "", ""
    for k, t in enumerate(texts, 1):
        want = dec(ids[:k])
        if not want.endswith(FFFD):
            held = want
        if t != held:
            return f"ids {ids}: after {k} tokens {t!r}, want {held!r}"
        if not t.startswith(prev):
            return f"ids {ids}: text shrank {prev!r} -> {t!r}"
        prev = t
    return None


def compositions(b, k):
    """every split of the byte string b into k non-empty parts"""
    for cuts in itertools.combinations(range(1, len(b)), k - 1):
        e = (0,) + cuts + (len(b),)
        yield [b[e[i]:e[i + 1]] for i in range(k)]


def test_incremental_detokenize():
    # a) byte-level BPE: 2-, 3- and 4-byte characters split over 1..4 tokens
    for name, ch in (("2-byte e-acute", E2), ("3-byte Hangul", H3), ("4-byte emoji", G4)):
        b = ch.encode("utf-8")
        errs, n = [], 0
        for k in range(1, len(b) + 1):
            for parts in compositions(b, k):
                cases = [[b"a"] + parts + [b"b"]]
                if k >= 2:  # the character's first / last bytes merged with the neighbors
                    cases.append([b"a" + parts[0]] + parts[1:-1] + [parts[-1] + b"b"])
                for pieces in cases:
                    n += 1
                    e = inc_err(list(range(len(pieces))), byte_dec(pieces))
                    if e:
                        errs.append(e)
                    texts, _ = inc_run(list(range(len(pieces))), byte_dec(pieces))
                    if any(FFFD in t for t in texts):
                        errs.append(f"{pieces}: U+FFFD emitted by step: {texts}")
        check(f"byte-level BPE, {name} split over 1..{len(b)} tokens: {n} cases match decode, no U+FFFD emitted",
              not errs, errs[:2])
        # stopping mid-character: step holds the unfinished bytes back, flush emits them as U+FFFD
        errs = []
        for k in range(2, len(b) + 1):
            for parts in compositions(b, k):
                pieces = [b"a"] + parts[:-1]
                ids = list(range(len(pieces)))
                texts, final = inc_run(ids, byte_dec(pieces))
                if texts[-1] != "a" or any(FFFD in t for t in texts) or final != byte_dec(pieces)(ids) or \
                        not final.startswith("a") or not final.endswith(FFFD) or len(final) < 2:
                    errs.append(f"{pieces}: steps {texts}, flush {final!r}")
        check(f"byte-level BPE, {name} cut mid-character: steps hold it back, flush ends in U+FFFD == decode",
              not errs, errs[:2])
    text = f"caf{E2} {H3}{H3} {G4}{G4} ok {E2}{G4}{H3}"
    b = text.encode("utf-8")
    rng = np.random.default_rng(7)
    errs = []
    for _ in range(200):
        cuts = sorted(set(int(x) for x in rng.integers(1, len(b), int(rng.integers(1, len(b))))))
        e = (0,) + tuple(cuts) + (len(b),)
        pieces = [b[e[i]:e[i + 1]] for i in range(len(e) - 1)]
        err = inc_err(list(range(len(pieces))), byte_dec(pieces))
        if err:
            errs.append(err)
    check("byte-level BPE, mixed text in 200 random splits: matches decode", not errs, errs[:2])
    one = [b"a", H3.encode()[:2]]
    texts, final = inc_run([0, 1], byte_dec(one))
    check("flush right after an unfinished 3-byte character: 'a' + U+FFFD", texts == ["a", "a"] and
          final == "a" + FFFD == byte_dec(one)([0, 1]), f"{texts} {final!r}")
    # O(1) decode work per token: the decoded window stays short over a long reply
    lens = []
    pieces = [bytes([97 + i % 26]) for i in range(300)]
    plain = byte_dec(pieces)

    def counting(ids):
        lens.append(len(ids))
        return plain(ids)

    texts, final = inc_run(list(range(300)), counting)
    check("300 tokens: text right, at most 2 decodes per token, each of at most 2 ids",
          final == plain(list(range(300))) and len(lens) <= 2 * 300 + 2 and max(lens) <= 2,
          f"{len(lens)} decodes, longest {max(lens)}")

    # b) SentencePiece: a token's leading space depends on the token before it
    sp = ["\u2581Hello", "\u2581world", ",", "\u2581how", "\u2581are", "\u2581you", "?", "\u2581", "\u2581I", "'m",
          "\u2581fine", "\u2581", "\u2581."]
    dec = sp_dec(sp)
    naive = "".join(dec([i]) for i in range(len(sp)))
    check("SentencePiece: decoding a token alone drops its space (the precondition)",
          dec([1]) != dec([0, 1])[len(dec([0])):] and naive != dec(list(range(len(sp)))), f"{dec([1])!r}")
    e = inc_err(list(range(len(sp))), dec)
    check("SentencePiece: IncDecoder matches decode token by token", e is None, e)
    rng = np.random.default_rng(11)
    errs = [x for x in (inc_err([int(i) for i in rng.integers(0, len(sp), int(rng.integers(1, 14)))], dec)
                        for _ in range(200)) if x]
    check("SentencePiece: 200 random sequences match decode", not errs, errs[:2])

    # c) special tokens skipped (skip_special_tokens=True), interleaved with normal ones
    sps = sp + ["<s>", "</s>", "<|im_end|>"]
    specials = {len(sp), len(sp) + 1, len(sp) + 2}
    dec = sp_dec(sps, specials)
    s0, s1, s2 = sorted(specials)
    seq = [s0, 0, s2, 1, 2, s1, s1, 3, 4, 5, 6, s2]
    e = inc_err(seq, dec)
    check("specials around and between SentencePiece tokens: matches decode ('Hello world, how are you?')",
          e is None and inc_run(seq, dec)[1] == "Hello world, how are you?", e)
    errs = [x for x in (inc_err([int(i) for i in rng.integers(0, len(sps), int(rng.integers(1, 14)))], dec)
                        for _ in range(200)) if x]
    check("specials: 200 random SentencePiece + special sequences match decode", not errs, errs[:2])
    texts, final = inc_run([s0, s1, s2], dec)
    check("only special tokens: nothing emitted, flush ''", texts == ["", "", ""] and final == "", f"{texts} {final!r}")
    ft = FakeTokenizer()

    def fdec(ids):
        return ft.decode(ids, skip_special_tokens=True)

    seq = [5] + ft("hi")["input_ids"] + [7, 8] + ft(" there")["input_ids"] + [3]
    e = inc_err(seq, fdec)
    check("FakeTokenizer specials (ids < 32) skipped: 'hi there'", e is None and inc_run(seq, fdec)[1] == "hi there", e)
    pieces = [b"<x>", b"a", H3.encode()[:1], b"", H3.encode()[1:], b"b"]
    bdec = byte_dec(pieces)
    e = inc_err([0, 1, 2, 3, 4, 5], bdec)
    check("byte-level: an empty token inside a split character", e is None, e)

    # decoder rewrites across the window edge: emitted text is never retracted, no visible character dropped
    check("_align: the emitted prefix found in a rewritten decode", gs.IncDecoder._align("a 's", "a's") == 3 and
          gs.IncDecoder._align("x ", "x,y") == 1 and gs.IncDecoder._align("", "abc") == 0)
    rw = ["\u2581it", "'s", "\u2581", ",", "\u2581ok", "\u2581x"]
    dec = sp_dec(rw, cleanup=True)
    errs = []
    for _ in range(200):
        ids = [int(i) for i in rng.integers(0, len(rw), int(rng.integers(1, 10)))]
        texts, final = inc_run(ids, dec)
        prev = ""
        for t in texts + [final]:
            if not t.startswith(prev):
                errs.append(f"{ids}: shrank {prev!r} -> {t!r}")
                break
            prev = t
        if final.replace(" ", "") != dec(ids).replace(" ", ""):
            errs.append(f"{ids}: {final!r} vs decode {dec(ids)!r}")
    check("rewriting decoder: 200 random sequences never retract text or drop a visible character", not errs,
          errs[:2])

    # d) stop strings with IncDecoder over HTTP, streaming and not: flush() must not undo the cut
    H, G, E = H3.encode(), G4.encode(), E2.encode()
    merges = [H[:2], H[2:] + G[:1], G[1:] + b"ST", b"OP" + E[:1], E[1:] + b" tail", b"ok" + H[:2]]
    tok = ByteTok(merges)
    eng = FakeEngine(tok, B=2, V=tok.V)
    m = [tok.piece(x) for x in merges]
    eng.reply("split-stop", *m[:5], EOS)  # STOP over two tokens, the second ending in half of an e-acute
    eng.reply("emoji-stop", "a", *m[:5], EOS)
    eng.reply("cut-length", "a", m[0], m[1], EOS)
    eng.reply("plain", f"caf{E2} {H3} {G4}", EOS)  # one byte per token
    # EOS right after a token whose decode ends in an unfinished character: step held back "ok" + the partial
    # character, and the EOS finish must flush it ("ok" not dropped; the partial character as U+FFFD == decode)
    eng.reply("eos-held", "a", m[5], EOS)
    cases = [("STOP over split characters", "split-stop", dict(stop=["STOP"]), H3 + G4, "stop"),
             ("multi-byte stop string (emoji)", "emoji-stop", dict(stop=[G4]), "a" + H3, "stop"),
             ("length end inside a character: flush emits U+FFFD", "cut-length", dict(max_tokens=2), "a" + FFFD,
              "length"),
             ("one byte per token, no stop", "plain", {}, f"caf{E2} {H3} {G4}", "stop"),
             ("EOS after a held-back unfinished character: flushed, not dropped", "eos-held", {}, "aok" + FFFD,
              "stop")]
    with Rig(eng, tok) as r:
        for name, pr, kw, want, why in cases:
            res = post(r.port, "/v1/completions", comp(pr, **kw))
            d = res.json() if res.status == 200 else {}
            got = d.get("choices", [{}])[0]
            check(f"{name}: non-streaming text {want!r}", res.status == 200 and got.get("text") == want and
                  got.get("finish_reason") == why, f"HTTP {res.status} {res.body[:200]!r}")
            res = post(r.port, "/v1/completions", comp(pr, stream=True, **kw))
            text, reason, errors, done = res.sse()
            deltas = [e["choices"][0]["text"] for e in res.events() if e != "[DONE]" and "choices" in e and
                      e["choices"][0].get("text")]
            clean = all(FFFD not in x for x in deltas) if FFFD not in want else \
                all(FFFD not in x for x in deltas[:-1]) and deltas[-1].endswith(FFFD)
            check(f"{name}: streaming text {want!r}, U+FFFD only from flush", res.status == 200 and text == want and
                  reason == why and not errors and done and clean, f"text {text!r} deltas {deltas} errors {errors}")


# ------------------------------------------------------------------ wave-1 serving: slots, solo prefill, decode EOF
HDR = "<system>Today is 2 December 2026. You are a helpful assistant.\n"  # a shared header longer than MIN_REUSE
STORY = "user: tell me a long story about the sea " * 12
TITLE = "user: write a title"


def _evict(tag, sub_ok, hdr):
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2, tmax=2048, sub_ok=sub_ok)
    pa, pt = hdr + STORY, hdr + TITLE
    eng.reply(pa, "once upon a time", EOS)
    eng.reply(pt, "Title", EOS)
    eng.reply(hdr + TITLE + " again", "Again", EOS)
    with Rig(eng, tok) as r:
        w = r.w
        ra = post(r.port, "/v1/completions", comp(pa))
        want0 = tok(pa + "once upon a time")["input_ids"]
        check(f"{tag}: the long chat A in slot 0", ra.status == 200 and ra.json()["timings"]["slot"] == 0 and
              w.slots[0].cached == want0, f"HTTP {ra.status} {ra.body[:120]!r}")
        mark = len(eng.calls)
        rt = post(r.port, "/v1/completions", comp(pt))
        t = rt.json()["timings"] if rt.status == 200 else {}
        later = eng.calls_after(mark)
        if sub_ok:
            check(f"{tag}: the unrelated short request goes to slot 1, slot 0 untouched (no reset(0))",
                  t.get("slot") == 1 and t.get("cache_n") == 0 and w.slots[0].cached == want0 and
                  ("reset", 0) not in later and ("reset", 1) in later, f"timings {t}, {later[:3]}")
            _continue_a(r, eng, want0, tag)
            mark = len(eng.calls)
            n1 = len(w.slots[1].cached)
            rt2 = post(r.port, "/v1/completions", comp(hdr + TITLE + " again"))
            t2 = rt2.json()["timings"] if rt2.status == 200 else {}
            check(f"{tag}: the next unrelated request goes to slot 1 again (the smaller state), slot 0 kept",
                  t2.get("slot") == 1 and len(w.slots[0].cached) > len(want0) and
                  ("reset", 0) not in eng.calls_after(mark), f"timings {t2}, slot 1 held {n1}")
        else:
            common = len(hdr) + len("user: ") if len(hdr) + 6 >= 16 else 0
            check(f"{tag}: without sub-BOs the old rule: slot 0 (most kept, lower index), cache_n {common}",
                  t.get("slot") == 0 and t.get("cache_n") == common, f"timings {t}")
        check(f"{tag}: worker loop alive, no engine rule broken", r.thread.is_alive() and w.fault is None and
              not r.loop_exc and not eng.violations, f"{eng.violations}")


def test_slot_eviction_policy():
    _evict("sub_ok, shared system header (Llama-like)", True, HDR)
    _evict("sub_ok, no shared header (Qwen-like)", True, "")
    _evict("no sub_ok, shared header", False, HDR)
    _evict("no sub_ok, no shared header", False, "")
    tok = FakeTokenizer()
    for sub_ok in (True, False):
        eng = FakeEngine(tok, B=2, sub_ok=sub_ok)
        with Rig(eng, tok, serve=False, loop=False) as r:
            w = r.w

            def pick(n0, n1, r0, r1):
                w.slots[0].cached, w.slots[1].cached = list(range(n0)), list(range(n1))
                return w.pick_slot([0, 1], {0: r0, 1: r1})

            if sub_ok:
                cases = [((100, 0, 30, 0), 1, "header-only reuse of a long cache loses to the empty slot"),
                         ((100, 300, 0, 0), 0, "nothing kept: the smaller cache is destroyed"),
                         ((100, 100, 0, 0), 0, "equal caches: the lower index"),
                         ((100, 0, 90, 0), 0, "keeps 90, destroys 10: reuse wins"),
                         ((100, 0, 40, 0), 1, "keeps 40, destroys 60: the empty slot wins"),
                         ((0, 0, 0, 0), 0, "both empty: slot 0")]
            else:
                cases = [((100, 0, 30, 0), 0, "most kept"), ((100, 300, 0, 0), 0, "tie: the lower index"),
                         ((0, 100, 0, 20), 1, "most kept in slot 1")]
            for args, want, what in cases:
                got = pick(*args)
                check(f"pick_slot (sub_ok {sub_ok}): {what}", got == want, f"cached/reuse {args}: got {got}")
    eng = FakeEngine(tok, B=1)
    with Rig(eng, tok, serve=False, loop=False) as r:
        r.w.slots[0].cached = list(range(50))
        check("pick_slot with one slot: slot 0", r.w.pick_slot([0], {0: 0}) == 0)


def test_solo_prefill():
    pb = FakeTokenizer()(PB33)["input_ids"]
    for tag, cfg, want in (("--prefill-chunk 8, solo default 0", cfg_chunk(8, solo=0), [(0, 32)]),
                           ("default options", SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64), [(0, 32)]),
                           ("--prefill-chunk 8, --prefill-chunk-solo 16", cfg_chunk(8, solo=16), [(0, 16), (16, 32)])):
        tok = FakeTokenizer()
        eng = FakeEngine(tok, B=2)
        eng.reply(PB33, RB4, EOS)
        with Rig(eng, tok, cfg=cfg) as r:
            res = post(r.port, "/v1/completions", comp(PB33))
            check(f"lone 33-token prompt, {tag}: chunks {want}", res.status == 200 and res.text() == RB4 and
                  eng.chunks(0) == want and eng.hist[0] == pb + tok(RB4)["input_ids"] and not eng.violations,
                  f"HTTP {res.status} chunks {eng.chunks(0)}")
    # a decoding partner: --prefill-chunk pieces even with lone prompts unchunked
    _interleave("decoding partner, lone prompts unchunked (solo 0)", 8, solo=0)
    # a queued request switches to --prefill-chunk pieces; once the queue is empty again the rest goes in one chunk
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    with Rig(eng, tok, cfg=cfg_chunk(8, solo=0), serve=False, loop=False) as r:
        w = r.w
        ja = gs.Job(pb, gs.Params({}, {}, 8), False)
        w.admit(ja)
        w.submit(gs.Job(tok("waiting")["input_ids"], gs.Params({}, {}, 8), False))
        w.prefill_turn(0)
        c1 = list(eng.chunks(0))
        w.q.get_nowait()
        w.prefill_turn(0)
        check("a request queued: one --prefill-chunk piece (0,8); queue empty again: the rest (8,32) at once",
              c1 == [(0, 8)] and eng.chunks(0) == [(0, 8), (8, 32)] and w.slots[0].state == "decoding",
              f"{c1} then {eng.chunks(0)}")
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=1)
    with Rig(eng, tok, cfg=cfg_chunk(8, solo=0), serve=False, loop=False) as r:
        w = r.w
        w.admit(gs.Job(pb, gs.Params({}, {}, 8), False))
        w.submit(gs.Job(tok("waiting")["input_ids"], gs.Params({}, {}, 8), False))
        w.prefill_turn(0)
        check("B == 1 with a request queued (it cannot run alongside): one chunk", eng.chunks(0) == [(0, 32)],
              f"{eng.chunks(0)}")
    check("--prefill-chunk-solo default 0", gs.parse_args(["--model", "m"]).prefill_chunk_solo == 0 and
          gs.DEFAULTS["prefill_chunk_solo"] == 0)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gs.parse_args(["--model", "m", "--prefill-chunk-solo", "-1"])
        rejected = False
    except SystemExit:
        rejected = True
    check("--prefill-chunk-solo -1 rejected", rejected)


PD = "D: please write a long answer. "
RD = "abcdefghijklmnopqrstuvwxyz0123456789"


def _decode_disconnect(stream):
    tag = "decode EOF, stream (deltas held back)" if stream else "decode EOF, non-stream"
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply(PD, RD, EOS)
    g = eng.gate("step", 2)
    with Rig(eng, tok) as r:
        w = r.w
        fin = Spy(w, "finish")
        # streaming: a 40-character stop string holds every delta back, so no write can fail; only the poll sees it
        c = raw_open(r.port, comp(PD, stream=True, stop=["Z" * 40]) if stream else comp(PD))
        ok = g.entered.wait(HANG)
        jd = r.watch.jobs[0]
        if stream:
            hdr = read_headers(c)
            ok = ok and hdr.startswith(b"HTTP/1.1 200")
        c.close()
        check(f"{tag}: held in its third decode step, the server sees the EOF", ok and wait_eof(jd))
        g.go.set()
        done = fin.ev.wait(HANG)
        with w._fault_lock:
            pass
        steps = [x for x in eng.calls if x[0] in ("step", "step2")]
        check(f"{tag}: finished as cancelled right after that step (3 steps, not {len(RD) + 1})",
              done and fin.calls[:1] == [(0, "cancelled")] and jd.cancel and len(steps) == 3,
              f"{fin.calls} steps {len(steps)}")
        ids = tok(PD)["input_ids"]
        want = ids + tok(RD)["input_ids"][:2]
        check(f"{tag}: slot 0 idle and keeps the positions fed (prompt + 2 reply tokens)",
              w.slots[0].job is None and w.slots[0].state == "idle" and w.slots[0].cached == want and
              eng.hist[0] == want, f"cached {len(w.slots[0].cached)} hist {len(eng.hist[0])}")
        nxt = PD + RD[:2] + " and now something else"
        eng.reply(nxt, "ok2", EOS)
        res = post(r.port, "/v1/completions", comp(nxt))
        t = res.json()["timings"] if res.status == 200 else {}
        check(f"{tag}: the NPU is free: the next request runs at once in slot 0 and keeps that state",
              res.status == 200 and res.text() == "ok2" and t.get("slot") == 0 and t.get("cache_n") == len(want),
              f"HTTP {res.status} timings {t}")
        check(f"{tag}: worker loop alive", r.thread.is_alive() and w.fault is None and not r.loop_exc)


def test_decode_disconnect():
    _decode_disconnect(stream=False)
    _decode_disconnect(stream=True)
    # an open client is never reaped
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply(PD, RD, EOS)
    with Rig(eng, tok) as r:
        res = post(r.port, "/v1/completions", comp(PD))
        check("open client: the whole reply", res.status == 200 and res.text() == RD and
              res.json()["choices"][0]["finish_reason"] == "stop", f"HTTP {res.status} {res.body[:120]!r}")


# ------------------------------------------------------------------ fast sampler
SAMPLE_CASES = [dict(temperature=0.6, top_p=0.9), dict(temperature=0.6, top_k=20, top_p=0.95), dict(temperature=1.0),
                dict(temperature=0.0), dict(temperature=0.0, repetition_penalty=1.1),
                dict(temperature=0.7, min_p=0.05), dict(temperature=0.6, top_p=0.9, repetition_penalty=1.1),
                dict(temperature=0.8, presence_penalty=0.5, frequency_penalty=0.3, top_p=0.9),
                dict(temperature=1.0, repetition_penalty=1.3, presence_penalty=0.2),
                dict(temperature=0.6, top_k=5, repetition_penalty=0.8, frequency_penalty=-0.4),
                dict(temperature=1.2, top_k=3000, top_p=0.99)]


def _bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def test_sampler_fast_path():
    P = gs.Params
    rs = np.random.default_rng(7)
    n = bad = draws = 0
    worst = None
    for V, trials in ((4096, 120), (151936, 3)):
        for _ in range(trials):
            lg = rs.normal(0, 3, V).astype(np.float32)
            prompt = rs.integers(0, V, 200).tolist()
            out = rs.integers(0, V, 30).tolist() + prompt[:5]
            for body in SAMPLE_CASES:
                p = P(body, {}, 16)
                seed = int(rs.integers(1 << 30))
                ra, rb = np.random.default_rng(seed), np.random.default_rng(seed)
                a = gs.sample_ref(lg.copy(), set(prompt) | set(out), list(out), p, ra)
                pen = gs.Penalties(prompt)
                for t in out:
                    pen.add(t)
                b = gs.sample(lg.copy(), None, list(out), p, rb, pen)
                n += 1
                if a != b:
                    bad += 1
                    worst = worst or (V, body, a, b)
                draws += ra.random() != rb.random()
    check(f"fast sampler == sample_ref on {n} random cases (V 4096 and 151936)", bad == 0, f"{bad} differ: {worst}")
    check("fast sampler draws from the rng exactly as sample_ref (one choice per sampled token, none greedy)",
          draws == 0, f"{draws} cases leave the rng elsewhere")
    # plain arguments (no Penalties), with output ids missing from seen (union of the two)
    bad = 0
    for i in range(60):
        lg = rs.normal(0, 2, 600).astype(np.float32)
        seen = set(rs.integers(0, 600, 40).tolist())
        out = rs.integers(0, 600, 12).tolist()
        p = P(SAMPLE_CASES[i % len(SAMPLE_CASES)], {}, 16)
        a = gs.sample_ref(lg.copy(), seen, list(out), p, np.random.default_rng(i))
        b = gs.sample(lg.copy(), seen, list(out), p, np.random.default_rng(i))
        bad += a != b
    check("fast sampler with plain arguments (seen set, output ids not all in it) == sample_ref", bad == 0,
          f"{bad} of 60 differ")
    # bf16-rounded logits (as the NPU returns them): many exact ties; a pick may only move inside a tie group
    bad = same = 0
    for i in range(150):
        lg = _bf16(rs.normal(0, 3, 4096))
        prompt = rs.integers(0, 4096, 100).tolist()
        p = P(SAMPLE_CASES[i % len(SAMPLE_CASES)], {}, 16)
        a = gs.sample_ref(lg.copy(), set(prompt), [], p, np.random.default_rng(i))
        pen = gs.Penalties(prompt)
        b = gs.sample(lg.copy(), None, [], p, np.random.default_rng(i), pen)
        ids, v = pen.penalized(lg, p)
        y = lg.astype(np.float64)
        y[ids] = v
        bad += y[a] != y[b]
        same += a == b
    check("bf16-rounded (tied) logits: the pick has the same penalized logit as sample_ref's", bad == 0,
          f"{bad} of 150 differ in value ({same} identical ids)")
    # incremental penalty state == rebuilt
    prompt = rs.integers(0, 500, 80).tolist()
    pen = gs.Penalties(prompt)
    out = []
    for t in rs.integers(0, 500, 60).tolist():
        pen.add(t)
        out.append(t)
    ref = gs.Penalties(set(prompt) | set(out), out)
    u, c = np.unique(np.asarray(out), return_counts=True)
    check("incremental Penalties equal a rebuilt one", np.array_equal(pen.seen, ref.seen) and
          np.array_equal(pen.out_u, u) and np.array_equal(pen.out_c, c.astype(np.float64)) and pen.n_out == 60 and
          pen.out_in_seen)
    lg = rs.normal(0, 3, 4096).astype(np.float32)
    rb = np.random.default_rng(5)
    gs.sample(lg, set(), [], P(dict(temperature=0.0), {}, 16), rb)
    check("greedy draws nothing from the rng", rb.random() == np.random.default_rng(5).random())
    # the worker samples through its per-request Penalties: same tokens as a seeded sample_ref run
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    with Rig(eng, tok, serve=False, loop=False) as r:
        w = r.w
        job = gs.Job(tok("seeded prompt here")["input_ids"], P(dict(temperature=0.9, top_p=0.95, seed=11,
                                                                     repetition_penalty=1.2), {}, 8), False)
        w.admit(job)
        s = w.slots[0]
        check("admit builds the request's Penalties from its prompt",
              np.array_equal(s.pen.seen, np.unique(job.ids)) and s.pen.n_out == 0)


# ------------------------------------------------------------------ memory guard, sockets, console, OpenAI fields
class _GuardWorker:
    def __init__(self):
        self.fails, self.notes = [], []

    def fail_fast(self, code, reason):
        self.fails.append((code, reason))

    def note_avail(self, a):
        self.notes.append(a)


def _guard_run(seq, lim=2.5):
    """_guard over scripted samples (no sleeping); returns (worker, samples taken)"""
    w, it, taken = _GuardWorker(), iter(seq), []

    class Stop(Exception):
        pass

    def avail():
        try:
            a = next(it)
        except StopIteration:
            raise Stop from None
        taken.append(a)
        return a

    try:
        gs._guard(SimpleNamespace(min_free_gb=lim), avail, worker=lambda: w, sleep=lambda s: None)
    except Stop:
        pass
    return w, taken


def test_memory_guard_debounce():
    w, t = _guard_run([3.0, 2.0, 3.0, 3.0])
    check("guard: one low sample is ignored", not w.fails and len(t) == 4, f"{w.fails}")
    w, t = _guard_run([2.0] * 7 + [3.0] + [2.0] * 7 + [3.0])
    check("guard: 7 low samples in a row (twice) are ignored", not w.fails and len(t) == 16, f"{w.fails}")
    w, t = _guard_run([3.0] + [2.0] * 8 + [3.0])
    check("guard: 8 low samples in a row -> fail_fast(3) at the 8th",
          w.fails and w.fails[0][0] == 3 and w.fails[0][1].startswith("memory guard:") and
          "8 samples" in w.fails[0][1] and len(t) == 9, f"{w.fails} after {len(t)}")
    w, t = _guard_run([3.0, 1.4, 3.0])
    check("guard: under the hard floor (limit - 1 GB) -> fail_fast(3) at once",
          w.fails and w.fails[0][0] == 3 and len(t) == 2, f"{w.fails} after {len(t)}")
    check("guard: the worker sees every sample", w.notes == t, f"{w.notes} vs {t}")
    # soft band over HTTP
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("busy one", "abcdef", EOS)
    g = eng.gate("step", 0)
    with Rig(eng, tok) as r:
        mem = [50.0]
        r.srv.avail_gb = lambda: mem[0]
        a = Bg(post, r.port, "/v1/completions", comp("busy one"))
        ok = g.entered.wait(HANG)
        mem[0] = 2.8  # inside --min-free-gb 2.5 .. 2.5 + SOFT_GB
        res = post(r.port, "/v1/completions", comp("new one"))
        e = res.json().get("error", {}) if res.status == 503 else {}
        check("soft band: a new completion gets 503, Retry-After, error.code low_memory",
              ok and res.status == 503 and res.headers.get("retry-after") == "5" and e.get("code") == "low_memory" and
              e.get("type") == "server_error", f"HTTP {res.status} {res.body[:200]!r}")
        res = post(r.port, "/v1/chat/completions", dict(messages=[dict(role="user", content="hi")]))
        check("soft band: chat completion 503 too", res.status == 503, f"HTTP {res.status}")
        res = post(r.port, "/tokenize", dict(content="abc"))
        check("soft band: /tokenize still answers", res.status == 200, f"HTTP {res.status}")
        h = get(r.port, "/health")
        check("soft band: /health 200 with low_memory true", h.status == 200 and h.json().get("low_memory") is True,
              f"{h.body[:200]!r}")
        g.go.set()
        ra = a.get()
        check("soft band: the request already running completes", ra.status == 200 and ra.text() == "abcdef",
              f"HTTP {ra.status}")
        mem[0] = 3.2
        res = post(r.port, "/v1/completions", comp("new one"))
        h = get(r.port, "/health")
        check("above the band: served again, low_memory false", res.status == 200 and
              h.json().get("low_memory") is False, f"HTTP {res.status} {h.body[:120]!r}")


MAIN_CHILD = r'''
import sys, threading, time, types
sys.path.insert(0, sys.argv[1])
import gen_server_unit as U
import gen_server as gs
U.gs = gs
ge = types.ModuleType("gen_engine")
ge.avail_gb = lambda: 50.0
sys.modules["gen_engine"] = ge
Real = gs.Worker
class W(Real):
    def __init__(self, cfg, avail_gb=None, on_fatal=None):
        tok = U.FakeTokenizer()
        eng = U.FakeEngine(tok, B=2)
        eng.reply("long stream", "x" * 40, U.EOS)
        eng.gate("step", 3)  # the stream stays open until the shutdown
        time.sleep(float(sys.argv[3]))  # "loading"
        super().__init__(cfg, engine=eng, tokenizer=tok, avail_gb=avail_gb, on_fatal=on_fatal, warmup=False)
gs.Worker = W
gs.main(["--model", "fake", "--port", sys.argv[2]])
'''


def _child(port, load_s):
    return subprocess.Popen([sys.executable, "-c", MAIN_CHILD, HERE, str(port), str(load_s)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_sockets_and_shutdown():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("held", "abc", EOS)
    g = eng.gate("step", 0)
    with Rig(eng, tok) as r:
        t0 = time.perf_counter()
        try:
            s2 = gs.make_server(r.w, SimpleNamespace(host="127.0.0.1", port=r.port), name="x", avail_gb=lambda: 50.0)
            s2.server_close()
            dup = False
        except OSError:
            dup = True
        check("a second server on the same live port raises OSError at once", dup and
              time.perf_counter() - t0 < 1.0)
        check("SO_REUSEADDR only off Windows (SO_EXCLUSIVEADDRUSE there)",
              gs.Server.allow_reuse_address == (os.name != "nt"))
        a = Bg(post, r.port, "/v1/completions", comp("held"))
        ok = g.entered.wait(HANG)
        nd = r.watch.jobs[0].sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) if ok else 0
        check("accepted connections have TCP_NODELAY", nd != 0, f"{nd}")
        g.go.set()
        a.get()
    # no worker yet (the model loads after the port is bound)
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    with Rig(eng, tok, serve=False) as r:
        cfg = SimpleNamespace(host="127.0.0.1", port=0, max_tokens=8)
        srv = gs.make_server(None, cfg, name="unit-model", avail_gb=lambda: 50.0)
        st = threading.Thread(target=srv.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
        st.start()
        try:
            port = srv.server_address[1]
            h = get(port, "/health")
            res = post(port, "/v1/completions", comp("early"))
            m = get(port, "/v1/models")
            check("loading: /health 503 status loading", h.status == 503 and h.json().get("status") == "loading",
                  f"HTTP {h.status} {h.body[:120]!r}")
            check("loading: completion and /v1/models 503 (error.code loading, Retry-After)",
                  res.status == 503 and res.json()["error"]["code"] == "loading" and
                  res.headers.get("retry-after") == "5" and m.status == 503, f"HTTP {res.status} {m.status}")
            srv.worker = r.w
            h = get(port, "/health")
            res = post(port, "/v1/completions", comp("early"))
            check("worker set: /health 200 and completions served", h.status == 200 and res.status == 200 and
                  res.text() == "ok", f"HTTP {h.status} {res.status}")
        finally:
            srv.shutdown()
            srv.server_close()
    # /admin/shutdown with a stream in flight
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    eng.reply("long stream", "x" * 30, EOS)
    g = eng.gate("step", 3)
    with Rig(eng, tok) as r:
        w = r.w
        sres = Bg(post, r.port, "/v1/completions", comp("long stream", stream=True))
        ok = g.entered.wait(HANG)
        res = post(r.port, "/admin/shutdown", {})
        rs = sres.get()
        text, reason, errors, done = rs.sse()
        check("shutdown: 200 to the caller", ok and res.status == 200 and res.json().get("status") == "shutting down",
              f"HTTP {res.status}")
        check("shutdown: the active stream gets an error event, then [DONE]", errors == ["server shutting down"] and
              done and reason is None and text == "xxx", f"text {text!r} errors {errors} done {done}")
        r.st.join(HANG)
        check("shutdown: worker stopped with exit code 0, HTTP server stopped",
              w.fault == (0, "server shutting down") and w.exit_code == 0 and not r.st.is_alive() and not r.fatal)
        n = len(eng.calls)
        g.go.set()
        r.thread.join(HANG)
        check("shutdown: the loop ends after the step in flight, no further engine call",
              not r.thread.is_alive() and len(eng.calls) == n, f"{eng.calls[n:]}")
    # main() in a child process
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    p1 = _child(port, 1.5)
    try:
        st = None
        end = time.monotonic() + HANG
        while time.monotonic() < end:
            try:
                h = get(port, "/health", timeout=1)
                st = (h.status, h.json().get("status"))
                break
            except OSError:
                time.sleep(0.05)
        check("main: the port answers while the model loads (503 loading)", st == (503, "loading"), f"{st}")
        t0 = time.perf_counter()
        p2 = _child(port, 0)
        try:
            out2, _ = p2.communicate(timeout=HANG)
        except subprocess.TimeoutExpired:
            p2.kill()
            out2, _ = p2.communicate()
        check("main: a second instance on the port exits at once with an error",
              p2.returncode not in (0, None) and "cannot listen" in out2 and time.perf_counter() - t0 < HANG,
              f"rc {p2.returncode} {out2[-300:]!r}")
        end = time.monotonic() + HANG
        while time.monotonic() < end:
            if get(port, "/health", timeout=1).status == 200:
                break
            time.sleep(0.05)
        c = raw_open(port, comp("long stream", stream=True))
        buf = b""
        while b"data: " not in buf:
            d = c.recv(4096)
            if not d:
                break
            buf += d
        res = post(port, "/admin/shutdown", {})
        buf += read_all(c)
        c.close()
        out1, _ = p1.communicate(timeout=HANG)
        check("main: shutdown mid-stream: the stream ends with an error event and [DONE]",
              res.status == 200 and b'"server shutting down"' in buf and buf.rstrip().endswith(b"data: [DONE]"),
              f"{buf[-200:]!r}")
        check("main: the process exits 0 with GEN_SERVER_DONE", p1.returncode == 0 and "GEN_SERVER_DONE" in out1 and
              "SERVER_READY" in out1, f"rc {p1.returncode} {out1[-400:]!r}")
    finally:
        if p1.poll() is None:
            p1.kill()
            p1.communicate()


def test_console_and_text_io():
    release, lines = threading.Event(), []

    def sink(line):
        release.wait(HANG)
        lines.append(line)

    pump = gs.LogPump(sink)
    saved = gs.log, gs._PUMP
    gs.log, gs._PUMP = ORIG_LOG, pump
    try:
        t0 = time.perf_counter()
        gs.log("first line")
        gs.log("second", "line", 3)
        check("log() returns at once while the console is blocked", time.perf_counter() - t0 < 0.5)
        tok = FakeTokenizer()
        eng = FakeEngine(tok, B=2)
        with Rig(eng, tok) as r:
            res = Bg(post, r.port, "/v1/completions", comp("while blocked")).get()
            h = get(r.port, "/health")
            check("console blocked: a request completes (its log line is written under _fault_lock)",
                  res.status == 200 and res.text() == "ok" and h.status == 200, f"HTTP {res.status} {h.status}")
            Bg(r.w.fail_fast, 3, "memory guard: console test").get()
            check("console blocked: fail_fast completes and on_fatal runs", r.fatal and r.fatal[0][0] == 3)
            check("console blocked: nothing written yet", not lines, f"{lines[:2]}")
            release.set()
            drained = pump.drain(HANG)
        check("console unblocked: every line written, in order", drained and lines[0].endswith(" first line") and
              lines[1].endswith(" second line 3") and any("request (slot 0)" in x for x in lines) and
              any("FATAL (exit 3)" in x for x in lines), f"{lines}")
    finally:
        release.set()
        gs.log, gs._PUMP = saved
    if os.name != "nt":
        check("quickedit_off: no-op (False) off Windows", gs.quickedit_off() is False)
    gs.text_io_guard()
    init = subprocess.Popen.__init__
    gs.text_io_guard()
    check("text_io_guard is idempotent (Popen wrapped once)", subprocess.Popen.__init__ is init and
          getattr(init, "_errors_default", False))
    res = subprocess.run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok \\xc3\\x28 end')"],
                         capture_output=True, text=True, timeout=HANG)
    check("text-mode subprocess output with invalid UTF-8: decoded with backslash escapes, not lost",
          res.stdout == "ok \\xc3( end", f"{res.stdout!r}")


def test_openai_compat():
    tok = FakeTokenizer()
    eng = FakeEngine(tok, B=2)
    long_p = "usage check prompt that is long enough. "
    eng.reply(long_p, "abc", EOS)
    msgs = [dict(role="user", content="usage chat")]
    eng.reply(FakeTokenizer.render(msgs), "hi", EOS)
    with Rig(eng, tok) as r:
        for raw, nm in ((b"[]", "a list"), (b'"x"', "a string"), (b"3", "a number")):
            res = call(r.port, "POST", "/v1/completions", raw=raw)
            check(f"body {nm}: 400 JSON error", res.status == 400 and
                  res.json()["error"]["type"] == "invalid_request_error", f"HTTP {res.status} {res.body[:120]!r}")
        for extra, nm in ((dict(n="x"), "n 'x'"), (dict(n=2), "n 2"), (dict(n=True), "n true"), (dict(n=1.5), "n 1.5"),
                          (dict(stream=True, stream_options="x"), "stream_options 'x'"),
                          (dict(stream_options=[1]), "stream_options [1]")):
            res = post(r.port, "/v1/completions", comp("x", **extra))
            e = res.json().get("error", {}) if res.status == 400 else {}
            check(f"{nm}: 400 JSON error with param", e.get("param") in ("n", "stream_options"),
                  f"HTTP {res.status} {res.body[:160]!r}")
        res = post(r.port, "/v1/completions", comp(long_p, n=1))
        res2 = post(r.port, "/v1/completions", comp(long_p, n=None))
        check("n 1 and n null: 200", res.status == 200 and res2.status == 200, f"HTTP {res.status} {res2.status}")
        res = post(r.port, "/v1/completions", comp(long_p + "abc and more"))
        d = res.json() if res.status == 200 else {}
        u = d.get("usage", {})
        check("non-stream usage: prompt_tokens_details.cached_tokens == timings.cache_n (> 0 on a continuation)",
              u.get("prompt_tokens_details", {}).get("cached_tokens") == d.get("timings", {}).get("cache_n") > 0 and
              u.get("total_tokens") == u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
              f"usage {u} timings {d.get('timings')}")
        for chat in (False, True):
            body = (dict(messages=msgs) if chat else comp(long_p)) | dict(stream=True,
                                                                          stream_options=dict(include_usage=True))
            res = post(r.port, "/v1/chat/completions" if chat else "/v1/completions", body)
            ev = res.events()
            nm = "chat" if chat else "text"
            ok = len(ev) >= 3 and ev[-1] == "[DONE]"
            uc, fin = (ev[-2], ev[-3]) if ok else ({}, {})
            want_n = len(tok.apply_chat_template(msgs)["input_ids"]) if chat else len(tok(long_p)["input_ids"])
            check(f"include_usage, {nm}: the last chunk before [DONE] has choices [] and the usage",
                  ok and uc.get("choices") == [] and uc.get("usage", {}).get("prompt_tokens") == want_n and
                  uc["usage"]["completion_tokens"] == (2 if chat else 3) and
                  uc["usage"]["prompt_tokens_details"]["cached_tokens"] == fin.get("timings", {}).get("cache_n") and
                  uc.get("object") == ("chat.completion.chunk" if chat else "text_completion"), f"{ev[-3:]}")
            check(f"include_usage, {nm}: the finish chunk keeps its usage, every other chunk has usage null",
                  ok and fin["choices"][0]["finish_reason"] == "stop" and fin.get("usage") == uc.get("usage") and
                  all("usage" in e and e["usage"] is None for e in ev[:-3]), f"{ev[:2]}")
        res = post(r.port, "/v1/completions", comp(long_p, stream=True))
        ev = res.events()
        check("no include_usage: no usage chunk and no usage keys", ev[-1] == "[DONE]" and
              all("usage" not in e for e in ev[:-1]) and ev[-2]["choices"], f"{ev[-2:]}")
        res = post(r.port, "/v1/completions", comp("y" * 300))
        e = res.json().get("error", {}) if res.status == 400 else {}
        check("prompt over the cache: 400, error.code context_length_exceeded, param prompt",
              e.get("code") == "context_length_exceeded" and e.get("param") == "prompt", f"HTTP {res.status} {e}")
        res = post(r.port, "/v1/chat/completions", dict(messages=[dict(role="user", content="y" * 300)]))
        e = res.json().get("error", {}) if res.status == 400 else {}
        check("chat over the cache: param messages", e.get("code") == "context_length_exceeded" and
              e.get("param") == "messages", f"HTTP {res.status} {e}")


# ------------------------------------------------------------------ speculative decoding (--spec, shared_kv)
def _lookup_ref(h, min_n, max_n):
    """PromptLookup.draft by brute force: the longest suffix (max_n..min_n) seen before, its latest occurrence"""
    L = len(h)
    for n in range(max_n, min_n - 1, -1):
        if L > n:
            suf = h[L - n:]
            for e in range(L - 1, n - 1, -1):
                if h[e - n:e] == suf:
                    return h[e]
    return None


def test_prompt_lookup():
    import gen_spec as gsp
    import spec_draft as sd
    PL = sd.PromptLookup
    check("lookup: 3-token suffix seen before proposes the token after it", PL([1, 2, 3, 4, 9, 1, 2, 3]).draft() == 4)
    check("lookup: the longest suffix wins over a more recent shorter one",
          PL([5, 2, 3, 7, 1, 2, 3, 8, 5, 2, 3]).draft() == 7)
    check("lookup: the most recent occurrence of the suffix wins", PL([1, 2, 7, 1, 2, 8, 1, 2]).draft() == 8)
    check("lookup: miss (no earlier suffix) is None", PL([1, 2, 3, 4]).draft() is None)
    check("lookup: empty / one-token history is None", PL([]).draft() is None and PL([7]).draft() is None)
    check("lookup: min_n=2 ignores a 1-token match, min_n=1 takes it",
          PL([5, 6, 5]).draft() is None and PL([5, 6, 5], min_n=1).draft() == 6)
    check("lookup: [7, 7] needs min_n=1; [7, 7, 7] matches (7, 7)",
          PL([7, 7]).draft() is None and PL([7, 7], min_n=1).draft() == 7 and PL([7, 7, 7]).draft() == 7)
    pl = PL([1, 2, 3])
    pl.push(1)
    pl.push(2)
    check("lookup: push keeps the index current (1 2 3 1 2 -> 3)", pl.draft() == 3 and len(pl) == 5)
    pl.reset([4, 5])
    check("lookup: reset forgets the old history", pl.draft() is None and len(pl) == 2)
    for bad in (dict(min_n=0), dict(min_n=3, max_n=2)):
        try:
            PL(**bad)
            ok = False
        except ValueError:
            ok = True
        check(f"lookup: {bad} refused", ok)
    rng = np.random.default_rng(5)
    bad = []
    for trial in range(60):
        mn, mx = int(rng.integers(1, 3)), int(rng.integers(3, 6))
        vocab = int(rng.integers(2, 6))
        h = [int(x) for x in rng.integers(0, vocab, size=int(rng.integers(0, 40)))]
        pl = PL(min_n=mn, max_n=mx)
        for i, x in enumerate(h):
            pl.push(x)
            want = _lookup_ref(h[:i + 1], mn, mx)
            if pl.draft() != want:
                bad.append((trial, i, pl.draft(), want))
    check("lookup: incremental index equals brute force on 60 random histories (every prefix)", not bad, str(bad[:3]))


class _ToyModel:
    """a deterministic 'model' over a KV state: the next token depends only on the tokens at positions 0..p (period-3
    copies with a break every 5 positions, so drafts are kept and rejected), and writes are checked like the engine's
    (a run at position p needs positions 0..p-1 held)"""

    def __init__(self, eos=2):
        self.h, self.eos, self.bad, self.runs = [], eos, [], 0

    def nxt(self, h):
        L = len(h)
        if (h[-1] * 13 + L) % 61 == 0:
            return self.eos
        if L >= 3 and L % 5:
            return h[-3]
        return 10 + (h[-1] * 7 + L) % 40

    def write(self, tok, t):
        if t > len(self.h):
            self.bad.append(f"run at {t} past the {len(self.h)} positions held")
        self.h = self.h[:t] + [tok]

    def step(self, tok, t):
        self.runs += 1
        self.write(tok, t)
        return self.nxt(self.h)

    def verify(self, tok, d, t):
        self.runs += 1
        self.write(tok, t)
        lg0 = self.nxt(self.h)
        self.write(d, t + 1)
        return lg0, self.nxt(self.h)


def test_spec_generate_loop():
    import gen_spec as gsp
    import spec_draft as sd
    rng = np.random.default_rng(11)
    pick = lambda lg: lg  # noqa: E731  (the toy logits are the token itself)
    tot = dict(steps=0, verifies=0, accepted=0)
    diff, bad, fewer = [], [], 0
    for trial in range(80):
        prompt = [int(x) for x in rng.integers(10, 50, size=int(rng.integers(1, 24)))]
        n = int(rng.integers(1, 60))
        m = _ToyModel()
        lg = m.step(prompt[0], 0)
        for t in range(1, len(prompt)):
            lg = m.step(prompt[t], t)
        plain, t, x = [], len(prompt), lg
        while True:
            tok = pick(x)
            plain.append(tok)
            if tok == m.eos or len(plain) >= n:
                break
            x = m.step(tok, t)
            t += 1
        runs_plain = m.runs
        m2 = _ToyModel()
        lg = None
        for t in range(len(prompt)):
            lg = m2.step(prompt[t], t)
        st = {}
        out = sd.spec_generate(m2.step, m2.verify, lg, len(prompt), n, pick, sd.PromptLookup(prompt), eos={m2.eos},
                                tmax=len(prompt) + n + 1, stats=st)
        for k in tot:
            tot[k] += st[k]
        if out != plain:
            diff.append((trial, plain[:12], out[:12]))
        bad += m2.bad
        fewer += m2.runs <= runs_plain
    check("spec_generate: same tokens as the plain greedy loop (80 random prompts and lengths)", not diff, str(diff[:2]))
    check("spec_generate: no run reads past the positions held", not bad, str(bad[:3]))
    check("spec_generate: drafts were kept and rejected", tot["accepted"] > 0 and tot["verifies"] > tot["accepted"],
          str(tot))
    check("spec_generate: never more NPU runs than plain decoding", fewer == 80, f"{fewer}/80")
    m = _ToyModel()
    lgs = [m.step(t_, i) for i, t_ in enumerate([20, 21, 22, 20, 21])]
    out = sd.spec_generate(m.step, m.verify, lgs[-1], 5, 50, pick, sd.PromptLookup([20, 21, 22, 20, 21]),
                            eos={m.eos}, tmax=6)
    check("spec_generate: no verify whose draft would land at tmax", not m.bad and len(out) >= 1)


class SpecEngine:
    """an engine with tune batch=2 shared_kv=1 as the worker sees it: one sequence of state (nseq 1), step (the
    batch-1 program) and step_verify (tok at t, draft at t + 1). The logits are a deterministic function of the tokens
    the state holds at positions 0..p (so a verify row and a plain step at the same position give identical logits,
    which the real programs do up to rounding): copy the token 4 back, a break every 6 positions, graded runner-up
    logits so penalties and sampling have something to choose from. verify=False: the same model without
    step_verify / shared_kv (the plain reference)"""

    def __init__(self, tok, tmax=256, verify=True):
        self.tok, self.tmax = tok, tmax
        self.B = 2 if verify else 1
        self.nseq = 1
        self.sub_ok = False
        self.spec = FakeSpec(VOCAB)
        self.t_insts, self.calls, self.gates, self.bad = [], [], [], []
        self.h = []
        if verify:
            self.shared_kv = True
            self.step_verify = self._verify

    def lg(self, upto):
        h = self.h[:upto]
        L = len(h)
        nxt = h[-4] if L >= 4 and L % 6 else 97 + (h[-1] * 7 + L) % 26
        a = np.array([-((c * 7 + L) % 11) * 0.25 for c in range(self.spec.V)], dtype=np.float32)
        a[:32] = -9.0  # no special tokens (EOS 2) from the toy model: replies end by max_tokens
        a[nxt] = 4.0
        return FakeLogits(a)

    def _write(self, tok, t):
        if t > len(self.h):
            self.bad.append(f"run at {t} past the {len(self.h)} positions held")
        if t >= self.tmax:
            self.bad.append(f"run at {t} >= tmax {self.tmax}")
        self.h = self.h[:t] + [int(tok)]

    def reset(self, q=None):
        self.calls.append(("reset", q))
        self.h = []

    def feed(self, ids, start=0, q=0, last=True):
        self.calls.append(("feed", start, len(ids), last))
        ids = list(ids)
        self.h = self.h[:start] + (ids[start:] if last else ids[start:-1])
        return self.lg(len(self.h)) if last else None

    def prefill_chunk(self, ids, start, end, q=0, gemm=None):
        self.calls.append(("prefill_chunk", start, end))
        if start > len(self.h) or list(self.h[:start]) != list(ids[:start]):
            self.bad.append(f"chunk from {start} over a different state")
        self.h = self.h[:start] + list(ids[start:end])

    def step(self, tok, t, q=0):
        assert q == 0, q
        self.calls.append(("step", int(tok), int(t)))
        self._write(tok, t)
        return self.lg(t + 1)

    def _verify(self, tok, d, t):
        self.calls.append(("verify", int(tok), int(d), int(t)))
        if t + 1 >= self.tmax:
            raise ValueError(f"step_verify at position {t}: needs t + 1 < tmax ({self.tmax})")
        self._write(tok, t)
        self._write(d, t + 1)
        return self.lg(t + 1), self.lg(t + 2)

    def step2(self, toks, ts):
        self.bad.append("step2 on a shared_kv engine")
        raise ValueError("shared_kv=1: step_verify")


SPEC_CASES = [  # (prompt, extra request fields)
    ("abcdabcdabcdab", dict(max_tokens=40)),
    ("the cat sat on the mat. the cat sat on the", dict(max_tokens=33)),
    ("xyzzy plugh xyzzy", dict(max_tokens=1)),
    ("xyzzy plugh xyzzy", dict(max_tokens=2)),
    ("qwertyqwerty", dict(max_tokens=25, presence_penalty=6.0)),
    ("repeat repeat repeat", dict(max_tokens=30, repetition_penalty=1.3)),
    ("abcabcabcabc", dict(max_tokens=30, stop=["cab"])),
    ("hello hello hello", dict(max_tokens=20, temperature=0.8, seed=7)),
]


def _spec_run(verify, cases, tmax=256, stream=False):
    tok = FakeTokenizer(chat_template=None)
    eng = SpecEngine(tok, tmax=tmax, verify=verify)
    out = []
    with Rig(eng, tok, cfg=SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64, spec=verify)) as r:
        for prompt, kw in cases:
            body = comp(prompt, return_tokens=True, stream=stream, **dict(dict(temperature=0.0), **kw))
            res = post(r.port, "/v1/completions", body)
            if stream:
                text, reason, errors, done = res.sse()
                toks = next((e.get("tokens") for e in res.events() if isinstance(e, dict) and "tokens" in e), None)
                out.append((res.status, text, toks, reason, errors))
            else:
                d = res.json() if res.status == 200 else {}
                out.append((res.status, d.get("choices", [{}])[0].get("text"), d.get("tokens"),
                            d.get("choices", [{}])[0].get("finish_reason"), d.get("timings", {})))
        health = get(r.port, "/health").json()
        slots = len(r.w.slots)
    return out, eng, health, slots


def test_spec_server():
    plain, e0, h0, _ = _spec_run(False, SPEC_CASES)
    spec, e1, h1, slots = _spec_run(True, SPEC_CASES)
    for (prompt, kw), a, b in zip(SPEC_CASES, plain, spec):
        check(f"--spec reply == plain reply for {prompt[:16]!r} {kw}", a[:4] == b[:4] and a[0] == 200,
              f"plain {a[:4]} spec {b[:4]}")
    ver = [c for c in e1.calls if c[0] == "verify"]
    kept = sum(1 for b in spec if b[4].get("spec_accepted"))
    acc = sum(b[4].get("spec_accepted", 0) for b in spec)
    nv = sum(b[4].get("spec_verifies", 0) for b in spec)
    check("--spec: verify runs happened, drafts kept and rejected (timings.spec_verifies / spec_accepted)",
          len(ver) == nv and 0 < acc < nv and kept > 0, f"verify calls {len(ver)}, timings {nv} / {acc}")
    check("--spec: the shared_kv engine never runs step2 and no run reads past its state",
          not e1.bad and not e0.bad, f"{e1.bad[:3]} {e0.bad[:3]}")
    check("--spec: fewer NPU runs than plain decoding for the same replies",
          sum(1 for c in e1.calls if c[0] in ("step", "verify")) < sum(1 for c in e0.calls if c[0] == "step"))
    # a sampled request (temperature > 0) never verifies: same rng draws, same reply (last case)
    t_s = [c for c in e1.calls[-40:] if c[0] == "verify"]
    check("--spec: a sampled request runs plain steps only", spec[-1][4].get("spec_verifies") == 0 and
          plain[-1][:4] == spec[-1][:4], f"{spec[-1][4]} {t_s[:2]}")
    # max_tokens 1: the first token ends the reply, a draft's logits would be unused; max_tokens 2: one verify run
    # can give both tokens, and none after it (the second token ends the reply)
    check("--spec: max_tokens 1 never verifies, max_tokens 2 at most once",
          spec[2][4].get("spec_verifies") == 0 and spec[3][4].get("spec_verifies", 9) <= 1, f"{spec[2][4]} {spec[3][4]}")
    check("--spec: /health spec true, one slot; plain /health spec false",
          h1.get("spec") is True and slots == 1 and h0.get("spec") is False, f"{h1.get('spec')} {slots} {h0.get('spec')}")
    # streaming gives the same tokens and text
    ps, _, _, _ = _spec_run(False, SPEC_CASES[:3], stream=True)
    ss, _, _, _ = _spec_run(True, SPEC_CASES[:3], stream=True)
    check("--spec streaming == plain streaming (text, tokens, reason)", [x[:4] for x in ps] == [x[:4] for x in ss],
          f"{ps[0][:4]} vs {ss[0][:4]}")
    # the cache edge: a prompt that leaves fewer positions than max_tokens; no verify at t + 1 >= tmax
    edge = [("abcabcabcabcabcabcabcabc", dict(max_tokens=64))]
    pe, _, _, _ = _spec_run(False, edge, tmax=32)
    se, ee, _, _ = _spec_run(True, edge, tmax=32)
    check("--spec at the cache end: same reply (length), no run at tmax", pe[0][:4] == se[0][:4] and not ee.bad and
          se[0][3] == "length", f"{pe[0][:4]} {se[0][:4]} {ee.bad[:2]}")
    # a continuation keeps the state of the accepted tokens only (a rejected draft's slot is not 'cached')
    tok = FakeTokenizer(chat_template=None)
    eng = SpecEngine(tok, verify=True)
    with Rig(eng, tok, cfg=SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64, spec=True)) as r:
        a = post(r.port, "/v1/completions", comp("abcdabcdabcdabcdabcd", temperature=0.0, max_tokens=24,
                                                 return_tokens=True)).json()
        prompt2 = "abcdabcdabcdabcdabcd" + a["choices"][0]["text"] + "abcd"
        b = post(r.port, "/v1/completions", comp(prompt2, temperature=0.0, max_tokens=24, return_tokens=True)).json()
    tok2 = FakeTokenizer(chat_template=None)
    eng2 = SpecEngine(tok2, verify=False)
    with Rig(eng2, tok2, cfg=SimpleNamespace(host="127.0.0.1", port=0, max_tokens=64)) as r:
        b2 = post(r.port, "/v1/completions", comp(prompt2, temperature=0.0, max_tokens=24, return_tokens=True)).json()
    check("--spec continuation: kept prefix reused, reply == a fresh plain run",
          b["timings"]["cache_n"] > 0 and b["tokens"] == b2["tokens"] and not eng.bad,
          f"cache_n {b['timings']['cache_n']}, {b['tokens'][:8]} vs {b2['tokens'][:8]}, {eng.bad[:2]}")


def test_spec_options_and_plan():
    import tempfile
    import gen_spec as gsp
    import spec_draft as sd
    t = gs.parse_tune(SimpleNamespace(spec=True, batch=1, w4=True))
    check("--spec: tune batch=2 shared_kv=1 (over --batch 1)", (t.batch, t.shared_kv, t.w4) == (2, 1, 1))
    t = gs.parse_tune(SimpleNamespace(batch=2))
    check("no --spec: shared_kv 0, left out of as_dict (compile keys unchanged)",
          t.shared_kv == 0 and "shared_kv" not in t.as_dict())
    for argv, ok in ((["--model", "m", "--spec", "--spec-ngram", "1:3"], True),
                     (["--model", "m", "--spec-ngram", "3:2"], False), (["--model", "m", "--spec-ngram", "x"], False)):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                gs.parse_args(argv)
            got = True
        except SystemExit:
            got = False
        check(f"parse_args {argv[2:]}: {'accepted' if ok else 'refused'}", got == ok)
    for bad in (dict(shared_kv=2), dict(shared_kv=-1)):
        try:
            gsp.Tune(**bad)
            ok = False
        except ValueError:
            ok = True
        check(f"Tune {bad} refused", ok)
    llama = dict(model_type="llama", architectures=["LlamaForCausalLM"], hidden_size=2048, intermediate_size=5632,
                 num_hidden_layers=22, num_attention_heads=32, num_key_value_heads=4, vocab_size=32000,
                 rms_norm_eps=1e-5, tie_word_embeddings=False, max_position_embeddings=2048, rope_theta=10000.0,
                 hidden_act="silu", bos_token_id=1, eos_token_id=2)
    lfm2 = dict(model_type="lfm2", architectures=["Lfm2ForCausalLM"], hidden_size=2048, intermediate_size=12288,
                block_ff_dim=12288, block_auto_adjust_ff_dim=True, block_ffn_dim_multiplier=1.0, block_multiple_of=256,
                num_hidden_layers=16, num_attention_heads=32, num_heads=32, num_key_value_heads=8, vocab_size=65536,
                norm_eps=1e-5, block_norm_eps=1e-5, conv_L_cache=3, conv_bias=False, conv_dim=2048,
                tie_embedding=True, max_position_embeddings=128000, rope_theta=1000000.0, eos_token_id=7,
                layer_types=["conv", "conv", "full_attention"] * 5 + ["conv"])
    with tempfile.TemporaryDirectory() as td:
        dirs = {}
        for name, c in (("llama", llama), ("lfm2", lfm2)):
            dirs[name] = os.path.join(td, name)
            os.makedirs(dirs[name])
            with open(os.path.join(dirs[name], "config.json"), "w", encoding="utf-8") as f:
                json.dump(c, f)
        sp = gsp.Spec(dirs["llama"])
        for fmt in (dict(w4=1), dict(w8=1)):
            p1 = gsp.Plan(sp, gsp.Tune(tmax=1024, batch=1, **fmt))
            p2 = gsp.Plan(sp, gsp.Tune(tmax=1024, batch=2, **fmt))
            ps = gsp.Plan(sp, gsp.Tune(tmax=1024, batch=2, shared_kv=1, **fmt))
            same_w = all(getattr(p1, k) == getattr(ps, k) for k in ("W4M", "woff", "WAN", "WBN", "W_SIZE_LM", "FF_W2",
                                                                    "A", "ACTS", "STS", "ST_KV", "KVN"))
            check(f"shared_kv plan {fmt}: weights, per-sequence ACT and ST layout == batch 1", same_w)
            check(f"shared_kv plan {fmt}: state halved vs batch 2 (STN == batch 1's), NSEQ 1",
                  ps.STN == p1.STN and p2.STN - ps.STN == p2.STS and ps.NSEQ == 1 and p2.NSEQ == 2,
                  f"STN b1 {p1.STN} b2 {p2.STN} shared {ps.STN}")
            check(f"shared_kv plan {fmt}: kv_off(i, 0) == kv_off(i, 1) == batch 1's kv_off(i, 0)",
                  all(ps.kv_off(i, 0) == ps.kv_off(i, 1) == p1.kv_off(i, 0) for i in ps.ATT))
            check(f"shared_kv plan {fmt}: same core program macros as batch 2, summary says shared_kv",
                  ps.macros() == p2.macros() and ps.summary().get("shared_kv") == 1 and ps.ACTN == p2.ACTN)
        for kw, why in ((dict(batch=1, shared_kv=1), "batch=2"), (dict(batch=2, shared_kv=1), "short-conv")):
            d = dirs["llama"] if why == "batch=2" else dirs["lfm2"]
            try:
                gsp.Plan(gsp.Spec(d), gsp.Tune(tmax=1024, w4=1, **kw))
                msg = ""
            except ValueError as e:
                msg = str(e)
            check(f"shared_kv refused ({why}): {msg[:90]}", "shared_kv" in msg and why in msg)
        try:
            gsp.Plan(gsp.Spec(dirs["lfm2"]), gsp.Tune(tmax=1024, w4=1, batch=2))
            ok = True
        except ValueError:
            ok = False
        check("lfm2 batch=2 without shared_kv still plans", ok)


TESTS = [test_import_hygiene, test_weight_format, test_params_validation, test_sample_top_p_zero, test_sample_extreme,
         test_stop_earliest_match, test_slot_selection_and_reuse, test_nonfinite_logits_guard, test_sub_bo_slot1_solo,
         test_npu_fault_decode,
         test_npu_fault_prefill, test_generic_prefill_error, test_admit_fault_branches, test_memory_guard_fail_fast,
         test_http_access_control, test_chunked_prefill_interleave, test_client_disconnect_eof,
         test_prefill_chunk_error_isolation, test_incremental_detokenize, test_slot_eviction_policy, test_solo_prefill,
         test_decode_disconnect, test_sampler_fast_path, test_memory_guard_debounce, test_sockets_and_shutdown,
         test_console_and_text_io, test_openai_compat, test_prompt_lookup, test_spec_generate_loop, test_spec_server,
         test_spec_options_and_plan]


def main():
    verbose = "-v" in sys.argv[1:]
    t_all = time.perf_counter()
    for fn in TESTS:
        print(f"[{fn.__name__}]", flush=True)
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (one broken test must not stop the others)
            check(f"{fn.__name__} ran to the end", False, f"{type(e).__name__}: {e}")
            traceback.print_exc()
        print(f"  ({time.perf_counter() - t0:.2f}s)", flush=True)
        if gs is None:
            break
    if verbose:
        print("--- server log")
        for line in LOGS:
            print(line)
    print(f"{len(FAILS)} failed, {time.perf_counter() - t_all:.2f}s total")
    if FAILS:
        for f in FAILS:
            print(f"FAILED: {f}")
        print("GEN_SERVER_UNIT_FAILED")
        sys.exit(1)
    print("GEN_SERVER_UNIT_DONE")


if __name__ == "__main__":
    main()
