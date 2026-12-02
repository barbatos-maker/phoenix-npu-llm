# phoenix-npu-llm decode engine as a resident server. One model per process, loaded once (gen_engine.Engine: weights
# packed, NPU programs loaded,
# prompt GEMM warmed up), one NPU worker thread, requests queued. OpenAI-style HTTP on 127.0.0.1 (stdlib only):
#   GET  /health  /v1/models
#   POST /v1/chat/completions   messages (chat template of the model, enable_thinking off unless asked), stream
#   POST /v1/completions        prompt as text or token ids, stream
#   POST /tokenize              {"content": text} -> {"tokens": [...]}
#   POST /admin/shutdown        (127.0.0.1 only; active streams get an error event and [DONE], then the process ends)
# Sampling on the host in numpy (no torch thread pool between tokens): greedy at temperature 0, else temperature /
# top_k / top_p / min_p; repetition_penalty (HF: over prompt + output), presence / frequency penalty (OpenAI: output),
# seed. Unset values come from the model's generation_config.json (do_sample false -> greedy). Stop: the model's end
# tokens, "stop" strings, max_tokens, the cache size (tmax). Extras: ignore_eos, return_tokens, timings in the reply.
# OpenAI fields: stream_options.include_usage (a final usage chunk with choices []), usage.prompt_tokens_details.
# cached_tokens (= timings.cache_n), error.code "context_length_exceeded" for a prompt over the cache.
# Conversation continuation: the engine state keeps the
# last request's prompt + output; a new prompt that starts with the same tokens keeps those positions and processes
# only the rest (models with short conv layers: only when it starts with all of them). "cache_prompt": false turns it
# off for a request; timings.cache_n says how many positions were kept.
# Batch (--batch 2, default): two sequence slots; a second request joins the running one and every NPU run then
# decodes both (the weights are read once for the two); one request alone uses the batch-1 program. Each slot keeps its
# own conversation state; a new request goes to the slot that keeps the most of it (with sub-BO slot sharing: that
# destroys the least cached state, so a short unrelated request does not evict a long chat). A long prompt is fed in
# --prefill-chunk pieces only while another request runs or waits; a client that disconnects is cancelled before
# its next prompt chunk or decode step.
# Speculative decoding (--spec, opt-in): the engine is built with tune batch=2 shared_kv=1 (one sequence slot: the
# state holds one KV cache, half of --batch 2's; a second request waits in the queue). A greedy request (temperature
# 0, penalties allowed) proposes the next token by prompt lookup (spec_draft.PromptLookup over prompt + output) and
# checks it in the same NPU run as the current token (Engine.step_verify): kept when it is the token decoding picks
# anyway, so the reply is the one plain decoding gives (up to batch-1/batch-2 rounding). No draft, a sampled request (temperature > 0), or a token
# budget about to end: the plain batch-1 step. timings.spec_verifies / spec_accepted count the verify runs.
# Access control (one gate before anything else, for GET, POST and OPTIONS, in this order):
#   - a request with an Origin header not listed by --allow-origin (repeatable, default none) gets 403: a web page in a
#     browser on this PC cannot reach the server (simple cross-origin POSTs need no preflight and work on 127.0.0.1)
#   - with --api-key (default: the PHOENIX_NPU_LLM_API_KEY environment variable; empty = no key), everything except
#     GET /health and OPTIONS needs "Authorization: Bearer <key>", else 401
#   - POST: Content-Type must be application/json (415); Content-Length must be given (400) and at most --max-body-mb
#     (default 8; 413, answered without reading the body)
#   OPTIONS (preflight) from an allowed origin gets 204 with the CORS headers; replies to an allowed origin carry
#   Access-Control-Allow-Origin and Vary: Origin. /admin/shutdown also needs the client address 127.0.0.1. A --host that
#   is not a loopback address without a key logs a WARNING at start.
# Reliability: the port is bound exclusively before the model loads (a port in use fails at once; until ready every
# request gets 503, /health status "loading"); the memory guard acts after 2 s below --min-free-gb (at once 1 GB
# under it), and within 0.5 GB above it new completions get 503 with Retry-After; console lines go through one
# thread and QuickEdit is turned off, so a selection in the console window cannot freeze the server.
#   python gen_server.py --model llama-3.2-1b-instruct --w8|--w4 [--port 8095] [--tmax 4096] [--tune k=v] [--think]
#                        [--api-key KEY] [--allow-origin http://host:port] [--max-body-mb 8]
import argparse
import functools
import hmac
import io
import json
import math
import os
import queue
import select
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
from gen_spec import NPUFault, Tune  # noqa: E402  (gen_spec / gen_family / spec_draft: stdlib only, no NPU stack)
from spec_draft import PromptLookup  # noqa: E402

# Set by main(); importing this module has no other side effects (gen_engine / torch / transformers load lazily).
args = None
MODEL = ""
NAME = ""
W = None
SRV = None
LOW = [99.0]
_avail_gb = None

# Option values used when a cfg namespace lacks an attribute (the parser defaults, except api_key: no env lookup).
DEFAULTS = dict(w8=False, w4=False, tmax=4096, tune=[], host="127.0.0.1", port=8095, name="", think=False,
                max_tokens=1024, omp_blocktime="0", min_free_gb=2.5, batch=2, api_key="", allow_origin=[],
                max_body_mb=8, prefill_chunk=512, prefill_chunk_solo=0, spec=False, spec_ngram="2:4")


def opt(cfg, key):
    return getattr(cfg, key, DEFAULTS[key])


def parse_tune(cfg):
    """the engine's Tune from the options: --w8 / --w4 first, then --tune knobs (so --tune w4=1 or --w4 --tune w4=0
    win over the flags). --spec: batch=2 shared_kv=1 (the batch-1 program plus the 2-token verify program on one
    sequence's state) instead of --batch"""
    spec = bool(opt(cfg, "spec"))
    return Tune.parse(opt(cfg, "tune"), tmax=opt(cfg, "tmax"), w8=int(opt(cfg, "w8") or opt(cfg, "w4")),
                      w4=int(opt(cfg, "w4")), batch=2 if spec else opt(cfg, "batch"), shared_kv=int(spec))


def weight_format(tune):
    """the active weight format label of a parsed Tune (w4 always comes with w8)"""
    return "int4" if tune.w4 else ("int8" if tune.w8 else "bf16")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--w8", action="store_true")
    ap.add_argument("--w4", action="store_true", help="4-bit weights (W4A16 g128; LM head uses int4 with exact top-64 host rescoring by default (--tune w4_lm=0 keeps it int8))")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--tune", action="append", default=[], help="knob=value (gen_spec.TUNE_DOC)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--name", default="", help="model name in replies (default: the model folder name)")
    ap.add_argument("--think", action="store_true", help="enable_thinking on by default in chat templates")
    ap.add_argument("--max-tokens", type=int, default=1024, help="default max_tokens")
    ap.add_argument("--omp-blocktime", default="0", help="KMP_BLOCKTIME for torch's OpenMP workers ('default' = unset)")
    ap.add_argument("--min-free-gb", type=float, default=2.5, help="exit when free physical memory drops below this")
    ap.add_argument("--batch", type=int, default=2, choices=(1, 2), help="sequences decoded together (2: two requests "
                    "share each NPU run; one request alone runs the batch-1 program)")
    ap.add_argument("--api-key", default=os.environ.get("PHOENIX_NPU_LLM_API_KEY", ""),
                    help="bearer token required on every request except GET /health (default: env PHOENIX_NPU_LLM_API_KEY)")
    ap.add_argument("--allow-origin", action="append", default=[], help="browser origin allowed to call the server "
                    "(e.g. http://localhost:3000), repeatable; requests with any other Origin header get 403")
    ap.add_argument("--max-body-mb", type=float, default=8, help="largest accepted request body")
    ap.add_argument("--prefill-chunk", type=int, default=512,
                    help="max prompt tokens prefilled per scheduler turn while another request is active or queued "
                    "(0 = whole prompt at once)")
    ap.add_argument("--prefill-chunk-solo", type=int, default=0,
                    help="the same for a request alone (0 = whole prompt at once: chunks then only cost time)")
    ap.add_argument("--spec", action="store_true", help="speculative decoding for greedy requests: prompt-lookup "
                    "drafts checked by a 2-token verify run (tune batch=2 shared_kv=1, overrides --batch; one sequence "
                    "slot, other requests queue; attention-only models). Same replies as without it up to batch-1/batch-2 rounding")
    ap.add_argument("--spec-ngram", default="2:4", help="with --spec: MIN:MAX token suffix lengths the drafter "
                    "looks up (longest first)")
    a = ap.parse_args(argv)
    try:
        mn, mx = (int(x) for x in a.spec_ngram.split(":"))
        PromptLookup(min_n=mn, max_n=mx)
    except ValueError as e:
        ap.error(f"--spec-ngram {a.spec_ngram!r}: MIN:MAX with 1 <= MIN <= MAX ({e})")
    for k in ("prefill_chunk", "prefill_chunk_solo"):
        if getattr(a, k) < 0:
            ap.error(f"--{k.replace('_', '-')} must be >= 0, got {getattr(a, k)}")
    return a


def model_dir(model):
    return model if os.path.isabs(model) else os.path.join(ROOT, "models", model)


def model_name(cfg):
    """--name, else the model folder name"""
    if opt(cfg, "name"):
        return opt(cfg, "name")
    m = getattr(cfg, "model", None)
    return os.path.basename(model_dir(m).rstrip("\\/")) if m else NAME


class LogPump:
    """console lines written by one daemon thread: a console write that blocks (a mouse selection in a conhost
    window with QuickEdit on stops every write until Esc) then blocks only this thread, never a caller such as the
    worker holding its _fault_lock, a request handler or the memory guard"""

    def __init__(self, sink=None):
        self.q = queue.Queue()
        self.sink = sink or (lambda line: print(line, flush=True))
        threading.Thread(target=self._run, daemon=True, name="log").start()

    def put(self, line):
        self.q.put(line)

    def _run(self):
        while True:
            line = self.q.get()
            try:
                self.sink(line)
            except Exception:  # noqa: BLE001  (a log line must never end the thread)
                pass
            finally:
                self.q.task_done()

    def drain(self, timeout=2.0):
        """wait until every queued line is written, at most timeout seconds; False when some are left"""
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks:
            if time.monotonic() >= end:
                return False
            time.sleep(0.01)
        return True


_PUMP = None  # the LogPump once main() has started it (before that, and in tests, log() prints directly)


def log(*a):
    line = " ".join([time.strftime("%H:%M:%S")] + [str(x) for x in a])
    pump = _PUMP
    if pump is None:
        print(line, flush=True)
    else:
        pump.put(line)


def text_io_guard():
    """Korean Windows (cp949) hardening, called first in main() (never at import). stdout / stderr get
    errors="backslashreplace" (and UTF-8 when redirected to a file or pipe), so U+FFFD or an emoji in a log line
    cannot raise; text-mode subprocesses started in this process (aiecc / IRON compiler runs and their reader
    threads, which we cannot edit) default to errors="backslashreplace", so cp949 bytes in a localized tool's output
    no longer kill the reader thread with UnicodeDecodeError and lose the output. Idempotent. Returns True when Python
    runs on Windows without UTF-8 mode (main logs a warning)"""
    for f in (sys.stdout, sys.stderr):
        try:
            enc = (getattr(f, "encoding", "") or "").lower().replace("-", "").replace("_", "")
            if enc != "utf8" and not f.isatty():
                f.reconfigure(encoding="utf-8", errors="backslashreplace")
            else:
                f.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError, io.UnsupportedOperation):
            pass
    import subprocess
    init = subprocess.Popen.__init__
    if not getattr(init, "_errors_default", False):
        @functools.wraps(init)
        def popen_init(self, *a, **kw):
            if kw.get("errors") is None and (kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")):
                kw["errors"] = "backslashreplace"
            init(self, *a, **kw)

        popen_init._errors_default = True
        subprocess.Popen.__init__ = popen_init
    return os.name == "nt" and not sys.flags.utf8_mode


def quickedit_off():
    """Windows console: clear ENABLE_QUICK_EDIT_MODE on the console input, so clicking or selecting in the server's
    console window cannot pause its output (and with it anything that writes to it). True when it was changed; False
    on other systems, without a console (redirected input, a service) or when the call fails"""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k32.GetStdHandle(wintypes.DWORD(-10 & 0xFFFFFFFF))  # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if not h or not k32.GetConsoleMode(h, ctypes.byref(mode)):  # not a console
            return False
        quick_edit, extended = 0x0040, 0x0080  # ENABLE_QUICK_EDIT_MODE, ENABLE_EXTENDED_FLAGS (needed to clear it)
        if not mode.value & quick_edit:
            return False
        return bool(k32.SetConsoleMode(h, (mode.value | extended) & ~quick_edit))
    except Exception:  # noqa: BLE001  (best effort: the server runs without it)
        return False


GUARD_EVERY = 0.25  # seconds between memory samples
GUARD_SAMPLES = 8  # consecutive samples below --min-free-gb before the guard acts (2 s: a transient dip is ignored)
GUARD_HARD_GB = 1.0  # below --min-free-gb minus this the guard acts on the first sample
SOFT_GB = 0.5  # below --min-free-gb plus this, new completions get 503 (Retry-After) and /health low_memory


def _guard(cfg, avail_gb, worker=None, every=GUARD_EVERY, sleep=time.sleep):  # other workloads share this PC
    """worker: a callable returning the running Worker or None (default: the module's W). Acts once available
    memory has stayed below --min-free-gb for GUARD_SAMPLES samples in a row, or at once below --min-free-gb -
    GUARD_HARD_GB. While the model loads (no worker yet) that ends the process; once serving, the worker fails fast
    with code 3 (its on_fatal hook ends the process). Every sample also goes to the worker (lowest available memory
    per request in its log line)"""
    lim = opt(cfg, "min_free_gb")
    floor = lim - GUARD_HARD_GB
    low = 0
    while True:
        a = avail_gb()
        LOW[0] = min(LOW[0], a)
        w = worker() if worker is not None else W
        if w is not None:
            w.note_avail(a)
        low = low + 1 if a < lim else 0
        if a < floor or low >= GUARD_SAMPLES:
            why = f"available {a:.2f} GB < {lim} GB" + (f" for {low} samples" if a >= floor else
                                                         f" (under {floor:g} GB)")
            log(f"MEMORY GUARD: {why} -> exiting")
            if w is None:
                hard_exit(3, drain=0.5)
            w.fail_fast(3, f"memory guard: {why}")
            return
        if low == 1:
            log(f"MEMORY GUARD: available {a:.2f} GB < {lim} GB: exiting if it stays there for "
                f"{GUARD_SAMPLES * every:g} s or drops under {floor:g} GB")
        sleep(every)


# ------------------------------------------------------------------ sampling
class Params:
    def __init__(self, body, gcfg, default_max):
        def pick(key, default):
            # body first, then generation_config.json, then the default; only None falls through
            v = body.get(key)
            if v is not None:
                return v
            v = gcfg.get(key)
            return v if v is not None else default

        def num(key, v):
            # a finite real number; bool is an int subclass, so reject it explicitly
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{key} must be a number, got {v!r}")
            try:
                v = float(v)
            except OverflowError:  # an int too large for a float
                raise ValueError(f"{key} is out of range") from None
            if not math.isfinite(v):
                raise ValueError(f"{key} must be finite, got {v!r}")
            return v

        def integer(key, v):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{key} must be an integer, got {v!r}")
            return v

        greedy_default = not gcfg.get("do_sample", False)
        t = body.get("temperature")
        if t is None:
            t = gcfg.get("temperature")  # "temperature": null in generation_config.json counts as unset
            t = 0.0 if greedy_default else (t if t is not None else 1.0)
        self.temperature = num("temperature", t)
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        self.top_k = integer("top_k", pick("top_k", 0))
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        self.top_p = num("top_p", pick("top_p", 1.0))
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError(f"top_p must be in [0, 1], got {self.top_p}")
        self.min_p = num("min_p", pick("min_p", 0.0))
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")
        self.rep = num("repetition_penalty", pick("repetition_penalty", 1.0))
        if self.rep <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.rep}")
        v = body.get("presence_penalty")
        self.presence = num("presence_penalty", v) if v is not None else 0.0
        v = body.get("frequency_penalty")
        self.frequency = num("frequency_penalty", v) if v is not None else 0.0
        if body.get("max_completion_tokens") is not None:
            self.max_tokens = integer("max_completion_tokens", body["max_completion_tokens"])
        elif body.get("max_tokens") is not None:
            self.max_tokens = integer("max_tokens", body["max_tokens"])
        else:
            self.max_tokens = integer("max_tokens", default_max)
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        stop = body.get("stop")
        if stop is None:
            self.stop = []
        elif isinstance(stop, str):
            self.stop = [stop] if stop else []
        elif isinstance(stop, list):
            if not all(isinstance(s, str) for s in stop):
                raise ValueError("stop must be a string or a list of strings")
            self.stop = [s for s in stop if s]
        else:
            raise ValueError("stop must be a string or a list of strings")
        self.ignore_eos = bool(body.get("ignore_eos", False))
        self.cache_prompt = bool(body.get("cache_prompt", True))
        seed = body.get("seed")
        if seed is not None:
            seed = integer("seed", seed)
            if seed < 0:  # np.random.default_rng rejects negative seeds inside the worker
                raise ValueError(f"seed must be >= 0, got {seed}")
        self.seed = seed

    def as_dict(self):
        return {k: v for k, v in vars(self).items()}


class Penalties:
    """the token ids sample() penalizes, kept up to date per token instead of rebuilt from the whole id list every
    step: seen = the sorted unique ids of the prompt and the output (repetition_penalty), out_u / out_c = the sorted
    unique output ids and how often each was produced (presence / frequency penalty)"""

    def __init__(self, prompt_ids=(), out_ids=()):
        self.seen = np.unique(np.asarray(list(prompt_ids), dtype=np.int64))
        self.out_u = np.zeros(0, dtype=np.int64)
        self.out_c = np.zeros(0, dtype=np.float64)
        self.n_out = 0
        self.out_in_seen = True  # every output id is in seen (always so when built by the worker)
        for t in out_ids:
            self.add(t, seen=False)
        self.out_in_seen = bool(np.isin(self.out_u, self.seen).all())

    @staticmethod
    def _insert(a, t):
        """(array with t, index of t, True when t was new)"""
        i = int(np.searchsorted(a, t))
        if i < len(a) and a[i] == t:
            return a, i, False
        return np.insert(a, i, t), i, True

    def add(self, t, seen=True):
        """one more output id"""
        t = int(t)
        if seen:
            self.seen = self._insert(self.seen, t)[0]
        self.out_u, i, new = self._insert(self.out_u, t)
        if new:
            self.out_c = np.insert(self.out_c, i, 1.0)
        else:
            self.out_c[i] += 1.0
        self.n_out += 1

    def penalized(self, lg, p):
        """(ids, values): the sorted ids whose logit a penalty changes and their penalized float64 logits, with the
        same operations in the same order as sample_ref (repetition first, then presence + frequency * count)"""
        rep = p.rep != 1.0 and len(self.seen) > 0
        pf = bool(p.presence or p.frequency) and self.n_out > 0
        if not rep and not pf:
            return self.seen[:0], np.zeros(0, dtype=np.float64)
        if not pf:
            ids = self.seen
        elif not rep:
            ids = self.out_u
        elif self.out_in_seen:
            ids = self.seen
        else:
            ids = np.union1d(self.seen, self.out_u)
        v = lg[ids].astype(np.float64)
        if rep:
            m = slice(None) if ids is self.seen else np.isin(ids, self.seen)
            s = v[m]
            with np.errstate(over="ignore"):
                v[m] = np.where(s > 0, s / p.rep, s * p.rep)
        if pf:
            pos = slice(None) if ids is self.out_u else np.searchsorted(ids, self.out_u)
            with np.errstate(over="ignore", invalid="ignore"):
                v[pos] -= p.presence + p.frequency * self.out_c
        return ids, v


def _argmax_merged(lg, ids, v):
    """np.argmax of lg (finite) with lg[ids] replaced by v (finite float64), without a float64 copy of lg: the
    first index of the largest value, as np.argmax picks it"""
    i0 = int(np.argmax(lg))
    if not len(ids):
        return i0
    j = int(np.searchsorted(ids, i0))
    if j < len(ids) and ids[j] == i0:  # the raw maximum is penalized: the best of the others
        if len(ids) == len(lg):
            iu = None
        else:
            m = lg.copy()
            m[ids] = -np.inf
            iu = int(np.argmax(m))
    else:
        iu = i0
    k = int(np.argmax(v))
    ip, vp = int(ids[k]), float(v[k])
    if iu is None:
        return ip
    vu = float(lg[iu])
    if vp != vu:
        return ip if vp > vu else iu
    return min(ip, iu)


def _top_unpenalized(lg, ids, k):
    """the sorted ids of the unpenalized logits (ids not in the sorted array ids) at or above the k-th largest of
    them (more than k on exact ties; all of them when there are k or fewer). A strided sample of the vocabulary
    gives a threshold that keeps a few thousand candidates, so the exact partition runs over those, not over the
    whole vocabulary; when the threshold keeps too few, the whole (masked) vocabulary is partitioned"""
    V = len(lg)

    def unpen(c):
        if not len(ids):
            return c
        j = np.minimum(np.searchsorted(ids, c), len(ids) - 1)
        return c[ids[j] != c]

    if V >= 8 * k:
        smp = lg[::16]
        r = min(len(smp), 2 * (k // 16) + 8)
        th = np.partition(smp, len(smp) - r)[len(smp) - r]
        c = unpen(np.flatnonzero(lg >= th))
        if len(c) >= k:
            x = lg[c]
            t = np.partition(x, len(c) - k)[len(c) - k]
            return c[x >= t]
    m = lg.copy()
    if len(ids):
        m[ids] = -np.inf
    m.partition(V - k)
    return unpen(np.flatnonzero(lg >= m[V - k]))


def sample(lg, seen, out_ids, p, rng, pen=None):
    """the next token from lg: finite float32 logits (V,). seen: the prompt's and the output's token ids (a set),
    out_ids: the output so far; pen: a Penalties for the same ids (the worker keeps one per request and updates it
    per token; None builds one from seen / out_ids). Picks the same token as sample_ref from the same rng state (one
    rng.choice per sampled token, none when greedy) but touches the whole vocabulary only in float32 and only a few
    times: the penalized ids are worked on as a short float64 list, greedy is a merged argmax, and top-k / top-p /
    min-p look only at the candidates found by a float32 partition (the top k by logit, plus the penalized ids that
    can reach them). The candidates come out in sample_ref's order with the same float64 values, so the
    probabilities and the pick are bit-identical; only candidates with exactly equal scaled logits may be ordered
    differently (here by token id, in sample_ref by argpartition), which keeps the distribution. Extreme values (a
    scaled logit that is not finite) take sample_ref itself"""
    if pen is None:
        pen = Penalties(seen, out_ids)

    def ref():  # extreme values: the reference decides (greedy fallbacks), from the same rng state
        return sample_ref(lg, set(pen.seen.tolist()) if seen is None else seen,
                          [int(t) for t, c in zip(pen.out_u, pen.out_c) for _ in range(int(c))]
                          if out_ids is None else out_ids, p, rng)

    ids, v = pen.penalized(lg, p)
    if not np.isfinite(v).all():  # a penalty overflowed
        return ref()
    if p.temperature <= 0:
        return _argmax_merged(lg, ids, v)
    T = float(p.temperature)
    with np.errstate(over="ignore", invalid="ignore"):
        amax = np.float64(max(float(lg.max()), -float(lg.min())))
        ok = np.isfinite(amax / T) and np.isfinite(v / T).all()
    if not ok:  # a scaled logit may not be finite (a temperature near 0)
        return ref()
    V = len(lg)
    if p.top_k <= 0 and p.top_p >= 1.0 and p.min_p <= 0:  # the full distribution: same passes as sample_ref
        x = lg.astype(np.float64)
        x[ids] = v
        x /= T
        e = np.exp(x - x.max())
        pr = e / e.sum()
        if not np.isfinite(pr).all() or pr.sum() <= 0:
            return _argmax_merged(lg, ids, v)
        return int(rng.choice(V, p=pr))
    k = p.top_k if 0 < p.top_k < V else min(V, 2048)  # top-p / min-p look at the best 2048 at most
    cand = _top_unpenalized(lg, ids, k)
    if len(ids):
        # the top k of the merged logits are among these and the penalized ids whose value reaches the k-th
        # largest unpenalized logit (all of them when there are fewer than k unpenalized ids)
        sel = v >= lg[cand].min() if len(cand) >= k else np.ones(len(v), dtype=bool)
        xs = np.concatenate([lg[cand].astype(np.float64), v[sel]]) / T
        cand = np.concatenate([cand, ids[sel]])
        o = np.argsort(cand, kind="stable")  # by token id, so exact ties keep id order below
        cand, xs = cand[o], xs[o]
    else:
        xs = lg[cand].astype(np.float64) / T
    o = np.argsort(-xs, kind="stable")[:k]
    idx, v = cand[o], xs[o]
    pr = np.exp(v - v[0])
    pr /= pr.sum()
    if not np.isfinite(pr).all() or pr.sum() <= 0:
        return int(idx[0])
    keep = len(pr)
    if p.top_p <= 0.0:
        keep = 1  # top_p = 0 keeps only the most likely candidate
    elif p.top_p < 1.0:
        keep = min(keep, int(np.searchsorted(np.cumsum(pr), p.top_p)) + 1)
    if p.min_p > 0:
        keep = min(keep, max(1, int((pr >= p.min_p * pr[0]).sum())))
    idx, pr = idx[:keep], pr[:keep] / pr[:keep].sum()
    return int(rng.choice(idx, p=pr))


def sample_ref(lg, seen, out_ids, p, rng):
    """the reference sampler (sample() is its fast form). lg: finite float32 logits (V,); seen: set of the prompt's
    and the output's token ids. Works in float64 so
    extreme (but valid) penalties / temperatures do not overflow; if the scaled logits still are not finite (a
    temperature like 1e-310, a penalty near the float range) the pick is greedy instead of NaN probabilities (which
    would make rng.choice raise and fail every request in the batch)"""
    lg = lg.astype(np.float64)
    if p.rep != 1.0:
        idx = np.fromiter(seen, dtype=np.int64, count=len(seen))
        s = lg[idx]
        with np.errstate(over="ignore"):
            lg[idx] = np.where(s > 0, s / p.rep, s * p.rep)
    if (p.presence or p.frequency) and out_ids:
        u, c = np.unique(np.asarray(out_ids, dtype=np.int64), return_counts=True)
        with np.errstate(over="ignore", invalid="ignore"):
            lg[u] -= p.presence + p.frequency * c.astype(np.float64)
    if p.temperature <= 0:
        return int(np.argmax(lg))
    with np.errstate(over="ignore", invalid="ignore"):
        x = lg / float(p.temperature)
    if not np.isfinite(x).all():
        return int(np.argmax(lg))
    if p.top_k <= 0 and p.top_p >= 1.0 and p.min_p <= 0:
        e = np.exp(x - x.max())
        pr = e / e.sum()
        if not np.isfinite(pr).all() or pr.sum() <= 0:
            return int(np.argmax(lg))
        return int(rng.choice(len(x), p=pr))
    k = p.top_k if 0 < p.top_k < len(x) else min(len(x), 2048)  # top-p / min-p look at the best 2048 at most
    idx = np.argpartition(-x, k - 1)[:k]
    v = x[idx]
    o = np.argsort(-v, kind="stable")
    idx, v = idx[o], v[o]
    pr = np.exp(v - v[0])
    pr /= pr.sum()
    if not np.isfinite(pr).all() or pr.sum() <= 0:
        return int(idx[0])
    keep = len(pr)
    if p.top_p <= 0.0:
        keep = 1  # top_p = 0 keeps only the most likely candidate
    elif p.top_p < 1.0:
        keep = min(keep, int(np.searchsorted(np.cumsum(pr), p.top_p)) + 1)
    if p.min_p > 0:
        keep = min(keep, max(1, int((pr >= p.min_p * pr[0]).sum())))
    idx, pr = idx[:keep], pr[:keep] / pr[:keep].sum()
    return int(rng.choice(idx, p=pr))


# ------------------------------------------------------------------ engine + worker
class Job:
    def __init__(self, ids, params, stream, sock=None):
        """sock: the client's connection (its request already read in full), polled for EOF (check_disconnect) when
        the request is taken from the queue (admit), before each of its prompt chunks (prefill_turn) and before each
        of its decode steps (reap); None = never polled"""
        self.ids, self.p, self.stream = ids, params, stream
        self.sock = sock
        self.out = queue.Queue()  # ("delta", text) ... then ("done", result) or ("error", message)
        self.cancel = False
        self.t_queued = time.perf_counter()

    def check_disconnect(self):
        """True when the request is cancelled: cancel already set, or the client closed / reset its connection
        (sets cancel). Never blocks. Pipelined bytes of a next request peek as data, not EOF: no false positive.
        A client that only half-closed (shutdown SHUT_WR, still reading) also reads as EOF and is cancelled"""
        if self.cancel:
            return True
        if self.sock is None:
            return False
        try:
            r, _, _ = select.select([self.sock], [], [], 0)
            if r and self.sock.recv(1, socket.MSG_PEEK) == b"":
                self.cancel = True
                return True
        except (OSError, ValueError):  # reset, or already closed (fileno -1)
            self.cancel = True
            return True
        return False


class IncDecoder:
    """incremental detokenization of a growing list of output ids at O(1) decode work per token: a sliding window
    ids[prefix:read] (the last emitted token(s)) is decoded together with the new ids, and only the text past the
    window's own decoding is appended. The window keeps the context a token needs to decode right (SentencePiece
    drops the leading space of the first token of a decode; byte-level BPE splits a character over tokens), so
    text matches decode(ids) of the whole list. A decode ending in U+FFFD (an unfinished multi-byte character)
    waits for the next token; flush() at the end appends whatever is left, U+FFFD included"""

    def __init__(self):
        self.prefix = 0
        self.read = 0
        self.text = ""

    @staticmethod
    def _align(pref, new):
        """new does not start with pref: the decoder rewrote text across the window edge (e.g. HF's
        clean_up_tokenization_spaces turning " 's" into "'s"). pref was emitted already and cannot change, so
        match it greedily as a subsequence of new (such rewrites delete characters) and return where its end lands
        in new: the text after that is new"""
        j = 0
        for c in pref:
            if j < len(new) and new[j] == c:
                j += 1
        return j

    def _delta(self, ids, decode_fn):
        pref = decode_fn(ids[self.prefix:self.read]) if self.read > self.prefix else ""
        new = decode_fn(ids[self.prefix:])
        if new.startswith(pref):
            return new, new[len(pref):]
        return new, new[self._align(pref, new):]

    def _advance(self, ids, delta):
        self.text += delta
        if self.read > self.prefix:
            self.prefix = self.read
        self.read = len(ids)

    def step(self, ids, decode_fn):
        """ids: every output id so far (the last one new); returns the text so far"""
        if len(ids) <= self.read:
            return self.text
        new, delta = self._delta(ids, decode_fn)
        if new.endswith("\ufffd") or not delta:  # unfinished character, or nothing visible yet (special tokens)
            return self.text
        self._advance(ids, delta)
        return self.text

    def flush(self, ids, decode_fn):
        """the request ended: append what step held back (an unfinished character stays as U+FFFD)"""
        if len(ids) > self.read:
            _, delta = self._delta(ids, decode_fn)
            self._advance(ids, delta)
        return self.text


class Worker:
    def __init__(self, cfg=None, *, engine=None, tokenizer=None, gcfg=None, avail_gb=None, start_thread=True,
                 warmup=True, on_fatal=None):
        """cfg: the parsed options (default: the module's args). engine / tokenizer / gcfg: injected instead of
        loading the model (tests); avail_gb: free physical memory in GB (default gen_engine.avail_gb when loaded);
        on_fatal(code, reason): called once after fail_fast (main: stop the server, exit with code)"""
        self.cfg = cfg or args
        # Fail-fast state. _fault_lock guards fault, every slot's job hand-over (admit / after / the error path of
        # loop) and putting jobs on q; it is never held across an engine call, so fail_fast (from the memory guard
        # thread) cannot wait on a hung NPU run
        self.on_fatal = on_fatal
        self._fault_lock = threading.Lock()
        self.fault = None  # (code, reason) once unhealthy
        self.exit_code = 0
        c = self.cfg
        self.avail_gb = avail_gb
        # the active weight format (log line, /health int8 / int4) comes from the parsed Tune, not the raw flags
        tune = parse_tune(c)
        self.int8, self.int4 = bool(tune.w8), bool(tune.w4)
        if engine is None:
            import gen_engine as ge
            from transformers import AutoTokenizer
            if self.avail_gb is None:
                self.avail_gb = ge.avail_gb
            mdir = model_dir(c.model) if getattr(c, "model", None) else MODEL
            log(f"loading {mdir} ({weight_format(tune)}), available {self.avail_gb():.2f} GB; "
                f"tune {json.dumps(tune.as_dict())}")
            t0 = time.perf_counter()
            self.eng = ge.Engine(mdir, tune, log)
            self.tok = AutoTokenizer.from_pretrained(mdir)
            gp = os.path.join(mdir, "generation_config.json")
            self.gcfg = json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else {}
        else:
            t0 = time.perf_counter()
            self.eng, self.tok = engine, tokenizer
            self.gcfg = gcfg if gcfg is not None else {}
            if self.avail_gb is None:
                ge_mod = sys.modules.get("gen_engine")
                self.avail_gb = ge_mod.avail_gb if ge_mod is not None else (lambda: 99.0)
        self.tok_lock = threading.Lock()
        eos = set()
        for e in (self.eng.spec.cfg.get("eos_token_id"), self.gcfg.get("eos_token_id"), self.tok.eos_token_id):
            eos |= set(e) if isinstance(e, (list, tuple)) else ({e} if e is not None else set())
        self.eos = eos
        self.V = self.eng.spec.V
        # sequence slots = sequences of engine state (shared_kv: 1; the batch-2 program then verifies drafts)
        self.nseq = int(getattr(self.eng, "nseq", self.eng.B))
        self.spec_on = bool(getattr(self.eng, "shared_kv", False)) and hasattr(self.eng, "step_verify")
        self.spec_ngram = tuple(int(x) for x in str(opt(self.cfg, "spec_ngram")).split(":"))
        if warmup:
            warm = self.tok("The quick brown fox jumps over the lazy dog. " * 3)["input_ids"]
            self.eng.reset()
            lg = self.eng.feed(warm)  # compiles / loads the prompt GEMM program
            for i in range(4):
                lg = self.eng.step(int(lg.argmax()), len(warm) + i)
            for q in range(self.nseq):
                self.eng.reset(q)
            self.eng.t_insts.clear()
        self.load_s = time.perf_counter() - t0
        self.slots = [Slot() for _ in range(self.nseq)]
        self.q = queue.Queue()
        self.busy = False
        self.served = 0
        log(f"model ready in {self.load_s:.1f}s: {self.eng.spec.describe()}; end tokens {sorted(self.eos)}; "
            f"available {self.avail_gb():.2f} GB" + (f"; speculative decoding on (prompt lookup "
                                                     f"{self.spec_ngram[0]}..{self.spec_ngram[1]} tokens, greedy requests)"
                                                     if self.spec_on else ""))
        if start_thread:
            threading.Thread(target=self.loop, daemon=True).start()

    def encode_chat(self, messages, body):
        msgs = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):  # [{"type": "text", "text": ...}, ...]
                c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
            msgs.append(dict(role=m.get("role", "user"), content=c or ""))
        kw = dict(enable_thinking=opt(self.cfg, "think"))
        kw.update(body.get("chat_template_kwargs") or {})
        with self.tok_lock:
            if getattr(self.tok, "chat_template", None):
                return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                    **kw)["input_ids"]
            return self.tok("\n".join(m["content"] for m in msgs))["input_ids"]

    def encode_text(self, text):
        with self.tok_lock:
            return self.tok(text)["input_ids"]

    def decode(self, ids):
        with self.tok_lock:
            return self.tok.decode(ids, skip_special_tokens=True)

    MIN_REUSE = 16

    def plan_reuse(self, slot, ids, p):
        """leading positions of a sequence's state this prompt can keep"""
        if not p.cache_prompt or not slot.cached:
            return 0
        n = min(len(slot.cached), len(ids))
        c = 0
        while c < n and slot.cached[c] == ids[c]:
            c += 1
        c = min(c, len(ids) - 1)  # the last prompt token always runs (its logits start the reply)
        if self.eng.spec.has_conv and c != len(slot.cached):
            return 0  # the conv state exists only after the last fed position
        return c if c >= self.MIN_REUSE else 0

    def submit(self, job):
        """queue a request; False when the worker is unhealthy (the job is not queued)"""
        with self._fault_lock:
            if self.fault is not None:
                return False
            self.q.put(job)
            return True

    def fail_fast(self, code, reason):
        """the worker is unusable (NPU fault, memory guard): fail every active and queued request, stop the loop and
        call on_fatal. Thread-safe; only the first fault counts"""
        if not self._end(code, reason):
            return
        log(f"FATAL (exit {code}): {reason}")  # after the lock: no console write while holding it
        if self.on_fatal is not None:
            self.on_fatal(code, reason)

    def stop(self, reason="server shutting down"):
        """normal shutdown: every active request gets an error (a stream: an error event, then [DONE]), queued ones
        too, new ones 503, the loop ends; exit code 0 and no on_fatal. False when the worker had already ended"""
        if not self._end(0, reason):
            return False
        log(f"worker stopped: {reason}")
        return True

    def note_avail(self, a):
        """a memory guard sample: the lowest available memory of each active request (for its log line)"""
        for s in self.slots:
            if s.job is not None:
                s.min_avail = a if s.min_avail is None else min(s.min_avail, a)

    def _end(self, code, reason):
        """fail every active and queued request with reason and stop the loop; False when already ended"""
        with self._fault_lock:
            if self.fault is not None:
                return False
            self.fault = (code, reason)
            self.exit_code = code
            self.busy = False
            for s in self.slots:
                if s.job is not None:
                    s.job.out.put(("error", reason))
                    s.job = None
                s.state = "idle"
                s.cached = []
            while True:
                try:
                    job = self.q.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job.out.put(("error", reason))
            self.q.put(None)  # wakes the loop if it waits for a request
        return True

    def loop(self):
        """the scheduler. Each turn: admit queued requests into free sequence slots (no NPU work: a slot starts
        "prefilling", or "decoding" when its whole prompt is kept), run one prompt chunk (prefill_turn) of one
        prefilling slot (round robin), drop decoding slots whose client has gone (reap), then one decode step for
        every decoding slot in one NPU run (both in one run when two decode: batch 2). So a long prompt joining a
        running request delays its tokens by one chunk per step instead of the whole prompt. Returns on the None
        sentinel or once the worker is unhealthy; after an NPUFault no further NPU call is made"""
        rr = 0  # round robin over prefilling slots
        while self.fault is None:
            hit = None  # the slots an exception fails (None: every active one)
            try:
                while any(s.job is None for s in self.slots):
                    try:  # block only when nothing runs
                        job = self.q.get(block=all(s.job is None for s in self.slots))
                    except queue.Empty:
                        break
                    if job is None or not self.admit(job):
                        return
                if self.fault is not None:
                    return
                self.busy = any(s.job is not None for s in self.slots)
                pre = [q for q, s in enumerate(self.slots) if s.job is not None and s.state == "prefilling"]
                if pre:
                    q = next((x for x in pre if x >= rr), pre[0])
                    rr = q + 1
                    hit = [q]
                    self.prefill_turn(q)
                    hit = None
                dec = [q for q, s in enumerate(self.slots) if s.job is not None and s.state == "decoding"]
                dec = self.reap(dec)
                if dec:
                    hit = dec if self.solo(dec) else None  # a batch-2 run also touches the other slot's state
                    self.step(dec)
                    hit = None
                self.busy = any(s.job is not None for s in self.slots)
            except NPUFault as e:
                traceback.print_exc()
                self.fail_fast(4, f"{type(e).__name__}: {e}")
                return
            except Exception as e:
                traceback.print_exc()
                with self._fault_lock:
                    if self.fault is None:  # else fail_fast has already failed every request
                        for q, s in enumerate(self.slots):
                            if hit is not None and q not in hit:
                                continue
                            if s.job is not None:
                                s.job.out.put(("error", f"{type(e).__name__}: {e}"))
                                s.job = None
                            s.state = "idle"
                            s.cached = []  # the state is unknown after a failed engine call
                        self.busy = any(s.job is not None for s in self.slots)

    def cancelled(self, job):
        """answer a request whose client left before it got a slot (called with _fault_lock held)"""
        t = time.perf_counter()
        log(f"request: client went away after {t - job.t_queued:.2f}s in the queue: cancelled")
        timings = dict(queued_ms=round(1e3 * (t - job.t_queued), 1), prompt_n=len(job.ids), cache_n=0, prompt_ms=0.0,
                       predicted_n=0, predicted_ms=0.0, predicted_per_second=None, slot=None)
        job.out.put(("done", dict(text="", tokens=[], reason="cancelled", timings=timings)))

    KEEP_WEIGHT = 1.0  # cached positions a request destroys, weighed against the positions it keeps (pick_slot)

    def pick_slot(self, free, reuse):
        """the free slot for a request (reuse: the positions it keeps in each). Without sub-BOs (or one slot): the slot
        that keeps the most, the lower index on a tie (a request alone in slot 1 would run batch-2 steps with slot 0
        as the dummy, which drops a long or conv state of slot 0). With sub-BOs a request alone runs the batch-1
        program in either slot, so the choice also counts the cached positions the request would destroy:
        kept - KEEP_WEIGHT * (cached - kept), then the shorter cache, then the lower index. An unrelated request (a
        chat UI's title or summary call, which shares at most a system header with the chat) then goes to the empty
        or smaller slot instead of cutting the long conversation in the other one down to that header"""
        if len(self.slots) == 1 or not getattr(self.eng, "sub_ok", False):
            return max(free, key=lambda x: (reuse[x], -x))

        def score(x):
            n = len(self.slots[x].cached)
            return reuse[x] - self.KEEP_WEIGHT * (n - reuse[x]), -n, -x

        return max(free, key=score)

    def admit(self, job):
        """put a request into a free slot (no engine call: the prompt runs in prefill_turn); False when the worker
        turned unhealthy (the job has then been answered with an error). A request whose client has gone is answered
        as cancelled without taking a slot"""
        with self._fault_lock:
            if self.fault is not None:  # dequeued just as fail_fast drained the queue
                job.out.put(("error", self.fault[1]))
                return False
            if job.check_disconnect():
                self.cancelled(job)
                return True
            free = [q for q, s in enumerate(self.slots) if s.job is None]
            reuse = {q: self.plan_reuse(self.slots[q], job.ids, job.p) for q in free}
            q = self.pick_slot(free, reuse)
            s, ids, p = self.slots[q], job.ids, job.p
            s.job = job  # taken first, so an error / fault from here on answers this request
            s.t_start = time.perf_counter()
            s.min_avail = None
            s.reuse = reuse[q]
            s.cached = []  # unknown until this request is through
            s.ids, s.out, s.fed = ids, [], list(ids[:s.reuse])
            s.needs_reset = s.reuse == 0
            s.prefill_pos, s.prefill_end = s.reuse, len(ids) - 1  # positions reuse..n-2; the last goes with a step
            s.rng = np.random.default_rng(p.seed)
            s.pen, s.text, s.sent, s.t_pre = Penalties(ids), "", 0, None
            s.hold = max((len(x) for x in p.stop), default=1) - 1
            # speculative decoding: greedy requests only (a sampled one keeps its rng draws and distribution)
            s.lookup = (PromptLookup(ids, max_n=self.spec_ngram[1], min_n=self.spec_ngram[0])
                        if self.spec_on and p.temperature <= 0 else None)
            s.spec_v = s.spec_a = 0
            s.limit = min(p.max_tokens, self.eng.tmax - len(ids))
            s.dec = IncDecoder()
            if s.prefill_pos < s.prefill_end or s.needs_reset:
                s.state = "prefilling"  # (a 1-position prompt too: its reset runs in prefill_turn, outside the lock)
            else:  # all but the last position kept: straight to decoding
                s.state = "decoding"
                s.next = (ids[-1], len(ids) - 1)
        return True

    def prefill_turn(self, q):
        """one chunk of the prompt of prefilling slot q: at most --prefill-chunk positions while another request is
        active or queued (so its decode steps go on between the chunks), else at most --prefill-chunk-solo (0 = all:
        a request alone gains nothing from chunks, which only add prompt runs and key / value read-backs). Once the
        prompt is through (all but its last position) the slot decodes from the same scheduler turn on. A request
        whose client has gone is finished as cancelled instead; the positions its earlier chunks put in the state
        stay cached, so the same prompt sent again continues from them"""
        s = self.slots[q]
        with self._fault_lock:
            if self.fault is not None or s.job is None or s.state != "prefilling":
                return
            job, ids, start, end, reset = s.job, s.ids, s.prefill_pos, s.prefill_end, s.needs_reset
            if job.check_disconnect():
                self.finish(q, "cancelled")  # cached = fed: the positions really in the state
                return
            shared = (any(x.job is not None for i, x in enumerate(self.slots) if i != q) or
                      (len(self.slots) > 1 and not self.q.empty()))
        n = opt(self.cfg, "prefill_chunk" if shared else "prefill_chunk_solo")
        # conv model without sub-BOs: while slot 1 decodes, its decode step is a step2 run with slot 0 as the dummy,
        # which restarts slot 0's prompt (dummy) on every step, so a chunked prompt in slot 0 would never get through.
        # Run the rest of it in one chunk instead
        starve = (self.eng.spec.has_conv and not getattr(self.eng, "sub_ok", False) and q == 0 and
                  any(x.job is not None and x.state == "decoding" for x in self.slots[1:]))
        if n > 0 and not starve:
            end = min(end, start + n)
        if reset:  # engine calls: outside the lock
            self.eng.reset(q)
        if end > start:
            if hasattr(self.eng, "prefill_chunk"):
                self.eng.prefill_chunk(ids, start, end, q=q)
            else:  # an engine without chunked prefill: feed positions start..end-1
                self.eng.feed(ids[:end + 1], start=start, q=q, last=False)
        with self._fault_lock:
            if self.fault is not None or s.job is not job:
                return
            s.needs_reset = False
            s.prefill_pos, s.fed = end, list(ids[:end])
            if s.prefill_pos >= s.prefill_end:
                s.state = "decoding"
                s.next = (ids[-1], len(ids) - 1)

    def reap(self, active):
        """decoding slots whose client has gone (or whose request was cancelled) are finished as cancelled before the
        next NPU run instead of decoding to max_tokens, streaming or not (a non-blocking poll of each connection per
        step, some microseconds against a step of tens of milliseconds); their state stays cached. Returns the slots
        still decoding"""
        keep = []
        for q in active:
            job = self.slots[q].job
            if job is not None and job.check_disconnect():
                with self._fault_lock:
                    if self.fault is None and self.slots[q].job is job:
                        self.finish(q, "cancelled")
                continue
            keep.append(q)
        return keep

    def dummy(self, q):
        """a slot not decoding in a batch-2 run. Idle: token 0 just past its kept positions (attention models), else
        position 0 with its kept conversation dropped (the run disturbs a conv state; long kept caches cost attention
        time). Prefilling: token 0 at its next prompt position, which the next chunk overwrites (attention models);
        a conv state cannot take it, so that prompt restarts from position 0"""
        s = self.slots[q]
        with self._fault_lock:
            if s.job is not None and s.state == "prefilling":
                if self.eng.spec.has_conv:
                    s.needs_reset, s.prefill_pos, s.fed, s.reuse = True, 0, [], 0
                    return 0, 0
                return 0, s.prefill_pos
        n = len(s.cached)
        if self.eng.spec.has_conv or n == 0 or n > 512 or n >= self.eng.tmax - 1:
            s.cached = []
            return 0, 0
        return 0, n

    def solo(self, active):
        """True when the decode step of these slots runs the batch-1 program on one sequence"""
        return len(self.slots) == 1 or (len(active) == 1 and (active[0] == 0 or getattr(self.eng, "sub_ok", False)))

    def draft(self, q):
        """the prompt-lookup draft for the position after slot q's next token, or None (no lookup: not a greedy
        request or spec off; no match; the draft's position past the cache; the token budget ends with the next
        token, so the draft's logits would not be used)"""
        s = self.slots[q]
        if s.lookup is None or len(s.out) + 1 >= s.limit or s.next[1] + 1 >= self.eng.tmax:
            return None
        return s.lookup.draft()

    def step_spec(self, q, d):
        """slot q's next token and the draft d in one verify run (Engine.step_verify). The first logits go through
        after() as a plain step's would; when the token it picks is d (s.next is then (d, t + 1)), the second
        logits go through after() too, as the step at t + 1 would. Otherwise the draft's key / value in slot t + 1
        is overwritten by the next run at t + 1"""
        s = self.slots[q]
        tok, t = s.next
        job = s.job
        lg0, lg1 = self.eng.step_verify(tok, d, t)
        now = time.perf_counter()
        drop = False
        with self._fault_lock:
            if s.job is job:
                s.spec_v += 1
            drop = self.after(q, lg0, now)
            if not drop and self.fault is None and s.job is job and s.state == "decoding" and s.next == (d, t + 1):
                s.spec_a += 1
                drop = self.after(q, lg1, now)
        if drop and self.fault is None:
            self.eng.reset(q)  # outside the lock: an engine call
        self.eng.t_insts.clear()

    def step(self, active):
        if self.solo(active):
            # one sequence alone: the batch-1 program (sequence 1 through the sub-BOs when the engine has them), so the
            # idle slot is not run as a dummy and keeps its conversation state; with a draft (--spec, greedy) the
            # verify run instead
            q = active[0]
            d = self.draft(q) if self.spec_on else None
            if d is not None:
                return self.step_spec(q, d)
            lgs = {q: self.eng.step(*self.slots[q].next, q=q)}
        else:  # both sequences, or sequence 1 alone without sub-BOs: one batch-2 run (an idle slot as a dummy)
            nx = [self.slots[q].next if q in active else self.dummy(q) for q in range(2)]
            out = self.eng.step2([x[0] for x in nx], [x[1] for x in nx])
            lgs = {q: out[q] for q in active}
        now = time.perf_counter()
        for q in active:
            with self._fault_lock:
                drop = self.after(q, lgs[q], now)
            if drop and self.fault is None:
                self.eng.reset(q)  # outside the lock: an engine call
        self.eng.t_insts.clear()

    def after(self, q, lg, now):
        """the request in slot q takes its next token (called with _fault_lock held). True when the slot state must
        be reset (non-finite logits); the caller does that outside the lock"""
        s = self.slots[q]
        if self.fault is not None or s.job is None:  # fail_fast answered this request while the NPU ran
            return False
        job, p = s.job, s.job.p
        s.fed.append(s.next[0])  # the state now holds the token just run
        if s.t_pre is None:
            s.t_pre = now
        lg_np = lg.numpy()
        # checked before cancel: a cancelled request whose last step went non-finite must not keep its state for reuse
        if not np.isfinite(lg_np).all():  # fail this request only; drop the slot state so nothing stale is reused
            nf = int((~np.isfinite(lg_np)).sum())
            pos = s.next[1]
            log(f"request (slot {q}): non-finite logits at position {pos} ({nf} non-finite values), "
                f"request failed and slot state reset")
            s.cached = []
            s.job = None
            s.state = "idle"
            job.out.put(("error", f"non-finite logits at slot {q} pos {pos} ({nf} non-finite)"))
            return True
        if job.cancel:
            return self.finish(q, "cancelled")
        nxt = sample(lg_np, None, s.out, p, s.rng, s.pen)
        if nxt in self.eos and not p.ignore_eos:
            return self.finish(q, "stop")
        s.out.append(nxt)
        s.pen.add(nxt)
        if s.lookup is not None:
            s.lookup.push(nxt)
        s.text = s.dec.step(s.out, self.decode)
        hits = [i for x in p.stop if (i := s.text.find(x, max(0, s.sent - len(x)))) >= 0]
        cut = min(hits) if hits else -1  # the earliest match wins, not the first stop string listed
        if cut >= 0:
            s.text = s.text[:cut]
            return self.finish(q, "stop", flush=False)
        if job.stream:
            safe = len(s.text) - s.hold
            while safe > s.sent and s.text[safe - 1] == "\ufffd":  # an unfinished multi-byte character
                safe -= 1
            if safe > s.sent:
                job.out.put(("delta", s.text[s.sent:safe]))
                s.sent = safe
        if len(s.out) >= s.limit:
            return self.finish(q, "length")
        s.next = (nxt, len(s.ids) + len(s.out) - 1)

    def finish(self, q, reason, flush=True):
        """flush=False: a stop string has cut s.text, so the decoder's held-back text must not be appended (EOS and
        the other reasons flush: an unfinished character held back before them is not dropped)"""
        s = self.slots[q]
        job = s.job
        t_end = time.perf_counter()
        if flush:
            s.text = s.dec.flush(s.out, self.decode)
        if job.stream and len(s.text) > s.sent:
            job.out.put(("delta", s.text[s.sent:]))
        nd, t_pre = len(s.out), s.t_pre or t_end
        timings = dict(queued_ms=round(1e3 * (s.t_start - job.t_queued), 1), prompt_n=len(s.ids), cache_n=s.reuse,
                       prompt_ms=round(1e3 * (t_pre - s.t_start), 1), predicted_n=nd,
                       predicted_ms=round(1e3 * (t_end - t_pre), 1),
                       predicted_per_second=round(max(nd - 1, 0) / (t_end - t_pre), 3) if nd > 1 else None, slot=q)
        spec = ""
        if self.spec_on:
            timings.update(spec_verifies=s.spec_v, spec_accepted=s.spec_a)
            if s.spec_v:
                spec = f", {s.spec_a}/{s.spec_v} drafts kept"
        mem = f", lowest available {s.min_avail:.2f} GB" if s.min_avail is not None else ""
        log(f"request (slot {q}): prompt {len(s.ids)} tokens{f' ({s.reuse} kept)' if s.reuse else ''} in "
            f"{timings['prompt_ms'] / 1e3:.2f}s, {nd} new ({reason}) at {timings['predicted_per_second'] or 0:.2f} "
            f"tokens/s{spec}{mem}")
        s.cached, s.job, s.state = s.fed, None, "idle"
        self.served += 1
        job.out.put(("done", dict(text=s.text, tokens=s.out, reason=reason, timings=timings)))


class Slot:
    """one sequence of the engine: the request in it and the tokens its state holds"""

    def __init__(self):
        self.job = None
        self.cached = []
        self.state = "idle"  # "idle", "prefilling" (prompt chunks pending), "decoding"
        self.prefill_pos = 0  # prompt positions 0..prefill_pos-1 are in the state
        self.prefill_end = 0  # the prompt is through at this position (its last one runs with the first step)
        self.needs_reset = False  # the state must be reset before the first chunk
        self.dec = None  # IncDecoder of the output
        self.lookup = None  # PromptLookup over prompt + output (--spec, greedy requests), else None
        self.spec_v = self.spec_a = 0  # verify runs and drafts kept for the request
        self.min_avail = None  # the lowest available memory (GB) the memory guard saw during the request


# ------------------------------------------------------------------ HTTP
def chunk(kind, rid, created, delta=None, text=None, reason=None, usage=None, name=None):
    name = NAME if name is None else name
    if kind == "chat":
        ch = dict(index=0, delta=delta if delta is not None else {}, finish_reason=reason)
        d = dict(id=rid, object="chat.completion.chunk", created=created, model=name, choices=[ch])
    else:
        d = dict(id=rid, object="text_completion", created=created, model=name,
                 choices=[dict(index=0, text=text or "", finish_reason=reason)])
    if usage is not None:
        d["usage"] = usage
    return d


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "phoenix-npu-llm"
    disable_nagle_algorithm = True  # TCP_NODELAY: small SSE events and replies go out at once (LAN clients)

    def log_message(self, fmt, *a):  # requests are logged by the worker
        pass

    # worker / options / model name / memory probe: from the server (make_server), else the module globals
    @property
    def wk(self):
        w = getattr(self.server, "worker", None)
        return w if w is not None else W

    @property
    def cfg(self):
        c = getattr(self.server, "cfg", None)
        return c if c is not None else args

    @property
    def model(self):
        n = getattr(self.server, "name", None)
        return n if n is not None else NAME

    def avail(self):
        f = getattr(self.server, "avail_gb", None) or _avail_gb or self.wk.avail_gb
        return f()

    def low_memory(self):
        """(available GB, True when under --min-free-gb + SOFT_GB: new completions are refused with 503)"""
        a = self.avail()
        return a, a < opt(self.cfg, "min_free_gb") + SOFT_GB

    def parse_request(self):
        self.cors = None  # the allowed origin of this request (a kept-alive connection reuses the handler)
        return super().parse_request()

    def end_headers(self):
        if getattr(self, "cors", None):
            self.send_header("Access-Control-Allow-Origin", self.cors)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def reply(self, code, obj, headers=()):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def error(self, code, msg, typ="invalid_request_error", headers=(), err=None, param=None):
        """an OpenAI-style error object; error.code is err (e.g. "context_length_exceeded") or the HTTP status"""
        self.reply(code, dict(error=dict(message=msg, type=typ, param=param, code=code if err is None else err)),
                   headers)

    def key_ok(self):
        cfg = self.cfg
        scheme, _, tok = self.headers.get("Authorization", "").strip().partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(tok.strip().encode("latin-1", "replace"),
                                                                  opt(cfg, "api_key").encode("utf-8"))

    def gate(self, method):
        """the access checks every request passes first (see the top of the file); sets self.body_n for a POST.
        False when an error reply has been sent"""
        cfg = self.cfg
        path = self.path.rstrip("/")
        origin = self.headers.get("Origin")
        err = None
        if origin is not None:
            if origin in opt(cfg, "allow_origin"):
                self.cors = origin
            else:
                err = (403, "cross-origin requests are not allowed (start the server with --allow-origin <origin>)", [])
        if not err and opt(cfg, "api_key") and method != "OPTIONS" and not (method == "GET" and path == "/health") \
                and not self.key_ok():
            err = (401, "missing or wrong API key (Authorization: Bearer <key>)", [("WWW-Authenticate", "Bearer")])
        if not err and method == "POST":
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            cl = self.headers.get("Content-Length", "").strip()
            if ctype != "application/json":
                err = (415, "Content-Type must be application/json", [])
            elif not (cl.isascii() and cl.isdigit()):
                err = (400, "Content-Length missing or not a number", [])
            elif int(cl) > opt(cfg, "max_body_mb") * 1024 * 1024:
                err = (413, f"request body over {opt(cfg, 'max_body_mb'):g} MB (--max-body-mb)", [])
            else:
                self.body_n = int(cl)
        if not err:
            return True
        code, msg, hdr = err
        if method == "POST":  # the body stays unread: this connection ends after the reply
            hdr.append(("Connection", "close"))
        self.error(code, msg, "authentication_error" if code == 401 else "invalid_request_error", hdr)
        if method == "POST":
            self.linger()
        return False

    def linger(self):
        """after refusing a POST whose body was not read: closing a socket with unread data resets the connection,
        which can make the client lose the reply; discard what the client still sends (at most 1 MB / 2 s)"""
        try:
            self.connection.shutdown(socket.SHUT_WR)
            end, left = time.monotonic() + 2, 1 << 20
            while left > 0 and time.monotonic() < end:
                self.connection.settimeout(max(0.05, end - time.monotonic()))
                b = self.connection.recv(65536)
                if not b:
                    break
                left -= len(b)
        except OSError:
            pass

    def do_OPTIONS(self):
        if not self.gate("OPTIONS"):
            return
        self.send_response(204)
        if self.cors:
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
            self.send_header("Access-Control-Max-Age", "600")
        else:
            self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        w = self.wk
        if not self.gate("GET"):
            return
        if w is None:  # the port is bound before the model loads
            if self.path.rstrip("/") == "/health":
                return self.reply(503, dict(status="loading", model=self.model, available_gb=round(self.avail(), 2)))
            return self.error(503, "the model is loading", "server_error", [("Retry-After", "5")], err="loading")
        if self.path.rstrip("/") == "/health":
            if w.fault is not None:  # queued 0: fail_fast answered every queued request (q holds only its sentinel)
                return self.reply(503, dict(status="unhealthy", reason=w.fault[1], exit_code=w.fault[0],
                                            model=self.model, busy=False, queued=0, served=w.served,
                                            available_gb=round(self.avail(), 2)))
            return self.reply(200, dict(status="ok", model=self.model, busy=w.busy, queued=w.q.qsize(), served=w.served,
                                        tmax=w.eng.tmax, int8=w.int8, int4=w.int4, load_s=round(w.load_s, 1),
                                        conv=bool(w.eng.spec.has_conv), batch=w.eng.B, spec=w.spec_on,
                                        sub_bo=bool(getattr(w.eng, "sub_ok", False)),
                                        active=sum(1 for s in w.slots if s.job),
                                        prefilling=sum(1 for s in w.slots if s.job and s.state == "prefilling"),
                                        cached=[len(s.cached) for s in w.slots],
                                        available_gb=round(self.avail(), 2), low_memory=self.low_memory()[1]))
        if self.path.rstrip("/") == "/v1/models":
            return self.reply(200, dict(object="list", data=[dict(id=self.model, object="model", owned_by="phoenix-npu-llm",
                                                                  max_model_len=w.eng.tmax)]))
        self.error(404, f"no route {self.path}")

    def do_POST(self):
        w, cfg = self.wk, self.cfg
        if not self.gate("POST"):
            return
        path = self.path.rstrip("/")
        try:
            n = self.body_n
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except Exception as e:
            return self.error(400, f"bad JSON: {e}")
        if not isinstance(body, dict):
            return self.error(400, "the request body must be a JSON object")
        if path == "/admin/shutdown":
            if self.client_address[0] != "127.0.0.1":
                return self.error(403, "shutdown only from 127.0.0.1")
            self.reply(200, dict(status="shutting down"))
            self.wfile.flush()
            threading.Thread(target=self.stop_server, daemon=True).start()
            return
        if w is None:
            return self.error(503, "the model is loading", "server_error", [("Retry-After", "5")], err="loading")
        if w.fault is not None and path in ("/tokenize", "/v1/chat/completions", "/v1/completions"):
            return self.error(503, f"server unhealthy: {w.fault[1]}", "server_error")
        if path == "/tokenize":
            try:
                return self.reply(200, dict(tokens=w.encode_text(str(body.get("content", "")))))
            except Exception as e:
                return self.error(400, f"could not tokenize: {e}")
        if path not in ("/v1/chat/completions", "/v1/completions"):
            return self.error(404, f"no route {self.path}")
        chat = path.endswith("chat/completions")
        nn = body.get("n")
        if nn is not None and (isinstance(nn, bool) or not isinstance(nn, int)):
            return self.error(400, f"n must be an integer, got {nn!r}", param="n")
        if nn is not None and nn != 1:
            return self.error(400, "n > 1 is not supported", param="n")
        so = body.get("stream_options")
        if so is not None and not isinstance(so, dict):
            return self.error(400, "stream_options must be an object", param="stream_options")
        include_usage = bool((so or {}).get("include_usage"))
        a, low = self.low_memory()
        if low:
            return self.error(503, f"low memory: {a:.2f} GB available, new requests need "
                              f"{opt(cfg, 'min_free_gb') + SOFT_GB:g} GB", "server_error", [("Retry-After", "5")],
                              err="low_memory")
        try:
            if chat:
                if not isinstance(body.get("messages"), list) or not body["messages"]:
                    return self.error(400, "messages must be a non-empty list")
                ids = w.encode_chat(body["messages"], body)
            else:
                pr = body.get("prompt", "")
                if isinstance(pr, list) and pr and isinstance(pr[0], list):
                    if len(pr) != 1:
                        return self.error(400, "one prompt per request")
                    pr = pr[0]
                if isinstance(pr, list) and len(pr) == 1 and isinstance(pr[0], str):
                    pr = pr[0]
                ids = [int(t) for t in pr] if isinstance(pr, list) else w.encode_text(str(pr))
        except Exception as e:
            return self.error(400, f"could not build the prompt: {e}")
        if not ids:
            return self.error(400, "empty prompt")
        if len(ids) >= w.eng.tmax:
            return self.error(400, f"prompt is {len(ids)} tokens; the cache holds {w.eng.tmax} (start with a larger "
                              f"--tmax)", err="context_length_exceeded", param="messages" if chat else "prompt")
        if any(t < 0 or t >= w.V for t in ids):
            return self.error(400, "token id out of range")
        try:
            p = Params(body, w.gcfg, opt(cfg, "max_tokens"))
        except Exception as e:
            return self.error(400, f"bad sampling parameters: {e}")
        stream = bool(body.get("stream", False))
        job = Job(ids, p, stream, sock=self.connection)
        enter = getattr(self.server, "enter", None)
        if enter is not None:
            enter()
        try:
            if not w.submit(job):
                return self.error(503, f"server unhealthy: {w.fault[1]}", "server_error")
            return self.answer(w, job, body, chat, ids, stream, include_usage)
        finally:
            if enter is not None:
                self.server.leave()

    def stop_server(self):
        """/admin/shutdown: stop the worker (active streams get an error event and [DONE], other requests 503), then
        the HTTP server; main() then lets the handlers finish their replies and exits"""
        w = self.wk
        if w is None:  # still loading: nothing to answer, nothing to keep
            log("shutdown requested while the model loads: exiting")
            hard_exit(0, drain=0.5)
        w.stop("server shutting down")
        self.server.shutdown()

    @staticmethod
    def usage(ids, res):
        return dict(prompt_tokens=len(ids), completion_tokens=len(res["tokens"]),
                    total_tokens=len(ids) + len(res["tokens"]),
                    prompt_tokens_details=dict(cached_tokens=res["timings"]["cache_n"]))

    def answer(self, w, job, body, chat, ids, stream, include_usage):
        """wait for the queued job and write its reply (JSON, or server-sent events)"""
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        kind = "chat" if chat else "text"
        if not stream:
            what, res = job.out.get()
            while what == "delta":
                what, res = job.out.get()
            if what == "error":
                return self.error(503 if w.fault is not None else 500, res, "server_error")
            if res["reason"] == "cancelled":  # the client has gone: nobody to answer
                self.close_connection = True
                return
            usage = self.usage(ids, res)
            reason = "stop" if res["reason"] == "stop" else "length"
            if chat:
                ch = dict(index=0, message=dict(role="assistant", content=res["text"]), finish_reason=reason)
                d = dict(id=rid, object="chat.completion", created=created, model=self.model, choices=[ch])
            else:
                d = dict(id=rid, object="text_completion", created=created, model=self.model,
                         choices=[dict(index=0, text=res["text"], finish_reason=reason)])
            d.update(usage=usage, timings=res["timings"])
            if body.get("return_tokens"):
                d["tokens"] = res["tokens"]
                d["prompt_tokens_ids"] = ids
            return self.reply(200, d)
        # streaming: server-sent events, OpenAI chunk format
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(obj):
            if include_usage and "choices" in obj and "usage" not in obj:
                obj["usage"] = None  # the spec: null on every chunk but the usage chunk
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        try:
            if chat:
                send(chunk(kind, rid, created, delta=dict(role="assistant", content=""), name=self.model))
            while True:
                what, res = job.out.get()
                if what == "delta":
                    send(chunk(kind, rid, created, delta=dict(content=res), text=res, name=self.model))
                elif what == "error":
                    send(dict(error=dict(message=res, type="server_error")))
                    break
                elif res["reason"] == "cancelled":  # the client has gone
                    return
                else:
                    reason = "stop" if res["reason"] == "stop" else "length"
                    usage = self.usage(ids, res)
                    # with include_usage the finish chunk keeps its usage (older clients read it there) and the
                    # spec's usage chunk (choices: []) follows it
                    last = chunk(kind, rid, created, delta={}, text="", reason=reason,
                                 usage=usage if include_usage else None, name=self.model)
                    last["timings"] = res["timings"]
                    if body.get("return_tokens"):
                        last["tokens"] = res["tokens"]
                    send(last)
                    if include_usage:
                        send(dict(id=rid, object="chat.completion.chunk" if chat else "text_completion",
                                  created=created, model=self.model, choices=[], usage=usage))
                    break
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            job.cancel = True
            log("client went away: generation cancelled")


class Server(ThreadingHTTPServer):
    """one thread per connection. The port is bound exclusively: on Windows SO_REUSEADDR (http.server's default)
    lets a second server bind the same live port and the requests then split silently between the two, so there it
    is off and SO_EXCLUSIVEADDRUSE is on (elsewhere SO_REUSEADDR only reuses a port in TIME_WAIT). Counts the
    completion requests being answered (enter / leave), so a shutdown can wait for their last bytes"""
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def enter(self):
        with self.cv:
            self.active += 1

    def leave(self):
        with self.cv:
            self.active -= 1
            self.cv.notify_all()

    def wait_idle(self, timeout):
        """True once no completion request is being answered (at most timeout seconds)"""
        with self.cv:
            return self.cv.wait_for(lambda: self.active == 0, timeout)


def make_server(worker, cfg, name=None, avail_gb=None):
    """the HTTP server for a worker (None: the model still loads, requests get 503 until server.worker is set);
    Handler reads worker / cfg / name / avail_gb from it. Binds the port at once (port 0 picks a free one), so a
    port in use fails here"""
    srv = Server((opt(cfg, "host"), opt(cfg, "port")), Handler)
    srv.cv, srv.active = threading.Condition(), 0
    srv.worker, srv.cfg = worker, cfg
    srv.name = name if name is not None else model_name(cfg)
    srv.avail_gb = avail_gb or (worker.avail_gb if worker is not None else None)
    return srv


def main(argv=None):
    global args, MODEL, NAME, W, SRV, _avail_gb, _PUMP
    args = parse_args(argv)
    utf8_off = text_io_guard()
    _PUMP = LogPump()
    if quickedit_off():
        log("console QuickEdit mode turned off (a click or a selection in this window would pause the server)")
    if utf8_off:
        log("WARNING: Python UTF-8 mode is off (set PYTHONUTF8=1, and chcp 65001 in the console): output of "
            "localized tools may be garbled")
    if args.omp_blocktime != "default":
        os.environ["KMP_BLOCKTIME"] = args.omp_blocktime  # before torch loads its OpenMP runtime
    MODEL = model_dir(args.model)
    NAME = args.name or os.path.basename(MODEL.rstrip("\\/"))
    import gen_engine as ge
    _avail_gb = ge.avail_gb

    def on_fatal(code, reason):
        """the worker failed fast: stop serving and exit with code. The hard deadline ends the process even if the
        shutdown hangs (a stuck socket, an NPU call that never returns)"""
        def deadline():
            time.sleep(2.0)
            hard_exit(code, drain=0.2)
        threading.Thread(target=deadline, daemon=True).start()
        threading.Thread(target=SRV.shutdown, daemon=True).start()

    # the port first: a port in use (another server) fails here within a second, not after the model load; until
    # the model is ready every request gets 503 (GET /health: status "loading")
    try:
        SRV = make_server(None, args, NAME, _avail_gb)
    except OSError as e:
        log(f"cannot listen on {args.host}:{args.port}: {e} (is another server using this port?)")
        raise
    served = threading.Event()

    def serve():
        try:
            SRV.serve_forever(poll_interval=0.5)
        finally:
            served.set()

    threading.Thread(target=serve, daemon=True, name="http").start()
    threading.Thread(target=_guard, args=(args, _avail_gb), daemon=True).start()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
        log(f"WARNING: --host {args.host} without --api-key: the server is reachable from other machines without a key")
    W = Worker(args, avail_gb=_avail_gb, on_fatal=on_fatal)
    SRV.worker = W
    if W.fault is None:  # else a fault came while loading: on_fatal has stopped the server, no READY line
        log(f"SERVER_READY http://{args.host}:{args.port} model {NAME}")
        try:
            while not served.wait(0.5):
                pass
        except KeyboardInterrupt:
            log("interrupted")
    # /admin/shutdown has stopped the worker (and a fault has failed it); else (Ctrl+C) stop it now: every request
    # still active or queued is answered (a stream gets an error event and [DONE]) before the process ends
    W.stop("server stopped")
    threading.Thread(target=SRV.shutdown, daemon=True).start()
    SRV.wait_idle(1.5)  # the handlers write those last replies (on_fatal's deadline is 2 s)
    log(f"server stopped after {W.served} requests; lowest available physical memory {LOW[0]:.2f} GB")
    if W.exit_code:
        log(f"server exiting after fatal error (code {W.exit_code})")
        log("GEN_SERVER_FAILED")
    else:
        log("GEN_SERVER_DONE")
    hard_exit(W.exit_code)


def hard_exit(code, drain=2.0):
    """end the process now: interpreter teardown of XRT objects can hang (a faulted one always could, and would
    outlast the 2 s deadline of on_fatal), so skip it, after writing the queued log lines (at most drain seconds:
    a console paused by a selection must not keep the process alive) and flushing"""
    if _PUMP is not None:
        _PUMP.drain(drain)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except NPUFault:  # during loading / warm-up, before the worker loop runs
        traceback.print_exc()
        log("GEN_SERVER_FAILED")
        hard_exit(4)
    except Exception:
        traceback.print_exc()
        log("GEN_SERVER_FAILED")
        hard_exit(1)
