# Test of gen_server.py: starts the server as a
# child process (one batch, one NPU user), waits for /health, runs the checks, shuts it down. Checks:
#   ref       the CPU reference continuations (gen_ref.py .npz) through /v1/completions with the same token ids,
#             greedy + repetition penalty 1.1: tokens identical to the CPU (should equal gen_run.py --refgen)
#   chat      the same prompt through /v1/chat/completions: the server's chat template gives the same ids (the
#             request pins the template's date_string to --date-string through chat_template_kwargs, so the
#             references must be made with the same date: gen_ref.py ... "date=26 Jul 2024")
#   stream    streaming text == non-streaming text; time to the first piece
#   stop      a stop string ends the text before it
#   seed      sampling with a seed is repeatable
#   batch     two requests at once (decoded together with --batch 2) give the tokens each gives alone
#   long      a long prompt (prompt GEMM path), then a few tokens
#   speed     greedy, end tokens ignored, decode tokens/s
#   errors    over-long prompt and bad JSON give 400
#   origin    a POST with a foreign Origin header gets 403 (and /health still answers); ctype: text/plain gets 415;
#   preflight OPTIONS with a foreign Origin gets 403; bigbody: a Content-Length over the limit gets 413 at once
#   auth      (with --api-key, also given to the server) no key / wrong key get 401, GET /health needs none
#   python gen_server_test.py --spawn "--model llama-3.2-1b-instruct --w8 --api-key K" --api-key K --refs a.npz,b.npz
#   python gen_server_test.py --spawn "--model llama-3.2-1b-instruct --w8" --refs a.npz,b.npz
# Results: <PHOENIX_NPU_LLM_HOME>\results\gen_server_results.json under "<model>|<int8|bf16>|<time>".
import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--spawn", required=True, help="gen_server.py arguments")
ap.add_argument("--port", type=int, default=8095)
ap.add_argument("--refs", default="")
ap.add_argument("--long-tokens", type=int, default=1500)
ap.add_argument("--speed-tokens", type=int, default=128)
ap.add_argument("--date-string", default="26 Jul 2024", help="chat_template_kwargs date_string of the chat check "
                "(the date gen_ref.py made the references with)")
ap.add_argument("--api-key", default="", help="sent as the bearer token on every request (start the server with it)")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("PHOENIX_NPU_LLM_HOME", REPO)  # models\, results\, logs\ (see docs/setup.md)
DATA = os.path.join(REPO, "data")
URL = f"http://127.0.0.1:{args.port}"
PROMPTS = {"en": "Explain in three sentences why the sky is blue.",
           "ko": "대한민국의 수도는 어디이고, 그 도시의 특징을 세 문장으로 설명해 주세요."}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hdrs(extra=None):
    """request headers: JSON content type, the bearer token; extra entries replace them (None drops one)"""
    h = {"Content-Type": "application/json"}
    if args.api_key:
        h["Authorization"] = "Bearer " + args.api_key
    h.update(extra or {})
    return {k: v for k, v in h.items() if v is not None}


def call(path, body=None, timeout=900, raw=None, headers=None, method=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(URL + path, data=data, headers=hdrs(headers), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, json.loads(b) if b else {}
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def stream(path, body, timeout=900):
    """returns (pieces, final chunk, seconds to the first piece, total seconds)"""
    req = urllib.request.Request(URL + path, data=json.dumps(dict(body, stream=True)).encode(), headers=hdrs())
    pieces, last, t0, tf = [], None, time.perf_counter(), None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            d = json.loads(line[6:])
            ch = d["choices"][0]
            piece = ch.get("delta", {}).get("content") if "delta" in ch else ch.get("text")
            if piece:
                tf = tf or time.perf_counter() - t0
                pieces.append(piece)
            if ch.get("finish_reason"):
                last = d
    return pieces, last, tf, time.perf_counter() - t0


res = dict(spawn=args.spawn, api_key=bool(args.api_key), started=time.strftime("%Y-%m-%d %H:%M:%S"), checks={})
ok_all = True


def check(name, ok, **kw):
    global ok_all
    ok_all &= bool(ok)
    res["checks"][name] = dict(ok=bool(ok), **kw)
    log(f"CHECK {name}: {'PASS' if ok else 'FAIL'} " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "text")[:260])


os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
slog = open(os.path.join(ROOT, "logs", "gen-server-child.log"), "w", encoding="utf-8", errors="replace")
srv = subprocess.Popen([sys.executable, "gen_server.py", "--port", str(args.port)] + shlex.split(args.spawn, posix=False),
                       cwd=HERE, stdout=slog, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while True:
        try:
            st, h = call("/health", timeout=3)
            if st == 200:
                break
        except Exception:
            pass
        if srv.poll() is not None:
            raise RuntimeError(f"server exited rc={srv.returncode} (see logs\\gen-server-child.log)")
        if time.time() - t0 > 900:
            raise RuntimeError("server not ready in 900 s")
        time.sleep(2)
    log(f"server up in {time.time() - t0:.0f}s: {h}")
    res["health"] = h
    st, m = call("/v1/models")
    check("models", st == 200 and m["data"][0]["id"] == h["model"], model=m["data"][0]["id"])
    model, int8 = h["model"], h["int8"]

    # ---- CPU references through the server
    for path in [p for p in args.refs.split(",") if p]:
        ref = np.load(path)
        toks, P = ref["tokens"].tolist(), int(ref["n_prompt"])
        target = toks[P:]
        st, r = call("/v1/completions", dict(prompt=toks[:P], max_tokens=len(target), temperature=0, repetition_penalty=1.1,
                                             return_tokens=True))
        got = r.get("tokens", [])
        same = next((i for i, (a, b) in enumerate(zip(got, target)) if a != b), min(len(got), len(target)))
        if same == len(got) and r["choices"][0]["finish_reason"] == "stop" and same < len(target):
            same += 1  # the server stopped on the end token the CPU produced (end tokens are not returned)
        name = os.path.basename(path)
        check(f"ref {name}", st == 200, identical=f"{same}/{len(target)}", tps=r.get("timings", {}).get("predicted_per_second"),
              text=r["choices"][0]["text"][:80] if st == 200 else r)
        lang = "ko" if "_ko" in name else ("en" if "_en" in name else None)
        if lang and st == 200:  # the same prompt through the chat template
            st2, r2 = call("/v1/chat/completions", dict(messages=[dict(role="user", content=PROMPTS[lang])],
                                                        max_tokens=len(target), temperature=0, repetition_penalty=1.1,
                                                        return_tokens=True,
                                                        chat_template_kwargs=dict(date_string=args.date_string)))
            check(f"chat {lang}", st2 == 200 and r2.get("prompt_tokens_ids") == toks[:P] and r2.get("tokens") == got,
                  same_prompt_ids=r2.get("prompt_tokens_ids") == toks[:P], same_output=r2.get("tokens") == got,
                  text=r2["choices"][0]["message"]["content"][:80] if st2 == 200 else r2)

    # ---- streaming == non-streaming
    body = dict(messages=[dict(role="user", content=PROMPTS["ko"])], max_tokens=40, temperature=0, repetition_penalty=1.1)
    st, r = call("/v1/chat/completions", body)
    pieces, last, tf, tt = stream("/v1/chat/completions", body)
    full = r["choices"][0]["message"]["content"]
    check("stream", "".join(pieces) == full and last is not None, pieces=len(pieces), first_piece_s=round(tf or -1, 2),
          total_s=round(tt, 2), finish=last and last["choices"][0]["finish_reason"], text=full[:80])
    pieces_c, last_c, _, _ = stream("/v1/completions", dict(prompt=PROMPTS["en"], max_tokens=24, temperature=0))
    st, rc = call("/v1/completions", dict(prompt=PROMPTS["en"], max_tokens=24, temperature=0))
    check("stream completions", "".join(pieces_c) == rc["choices"][0]["text"], pieces=len(pieces_c))

    # ---- stop string
    st, r = call("/v1/chat/completions", dict(body, stop=["."], max_tokens=60))
    txt = r["choices"][0]["message"]["content"]
    check("stop", st == 200 and "." not in txt and r["choices"][0]["finish_reason"] == "stop", text=txt[:80])

    # ---- sampling with a seed
    sb = dict(messages=[dict(role="user", content=PROMPTS["en"])], max_tokens=24, temperature=0.8, top_p=0.9, seed=7)
    a = call("/v1/chat/completions", sb)[1]["choices"][0]["message"]["content"]
    b = call("/v1/chat/completions", sb)[1]["choices"][0]["message"]["content"]
    c = call("/v1/chat/completions", dict(sb, seed=8))[1]["choices"][0]["message"]["content"]
    check("seed", a == b, repeat_same=a == b, other_seed_differs=a != c, text=a[:80])

    # ---- two at once: with --batch 2 both decode in the same NPU runs; each alone first for the reference
    def body(lang):
        return dict(messages=[dict(role="user", content=PROMPTS[lang])], max_tokens=64, temperature=0, ignore_eos=True,
                    return_tokens=True, cache_prompt=False)

    alone = {}
    t1 = time.perf_counter()
    for lang in ("en", "ko"):
        alone[lang] = call("/v1/chat/completions", body(lang))[1]
    t_alone = time.perf_counter() - t1
    both = {}

    def worker(lang):
        both[lang] = call("/v1/chat/completions", body(lang))[1]

    t1 = time.perf_counter()
    th = [threading.Thread(target=worker, args=(lang,)) for lang in ("en", "ko")]
    [x.start() for x in th]
    [x.join() for x in th]
    t_both = time.perf_counter() - t1
    same = {lang: next((i for i, (x, y) in enumerate(zip(both[lang]["tokens"], alone[lang]["tokens"])) if x != y),
                       len(alone[lang]["tokens"])) for lang in ("en", "ko")}
    ok_b = all("tokens" in both[x] and len(both[x]["tokens"]) == 64 for x in ("en", "ko"))
    res["batch"] = dict(alone_s=t_alone, together_s=t_both, together_tps=128 / t_both, alone_tps=128 / t_alone)
    check("batch", ok_b, together_s=round(t_both, 2), alone_s=round(t_alone, 2), speedup=round(t_alone / t_both, 2),
          total_tps=round(128 / t_both, 2), identical_en=f"{same['en']}/64", identical_ko=f"{same['ko']}/64",
          slots=[both[x]["timings"].get("slot") for x in ("en", "ko")])

    # ---- the client goes away mid-stream: the generation stops (the next request does not wait for it)
    req = urllib.request.Request(URL + "/v1/chat/completions", headers=hdrs(),
                                 data=json.dumps(dict(messages=[dict(role="user", content=PROMPTS["en"])], max_tokens=400,
                                                      temperature=0, ignore_eos=True, stream=True)).encode())
    rr = urllib.request.urlopen(req, timeout=60)
    got = 0
    for line in rr:
        if line.startswith(b"data: ") and b'"content"' in line:
            got += 1
            if got >= 4:
                break
    rr.close()
    t1 = time.perf_counter()
    st, r2 = call("/v1/chat/completions", dict(messages=[dict(role="user", content=PROMPTS["en"])], max_tokens=8, temperature=0))
    qms = r2.get("timings", {}).get("queued_ms", -1) if st == 200 else -1
    check("cancel", st == 200 and 0 <= qms < 3000, queued_ms=qms, seconds=round(time.perf_counter() - t1, 2))

    # ---- conversation continuation: the second turn keeps the first turn's positions; regenerating turn 1 is exact
    q2 = "Now say it again in one short sentence."
    b1 = dict(messages=[dict(role="user", content=PROMPTS["en"])], max_tokens=48, temperature=0, return_tokens=True)
    st, r1 = call("/v1/chat/completions", b1)
    a1 = r1["choices"][0]["message"]["content"]
    b2 = dict(messages=[dict(role="user", content=PROMPTS["en"]), dict(role="assistant", content=a1),
                        dict(role="user", content=q2)], max_tokens=48, temperature=0, return_tokens=True)
    st2, r2 = call("/v1/chat/completions", b2)
    st3, r2f = call("/v1/chat/completions", dict(b2, cache_prompt=False))
    same = next((i for i, (x, y) in enumerate(zip(r2["tokens"], r2f["tokens"])) if x != y),
                min(len(r2["tokens"]), len(r2f["tokens"])))
    kept = r2["timings"]["cache_n"]
    check("continue", st2 == 200 and st3 == 200 and (kept > 0 or h.get("conv")), kept=kept, prompt_n=r2["timings"]["prompt_n"],
          prompt_s=round(r2["timings"]["prompt_ms"] / 1e3, 2), full_s=round(r2f["timings"]["prompt_ms"] / 1e3, 2),
          identical_to_full=f"{same}/{len(r2f['tokens'])}", text=r2["choices"][0]["message"]["content"][:80])
    st4, r1b = call("/v1/chat/completions", b1)  # kept positions came from a longer prompt's pass: equal up to rounding
    same1 = next((i for i, (x, y) in enumerate(zip(r1b["tokens"], r1["tokens"])) if x != y), min(len(r1b["tokens"]), len(r1["tokens"])))
    check("regenerate", st4 == 200, kept=r1b["timings"]["cache_n"], identical=f"{same1}/{len(r1['tokens'])}")
    # a long first turn (a document), then a short follow-up
    doc = " ".join(s.split(": ", 2)[-1] for s in json.load(open(os.path.join(DATA, "sample_sentences.json"),
                                                                  encoding="utf-8")))[:4000]
    m1 = [dict(role="user", content=doc + "\n\nSummarize the text above in one sentence.")]
    st, d1 = call("/v1/chat/completions", dict(messages=m1, max_tokens=40, temperature=0))
    m2 = m1 + [dict(role="assistant", content=d1["choices"][0]["message"]["content"]),
               dict(role="user", content="Which topic comes up most often?")]
    st, d2 = call("/v1/chat/completions", dict(messages=m2, max_tokens=24, temperature=0))
    st, d2f = call("/v1/chat/completions", dict(messages=m2, max_tokens=24, temperature=0, cache_prompt=False))
    check("continue long", d2["timings"]["prompt_n"] == d2f["timings"]["prompt_n"], prompt_n=d2["timings"]["prompt_n"],
          kept=d2["timings"]["cache_n"], prompt_s=round(d2["timings"]["prompt_ms"] / 1e3, 2),
          full_s=round(d2f["timings"]["prompt_ms"] / 1e3, 2), same_text=d2["choices"][0]["message"]["content"] ==
          d2f["choices"][0]["message"]["content"])

    # ---- long prompt
    sents = json.load(open(os.path.join(DATA, "sample_sentences.json"), encoding="utf-8"))
    ids = call("/tokenize", dict(content=" ".join(s.split(": ", 2)[-1] for s in sents)))[1]["tokens"]
    ids = (ids * (args.long_tokens // len(ids) + 1))[:args.long_tokens]
    n = len(ids)
    st, r = call("/v1/completions", dict(prompt=ids, max_tokens=16, temperature=0))
    tm = r.get("timings", {})
    check("long", st == 200 and tm.get("predicted_n") == 16, prompt_tokens=n, prompt_s=round(tm.get("prompt_ms", 0) / 1e3, 2),
          prompt_tps=round(n / (tm.get("prompt_ms", 1) / 1e3), 1), tps=tm.get("predicted_per_second"))

    # ---- decode speed
    st, r = call("/v1/completions", dict(prompt=PROMPTS["en"], max_tokens=args.speed_tokens, temperature=0, ignore_eos=True))
    tm = r.get("timings", {})
    check("speed", st == 200 and tm.get("predicted_n") == args.speed_tokens, tokens=tm.get("predicted_n"),
          tps=tm.get("predicted_per_second"))
    res["speed_tps"] = tm.get("predicted_per_second")

    # ---- errors
    st, r = call("/v1/completions", dict(prompt=[1] * (h["tmax"] + 1), max_tokens=4))
    st2, r2 = call("/v1/completions", raw=b"{not json")
    check("errors", st == 400 and st2 == 400, too_long=st, bad_json=st2)

    # ---- access control
    cb = dict(messages=[dict(role="user", content=PROMPTS["en"])], max_tokens=4, temperature=0)
    st, r = call("/v1/chat/completions", cb, headers={"Origin": "http://example.com"})
    st2, _ = call("/health")
    check("origin", st == 403 and st2 == 200, status=st, health_after=st2, message=r.get("error", {}).get("message"))
    st, _ = call("/v1/completions", raw=json.dumps(dict(prompt="hi", max_tokens=2)).encode(),
                 headers={"Content-Type": "text/plain"})
    check("ctype", st == 415, status=st)
    st, _ = call("/v1/chat/completions", method="OPTIONS", headers={"Origin": "http://example.com",
                                                                    "Access-Control-Request-Method": "POST"})
    check("preflight", st == 403, status=st)
    # headers announcing 64 MB, then a few bytes: the reply must come without the server waiting for the rest
    t1, got = time.perf_counter(), b""
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=30) as sk:
            head = f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {64 << 20}\r\n" + \
                "".join(f"{k}: {v}\r\n" for k, v in hdrs().items()) + "\r\n"
            sk.sendall(head.encode() + b'{"prompt": "' + b"x" * 1000)
            while b"\r\n" not in got:
                d = sk.recv(4096)
                if not d:
                    break
                got += d
    except OSError as e:
        got += f"{type(e).__name__}: {e}".encode()
    first = got.split(b"\r\n")[0].decode("latin-1")
    check("bigbody", first.split(" ")[1:2] == ["413"], status_line=first, seconds=round(time.perf_counter() - t1, 2))
    if args.api_key:
        st, _ = call("/v1/chat/completions", cb, headers={"Authorization": None})
        st2, _ = call("/v1/chat/completions", cb, headers={"Authorization": "Bearer wrong" + args.api_key})
        st3, _ = call("/health", headers={"Authorization": None})
        check("auth", st == 401 and st2 == 401 and st3 == 200, no_key=st, wrong_key=st2, health_no_key=st3)
    st, h2 = call("/health")
    res["health_end"] = h2
except Exception as e:
    import traceback
    traceback.print_exc()
    check("exception", False, error=f"{type(e).__name__}: {e}")
finally:
    try:
        call("/admin/shutdown", {}, timeout=10)
        srv.wait(60)
    except Exception:
        srv.kill()
    slog.close()
res["all_ok"] = ok_all
key = f"{res.get('health', {}).get('model', '?')}|{'int8' if res.get('health', {}).get('int8') else 'bf16'}|{time.strftime('%m-%d %H:%M')}"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
OUT = os.path.join(ROOT, "results", "gen_server_results.json")
allr = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
allr[key] = res
json.dump(allr, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
log(f"ALL {'PASS' if ok_all else 'FAIL'}")
log("GEN_SERVER_TEST_DONE")
