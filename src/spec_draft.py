# Prompt-lookup drafter and greedy 2-token speculative loop (stdlib only).
# Kept outside gen_spec.py so drafter changes do not invalidate gen_engine's packed-weight disk cache key.


class PromptLookup:
    """Draft tokens for the 2-token verify step (Engine.step_verify, shared_kv=1) by prompt lookup: the longest
    suffix of the history (max_n down to min_n tokens) that occurred before, at its most recent occurrence, proposes
    the token that followed it there. Pure Python, no model and no tensors: one dict per n-gram length from the
    n-gram to the position right after its latest occurrence, updated in O(max_n) per token (a few microseconds)
    and looked up in O(max_n). The history is the prompt and the output so far (stdlib only: gen_server and its
    unit tests import it without the NPU stack).
    Under greedy decoding the result does not depend on the drafts: a draft is kept only when the token picked from
    the verified position's logits equals it, so a bad draft only costs the step its second row."""

    MAX_N_LIMIT = 16

    def __init__(self, ids=(), max_n=4, min_n=2):
        if not 1 <= int(min_n) <= int(max_n) <= self.MAX_N_LIMIT:
            raise ValueError(
                f"PromptLookup: need 1 <= min_n <= max_n <= {self.MAX_N_LIMIT}, got min_n={min_n} max_n={max_n}"
            )
        self.max_n, self.min_n = int(max_n), int(min_n)
        self.reset(ids)

    def reset(self, ids=()):
        self.hist = []
        self.idx = {n: {} for n in range(self.min_n, self.max_n + 1)}
        for t in ids:
            self.push(t)

    def push(self, tok):
        """one more history token. The n-grams that end just before it now have a known next token (it), so they
        become lookup entries (a later occurrence replaces an earlier one: the most recent wins)"""
        h = self.hist
        h.append(int(tok))
        e = len(h) - 1  # position of the new token = the end of the n-grams before it
        for n, d in self.idx.items():
            if e >= n:
                d[tuple(h[e - n:e])] = e

    def extend(self, toks):
        for t in toks:
            self.push(t)

    def draft(self):
        """the proposed next token after the whole history, or None when no suffix of min_n..max_n tokens occurred
        before"""
        h, L = self.hist, len(self.hist)
        for n in range(self.max_n, self.min_n - 1, -1):
            if L > n:  # an earlier occurrence needs at least one token after it, before the suffix itself
                e = self.idx[n].get(tuple(h[L - n:]))
                if e is not None:
                    return h[e]
        return None

    def __len__(self):
        return len(self.hist)


def spec_generate(step, verify, lg, t, n, pick, lookup, eos=(), tmax=None, stats=None):
    """Greedy generation with prompt-lookup drafts and 2-token verify steps; the same tokens as the plain loop
    (pick(lg), then step(token, t)) whenever verify's two rows give the logits two such steps would.
      step(tok, t) -> logits after tok at position t (the batch-1 program: no draft)
      verify(tok, draft, t) -> (logits after tok at t, logits after draft at t + 1) (Engine.step_verify)
      lg: the logits that pick the token at position t (after the history's last token); lookup: a PromptLookup
      holding the history (positions 0..t-1). pick(lg) must be deterministic (greedy; penalties allowed when they
      depend on the history only), so the draft is kept exactly when the plain loop would have produced it.
    Returns the new tokens (at most n; the last one may be an end token, which is not fed). stats (a dict) counts
    steps, verifies, accepted drafts. tmax: no verify whose draft would land at position tmax or later."""
    st = stats if stats is not None else {}
    for k in ("steps", "verifies", "accepted"):
        st.setdefault(k, 0)
    out = []
    tok = pick(lg)
    while True:
        out.append(tok)
        if tok in eos or len(out) >= n:
            return out
        lookup.push(tok)
        d = lookup.draft() if (tmax is None or t + 1 < tmax) else None
        if d is None:
            lg = step(tok, t)
            st["steps"] += 1
            t += 1
            tok = pick(lg)
            continue
        lg0, lg1 = verify(tok, d, t)
        st["verifies"] += 1
        tok0 = pick(lg0)
        if tok0 == d:                       # the plain loop picks d at t + 1 too: keep it and its row's logits
            st["accepted"] += 1
            out.append(d)
            if d in eos or len(out) >= n:
                return out
            lookup.push(d)
            lg, t = lg1, t + 2
            tok = pick(lg)
        else:                               # rejected: slot t + 1 is overwritten by the next run at t + 1
            lg, t, tok = lg0, t + 1, tok0
