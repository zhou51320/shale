"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the head part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from pathlib import Path


PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")   # the picture formats a request may send (Pillow decodes them)


IM_END = "<|im_end|>"


IMAGE_PAD = "<|image_pad|>"


def rttime_limit_note() -> str:
    """#3238: Linux only. A hard RLIMIT_RTTIME that is not unlimited (PipeWire's client module sets it to 0 when rtkit is
    missing; every program started from that desktop inherits it) makes the kernel SIGKILL a process as soon as it
    checks a thread with an armed CPU timer, with no OOM kill and no message. Returns one sentence naming the cause and
    the fix, or "" when the limit is unlimited, the platform has no such limit or it cannot be read."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    if hard == resource.RLIM_INFINITY:
        return ""
    return (f"This session has a real-time CPU limit (RLIMIT_RTTIME hard limit {hard}; the desktop's audio system sets "
            "it to 0 when rtkit is not installed). Linux can then end a program with signal 9 for no visible reason. "
            "Install rtkit, or start PolyStrata outside the desktop session's limits, for example: "
            "systemd-run --user --collect -p LimitRTTIME=infinity -- strata serve ...")


LEFTOVER_SETTLE_S = 120.0       # #4051: how long an engine ended at a start is waited for to give its memory back


def listen_problem(host: str, port: int, e: OSError) -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is PolyStrata (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        if sys.platform == "win32":
            hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                    "or a firewall rule forbids it: start this one with a different --port")
        else:
            hint = ("This system does not allow it (on Linux and macOS, ports below 1024 need administrator rights): "
                    "start this one with a different --port")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's strata-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"


def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())


# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"


EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}


VISION_START = "<|vision_start|>"


# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
REPEAT_STOP_TOKENS = 256


ANSWER_ROOM_MIN_CAP = 1024    # 0.1.45: from this max_tokens on, thinking without a budget is closed early enough to leave room to answer


ANSWER_RESERVE_MIN = 512     # #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens


FIT_MIN_ROOM = 1024          # #5924: fit_max_tokens never shortens max_tokens below this (a 400 instead; see fit_floor)


def fit_floor(ctx: int) -> int:
    """#5924: the least room fit_max_tokens shortens a max_tokens to: FIT_MIN_ROOM (thinking plus an answer or a tool
    call), at most a quarter of a small context (test and tiny contexts keep their shortening)."""
    return max(1, min(FIT_MIN_ROOM, (ctx - CTX_SLACK) // 4))


# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 (opt-in "reasoning_close_retry": true): a reply that ends on its stop token still inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"


REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"


# opt-in "reasoning_plan_loop_recovery": true.  A short loop of planning phrases ("Let me ..." / "Let's ..." /
# "I'll ..." with few distinct steps) closes the thinking and asks for the next tool call or the answer, instead of
# spending the rest of the budget restating the plan.  The wrap-up is written as the model's own closing thought.
PLANNING_WRAP_UP = ("\n\nI have repeated the plan without taking action. Stop restating it and take the next step "
                    "now: call the needed tool directly if a tool is needed, otherwise give the final answer.\n"
                    "</think>\n\n")


# The budget's pass to an engine that says "hold" in READY carries GEN hold=N:ID (N: the reasoning tokens left, ID: the one
# token of </think>): the engine stops there with its session at exactly the tokens it sent, so the next pass (+ the wrap-up)
# continues from the live session.  Without it the engine ran a window or two past the cut, and the next pass read the
# whole reasoning again from the checkpoint before it.  The server's own key in `sampling`, never a client's.
HOLD_KEY = "_strata_hold"


# #728: opt-in handling of reasoning that repeats whole passages (which the single-token guard above cannot see).
# "reasoning_loop_recovery": "stop" ends the reply there; "recover" (or true) goes on from the same output with the
# low-effort instruction in place of the xhigh one.  Both off by default.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]


LOW_EFFORT = EFFORT_TEXT["low"]


LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)


LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times


LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)


LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)


LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window


PLAN_LOOP_CHARS = 6000           # the tail of the reasoning examined for a short planning loop

PLAN_LOOP_MIN_CHARS = 400

PLAN_LOOP_MIN_CUES = 10          # planning phrases in that tail ("Let me", "Let's", "I'll", Chinese equivalents)

PLAN_LOOP_MIN_DENSITY = 0.02     # ... and their count per character of the tail

PLAN_LOOP_NGRAM_WIDTH = 4        # tokens in the repeated short passages checked beside the planning phrases

PLAN_LOOP_NGRAM_COVERAGE = 0.55  # share of the tail's 4-token passages seen at least three times

PLAN_LOOP_NGRAM_MIN_TOKENS = 180

PLAN_LOOP_NGRAM_MIN_CUES = 6     # a repeated-passage loop needs at least these many planning phrases too

PLAN_LOOP_CUES = re.compile(
    r"(?:\b(?:let\s+me|let['’]s|let\s+us|i['’]ll|i\s+will|i['’]m\s+going\s+to|i\s+am\s+going\s+to|"
    r"i\s+need\s+to|i\s+should|we['’]ll|we\s+will|we\s+need\s+to|we\s+should|i['’]m\s+about\s+to)\b)"
    r"|让我|我来|我这就|我接下来|接下来我|先让我|我需要|我该|我们接下来|下一步我",
    re.IGNORECASE)

_PLAN_LOOP_TOKENS = re.compile(r"[A-Za-z0-9_'’]+|[\u4e00-\u9fff]|[^\w\s]")


# opt-in "content_loop_recovery": true.  After the thinking is closed, the model can write the same planning loop
# into the answer text instead of calling a tool (often with broken tool-call markup).  content_loop_metrics stops
# that answer early: it requires a much higher repeated-passage share than the reasoning guard so ordinary
# repetitive answers, tables and code are not touched.
CONTENT_LOOP_MIN_CUES = 10       # dense planning phrases in the tail
CONTENT_LOOP_MIN_DENSITY = 0.03  # ... per character of the tail (stricter than the reasoning guard)
CONTENT_LOOP_NGRAM_COVERAGE = 0.75   # share of the tail's 4-token passages seen at least three times
CONTENT_LOOP_NGRAM_MIN_CUES = 6
CONTENT_LOOP_NGRAM_MIN_DENSITY = 0.01   # repeated normal paragraphs have far fewer planning phrases than a loop


def planning_loop_metrics(text):
    """(cues, tokens, repeated-passage coverage) when the tail is a short planning loop, else None.

    Only reasoning is supplied. A model in a planning loop fills the thinking with variants of "Let me check ... /
    Let me run ... / I'll do ..." without making a tool call or reaching a conclusion; the whole-passage check in
    reasoning_repeat_coverage needs 2,000 words and 12-word repeats, so such a loop is not caught while there is
    still room to act. This looks at the last PLAN_LOOP_CHARS characters: a dense run of planning phrases, or planning
    phrases beside a high share of repeated 4-token passages, is a planning loop. Ordinary reasoning and repeated
    code (few planning phrases) do not match.
    """
    tail = text[-PLAN_LOOP_CHARS:]
    chars = len(tail)
    if chars < PLAN_LOOP_MIN_CHARS:
        return None
    cues = len(PLAN_LOOP_CUES.findall(tail))
    tokens = [t.lower() for t in _PLAN_LOOP_TOKENS.findall(tail)]
    if len(tokens) < PLAN_LOOP_NGRAM_MIN_TOKENS:
        return None
    width = PLAN_LOOP_NGRAM_WIDTH
    grams = [tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)]
    counts = collections.Counter(grams)
    coverage = sum(1 for g in grams if counts[g] >= 3) / max(1, len(grams))
    if (cues >= PLAN_LOOP_MIN_CUES and cues / chars >= PLAN_LOOP_MIN_DENSITY) or (
            cues >= PLAN_LOOP_NGRAM_MIN_CUES and coverage >= PLAN_LOOP_NGRAM_COVERAGE):
        return cues, len(tokens), coverage
    return None


def content_loop_metrics(text):
    """(cues, tokens, repeated-passage coverage) when the answer text is a planning loop, else None.

    Only content (the final answer text) is supplied.  A model that entered a planning loop can carry it on after
    the thinking is closed, writing the same "Let me ..." lines (often around broken tool-call markup) into the
    answer instead of calling a tool; the reasoning guard never sees it and the single-token guard cannot catch
    lines that vary.  This examines the last PLAN_LOOP_CHARS characters and requires a higher repeated-passage
    share than planning_loop_metrics, so ordinary answers, repeated code and data tables are left alone.  An
    unclosed `<tool_call>` block inside the repeated tail is also a match: broken markup is not a call and the
    retry at the reply's end cannot reach it when the opener is not at a line start.
    """
    tail = text[-PLAN_LOOP_CHARS:]
    chars = len(tail)
    if chars < PLAN_LOOP_MIN_CHARS:
        return None
    cues = len(PLAN_LOOP_CUES.findall(tail))
    tokens = [t.lower() for t in _PLAN_LOOP_TOKENS.findall(tail)]
    if len(tokens) < PLAN_LOOP_NGRAM_MIN_TOKENS:
        return None
    width = PLAN_LOOP_NGRAM_WIDTH
    grams = [tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)]
    counts = collections.Counter(grams)
    coverage = sum(1 for g in grams if counts[g] >= 3) / max(1, len(grams))
    unclosed_call = tail.count("<tool_call>") > tail.count("</tool_call>")
    if (cues >= CONTENT_LOOP_MIN_CUES and cues / chars >= CONTENT_LOOP_MIN_DENSITY) or (
            cues >= CONTENT_LOOP_NGRAM_MIN_CUES and cues / chars >= CONTENT_LOOP_NGRAM_MIN_DENSITY
            and coverage >= CONTENT_LOOP_NGRAM_COVERAGE) or (
            unclosed_call and coverage >= CONTENT_LOOP_NGRAM_COVERAGE):
        return cues, len(tokens), coverage
    return None


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


_QWEN4_RECOVERY_PAIRS = (
    ("Reasoning effort is set to xhigh.", "Reasoning effort is set to low."),
    ("Reasoning effort is set to high.", "Reasoning effort is set to low."),
)


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the xhigh/high effort sentence of the first system message replaced by the low one,
    then every token generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a
    literal `</think>` or vision marker in it (#537, #554) stays what it was.  Supports both Qwen3.8's full effort
    sentence (`HIGH_EFFORT` -> `LOW_EFFORT`) and Qwen4's concise sentence (`Reasoning effort is set to xhigh.` /
    `high.` -> `low.`).  None when no effort sentence is present as whole tokens in the first system message (a
    user's text never counts).  No answer or end-of-thinking is inserted."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    for old_text, new_text in ((HIGH_EFFORT, LOW_EFFORT), *_QWEN4_RECOVERY_PAIRS):
        old, new = tok.encode(old_text, parse_special=False), tok.encode(new_text, parse_special=False)
        for i in range(len(head) - len(old) + 1):
            if head[i:i + len(old)] == old:
                return ids[:i] + new + ids[i + len(old):] + list(generated)
    return None


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


KEEPALIVE_S = 10.0          # a held-back tool argument leaves the stream quiet: ping at least this often


# Anthropic clients add /v1/messages to their base URL themselves. A base URL that already ends in /v1 (copied from an OpenAI-style
# setup) makes them post /v1/v1/messages; these two paths mean the same as the real ones. Nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}


CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here


class ContextOverflow(ValueError):
    """A request that does not fit the context (a 400 on every API). It keeps the numbers, so /v1/messages can also say it the way Anthropic's API
    does: a client that decides from the wording (Claude Code compacts on "prompt is too long", and shortens max_tokens on "input length and
    `max_tokens` exceed context limit") then does what it does for Anthropic's own error (#4838)."""

    def __init__(self, text, *, prompt, context, max_new=None, min_room=None):
        super().__init__(text)
        self.prompt, self.context, self.max_new, self.min_room = prompt, context, max_new, min_room

    def anthropic_text(self) -> str:
        if self.min_room:              # #5924: room left, but less than an answer needs: the client should compact
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - self.min_room} maximum; {self}"
        if self.max_new is None or self.prompt > self.context - CTX_SLACK - 1:     # the prompt alone leaves no room: the largest one that still leaves a token
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - 1} maximum; {self}"
        return f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} > {self.context - CTX_SLACK}; {self}"


# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0


RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here


# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0


# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600


# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768


PP_FLOOR_TOK_S = 50.0


PP_SLACK = 3.0


def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v


PAR_COUNTERS = os.environ.get("STRATA_PAR_COUNTERS") == "1"   # research counters (queue wait for a slot), shown in /v1/status


# STRATA_COALESCE_PREFILL=N (research, PAR-H; needs the engine's BCO / BCOK lines): a request that takes the control lines
# for its admission also sends the prompts of up to N-1 requests still waiting for them (BCO <slot> <ids>, into free slots
# it reserves for them); the engine reads all the prompts in ONE layer-major pass, so the experts a layer streams are
# read once for all of them, and each waiting request then finds its prompt in its slot.  0: off.  Unset: on for an
# engine whose INFO says co_read=1 (strata-poly with --batch), up to its batch slots (_co_n() in server.py).
COALESCE_PREFILL = max(0, int(os.environ.get("STRATA_COALESCE_PREFILL") or 0))


COALESCE_TOKENS = max(256, int(os.environ.get("STRATA_COALESCE_TOKENS") or 16384))   # prompt tokens read together at most


COALESCE_WAIT_MS = max(0, int(os.environ.get("STRATA_COALESCE_WAIT_MS") or 0))       # a burst's later requests register within this long


# Adaptive: a read is shared (and the leader waits for its followers) only when this engine has seen at least
# COALESCE_MIN_REQS requests arrive within COALESCE_BURST_MS (the leader's own included).  Fewer than that - one or two
# requests per engine, as 8 requests on 4 replicas - read plainly, with no wait: nothing to share, and the wait and the
# longer pass only cost (measured 4 x 1 replicas at 8 requests: 168 against 196 tok/s with an unconditional wait).
COALESCE_MIN_REQS = max(2, int(os.environ.get("STRATA_COALESCE_MIN_REQS") or 3))


COALESCE_BURST_MS = max(10, int(os.environ.get("STRATA_COALESCE_BURST_MS") or 250))


STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen


STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window


STALL_FAULTS_EPS = 256      # hard (major) page faults / page-ins only (soft faults never exempt a stalled engine)


def engine_frozen(base: tuple[float, ...], now: tuple[float, ...]) -> bool:
    """#1317: True when two activity samples (cpu_s, io_bytes[, hard_faults]) show no work between them."""
    if not base or not now or len(base) < 2 or len(now) < 2:
        return False
    if (now[0] - base[0]) > STALL_CPU_EPS_S or (now[1] - base[1]) > STALL_IO_EPS_B:
        return False
    if len(base) >= 3 and len(now) >= 3 and (now[2] - base[2]) > STALL_FAULTS_EPS:
        return False
    return True


# ------------------------------------------------------------------------------------------------
# Long-horizon agent loop repair (v0.6 IQ3_XXS): history can feed a model its own degenerate thinking and
# repeated tool calls.  The live guards in server.py only see one response; these helpers clean what a client
# sends back on the NEXT request, before it is rendered into the prompt.

REASONING_PRUNE_MIN_CHARS = 240     # shorter reasoning is left exactly as it was
REASONING_PRUNE_TAIL_CHARS = 8192   # only a periodic suffix of this tail is judged (bounded cost)
REASONING_PRUNE_MAX_PERIOD = 512    # a period longer than this is checked at word level instead
REASONING_PRUNE_WORD_PERIOD = 200
REASONING_PRUNE_MIN_CUT = 160       # never trim a short run (e.g. the trailing 9s of "...3999")


def _cut_after_one_period(text: str, period: int) -> str:
    """The prefix plus one copy of the periodic suffix: enough context, none of the loop."""
    n = len(text)
    if period < 1 or n < 2 * period:
        return text
    run_end = n
    while run_end - 2 * period >= 0 and text[run_end - 2 * period:run_end - period] == text[run_end - period:run_end]:
        run_end -= period
    return text[:run_end].rstrip()


def prune_reasoning_loop(text: str) -> str:
    """Cut an obviously repeated tail from one reasoning_content string.

    This is deliberately conservative: ordinary reasoning is returned byte for byte.  It catches the two shapes
    seen in the IQ3_XXS loop (a phrase repeated hundreds of times, and a long digit/word strand cycling a short
    pattern), while leaving a normal long analysis alone.  A repeated *block* (>= one long paragraph) is trimmed
    after its first copy; a short unit must repeat at least three times.
    """
    if not isinstance(text, str) or len(text) < REASONING_PRUNE_MIN_CHARS:
        return text
    n = len(text)
    tail_start = max(0, n - REASONING_PRUNE_TAIL_CHARS)
    tail = text[tail_start:]
    m = len(tail)

    # 1) The whole tail is periodic (any phase of an infinite repetition is periodic with the same period).
    if m >= 2:
        p = (tail + tail).find(tail, 1, m)
        if 0 < p <= min(REASONING_PRUNE_MAX_PERIOD, m // 2):
            # A single very short repeated unit needs at least three copies; two are normal prose.
            copies = m // p
            if copies >= 3 or p >= 32:
                cut = _cut_after_one_period(text, p)
                if n - len(cut) >= REASONING_PRUNE_MIN_CUT:
                    return cut

    # 2) A stable prefix followed by a periodic suffix.  Compare only the last period pairs; the cap keeps the
    #    scan bounded (sum of 2*p for p <= 512).
    maxp = min(REASONING_PRUNE_MAX_PERIOD, m // 2)
    for p in range(1, maxp + 1):
        if tail[-p:] != tail[-2 * p:-p]:
            continue
        # count a third copy when the unit is short, so normal doubled words/phrases are not trimmed
        if 2 * p < 120 and (3 * p > m or tail[-3 * p:-2 * p] != tail[-p:]):
            continue
        cut = _cut_after_one_period(text, p)
        if cut and n - len(cut) >= REASONING_PRUNE_MIN_CUT:
            return cut

    # 3) Word-level periods catch repeated prose whose whitespace/case is not byte-identical.
    matches = list(re.finditer(r"\w+|[^\w\s]", text, re.UNICODE))
    if len(matches) >= 12:
        toks = [m.group(0).casefold() for m in matches]
        limit = min(len(toks) // 2, REASONING_PRUNE_WORD_PERIOD)
        for p in range(1, limit + 1):
            if toks[-p:] != toks[-2 * p:-p]:
                continue
            run_start = len(toks) - p
            while run_start >= p and toks[run_start - p:run_start] == toks[run_start:run_start + p]:
                run_start -= p
            repeats = (len(toks) - run_start) // p
            unit_chars = matches[min(len(toks) - 1, run_start + p - 1)].end() - matches[run_start].start()
            if repeats < 3 and not (repeats >= 2 and unit_chars >= 200):
                continue
            cut = matches[run_start + p - 1].end()
            if n - (len(text[:cut].rstrip())) >= REASONING_PRUNE_MIN_CUT:
                return text[:cut].rstrip()
    return text


def prune_reasoning_history(messages):
    """Return a copy of `messages` whose assistant reasoning_content has repeated loop tails trimmed."""
    out = None
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for key in ("reasoning_content", "reasoning"):
            value = m.get(key)
            if not isinstance(value, str):
                continue
            pruned = prune_reasoning_loop(value)
            if pruned != value:
                if out is None:
                    out = list(messages)
                nm = dict(out[i])
                nm[key] = pruned
                out[i] = nm
    return out if out is not None else messages


def _content_text(content) -> str:
    """Text of a normalized message's content (a string or a list of content parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) for p in content
                       if isinstance(p, dict) and p.get("type") in ("text", None))
    return "" if content is None else str(content)


def _canonical_argument_value(value):
    """Stable, JSON-serializable form of a tool argument value (crlf-normalized strings, sorted object keys)."""
    if isinstance(value, str):
        return value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if isinstance(value, dict):
        return {str(k): _canonical_argument_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_argument_value(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def tool_call_signature(name, arguments) -> str:
    """Canonical identity of one tool call: equal when name and argument values are equal.

    Argument key order and JSON whitespace do not matter; a JSON string is decoded when possible.  Tool-call ids
    are deliberately not part of the identity (a client makes a new id for every retry).
    """
    if isinstance(arguments, str):
        raw = arguments.strip()
        try:
            val = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            val = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    else:
        val = arguments
    return f"{name}\x1f{json.dumps(_canonical_argument_value(val), ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"


def _call_signature(call):
    if isinstance(call, dict):
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        if isinstance(fn, dict):
            return tool_call_signature(fn.get("name"), fn.get("arguments"))
    return tool_call_signature(None, call)


def _is_real_user_message(message) -> bool:
    """A user turn, not a template's tool response or the harness's runtime-context reminder."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    text = _content_text(message.get("content")).strip()
    if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
        return False
    if text.startswith("<system-reminder>") and text.endswith("</system-reminder>"):
        return False
    return True


def _current_turn_start(messages) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if _is_real_user_message(messages[i]):
            return i
    return 0


def _tool_unit(messages, i):
    """(start, end, key) for an assistant tool-call message at i and the contiguous tool results after it."""
    m = messages[i]
    if not (isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")):
        return None
    calls = m.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return None
    j = i + 1
    while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
        j += 1
    if j == i + 1:
        return None
    results = tuple(_content_text(messages[k].get("content")).strip() for k in range(i + 1, j))
    call_sigs = tuple(_call_signature(c) for c in calls)
    if len(results) != len(call_sigs):
        return None
    return i, j, (call_sigs, results)


def collapse_tool_loop_history(messages):
    """Collapse repeated identical tool-call / tool-result cycles in the current user turn.

    Returns (cleaned_messages, info).  Only a cycle whose *entire* tool call(s) and result text(s) repeat exactly
    is removed, and only within the current user turn.  Different arguments or different results (real polling,
    retests after an edit) are left untouched, as are all earlier user turns.
    """
    if not isinstance(messages, list):
        return messages, {"loop_detected": False, "collapsed_tool_cycles": 0}
    turn_start = _current_turn_start(messages)
    units = []
    i = turn_start
    while i < len(messages):
        unit = _tool_unit(messages, i)
        if unit is not None:
            units.append(unit)
            i = unit[1]
        else:
            i += 1
    # A loop is a *tight* repetition: the same call+result adjacent, or a short cycle (period 2/3) repeating
    # back-to-back.  Identical reload/console calls spread across a real repair sequence (edit -> reload -> wait
    # -> screenshot -> edit -> reload) are normal agent work, not a loop, and must not be collapsed.
    drop = set()
    i = 0
    while i < len(units):
        matched = False
        for period in (1, 2, 3):
            if i + 2 * period > len(units):
                continue
            first = [units[k][2] for k in range(i, i + period)]
            j = i + period
            copies = 1
            while j + period <= len(units) and [units[k][2] for k in range(j, j + period)] == first:
                copies += 1
                j += period
            if copies >= 2:
                drop.update(range(i + period, j))
                i = j
                matched = True
                break
        if not matched:
            i += 1
    info = {"turn_start": turn_start, "collapsed_tool_cycles": len(drop), "loop_detected": bool(drop),
            "tool_loop_detected": bool(drop)}
    if drop:
        gone = set()
        for idx in drop:
            start, end, _ = units[idx]
            gone.update(range(start, end))
        clean = [m for n, m in enumerate(messages) if n not in gone]
    else:
        clean = messages

    # Repeated reasoning across consecutive tool steps is also a loop seed, even when the calls differ.
    last_reasoning = None
    seen_heads = set()
    loop_reasoning = False
    for m in clean[turn_start:]:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        text = m.get("reasoning_content") or m.get("reasoning")
        if not isinstance(text, str) or not text.strip():
            continue
        norm = re.sub(r"\s+", " ", text).strip()
        # The first sentence is the strongest tell: "The user repeated the question." can be followed by a
        # different file name each step, so a fixed longer prefix would miss it.  With no sentence end, use a
        # bounded prefix; a repeated long head is the same degenerate pattern.
        head = re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s*", norm, maxsplit=1)[0].casefold()
        if len(head) < 24:
            head = norm[:48].casefold()
        if (last_reasoning is not None and norm == last_reasoning and len(norm) >= 40) or \
                (len(head) >= 24 and head in seen_heads):
            loop_reasoning = True
        if len(norm) >= 40:
            last_reasoning = norm
        if len(head) >= 24:
            seen_heads.add(head)
    if loop_reasoning:
        info["loop_detected"] = True
    info["reasoning_loop"] = loop_reasoning
    return clean, info


def _drop_stale_turn_reasoning(messages, turn_start):
    """When a loop was found, keep only the newest assistant thinking and drop earlier loop seeds.

    Model reasoning is not something the tool results depend on; older steps' thinking is what lets a degenerate
    sentence ("The user repeated the question") be copied into every following step.  The newest thinking is kept
    (it describes the work just done), and messages before this user turn are left alone.
    """
    assistant_with_reasoning = []
    for i in range(turn_start, len(messages)):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "assistant" and (
                isinstance(m.get("reasoning_content"), str) or isinstance(m.get("reasoning"), str)):
            assistant_with_reasoning.append(i)
    if len(assistant_with_reasoning) <= 1:
        return messages, 0
    keep = assistant_with_reasoning[-1]
    out = list(messages)
    dropped = 0
    for i in assistant_with_reasoning[:-1]:
        nm = {k: v for k, v in out[i].items() if k not in ("reasoning_content", "reasoning")}
        out[i] = nm
        dropped += 1
    return out, dropped


def _tight_tool_loop_detected(messages, turn_start: int) -> bool:
    """True when the current turn contains an immediately adjacent repeat of the same tool call(s) and results.

    Read-only: only *adjacent* tool units inside the actual message list count, and no message ever leaves the
    history.  Two identical calls separated by an edit, a wait or any other tool/answer step are normal agent work.
    """
    units = []
    i = turn_start
    while i < len(messages):
        unit = _tool_unit(messages, i)
        if unit is not None:
            units.append(unit)          # (start, end, (call_sigs, results))
            i = unit[1]
        else:
            i += 1
    for i in range(len(units)):
        for period in (1, 2, 3):
            j = i + period
            if j + period > len(units):
                continue
            first = [units[k][2] for k in range(i, j)]
            if [units[k][2] for k in range(j, j + period)] != first:
                continue
            if all(units[k][0] == units[k - 1][1] for k in range(i + 1, j + period)):
                return True
    return False


def sanitize_history(messages):
    """Inspect history before rendering and return it UNCHANGED, plus read-only loop-guard information.

    Never prune reasoning, never collapse/delete tool-call cycles and never rewrite an assistant message.  Earlier
    versions of this guard did that; removing the model's accumulated geometry/planning reasoning from the current
    user turn made its spatial and physical understanding worse than before the repetition fix.  The history is the
    model's working memory: only the *response side* may suppress a call that is repeating an already executed one
    when a tight loop was actually observed.  All flags here are read-only evidence for that live guard.
    """
    info = {"loop_detected": False, "tool_loop_detected": False, "collapsed_tool_cycles": 0,
            "pruned_reasoning": 0, "dropped_history_reasoning": 0, "executed_signatures": ()}
    if not isinstance(messages, list):
        return messages, info
    turn_start = _current_turn_start(messages)
    info["turn_start"] = turn_start
    detected = _tight_tool_loop_detected(messages, turn_start)
    info["loop_detected"] = detected
    info["tool_loop_detected"] = detected
    sigs = []
    for m in messages[turn_start:]:
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            sigs.extend(_call_signature(c) for c in m["tool_calls"])
    info["executed_signatures"] = tuple(dict.fromkeys(sigs))
    return messages, info
