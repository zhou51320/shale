"""Cross-request history loop repair for long-horizon tool use (CPU only).

    python -m unittest serve.test_history_loop_guard -v

The live reasoning guard only sees one response.  A long agent turn also feeds the model its own past thinking and
tool-call/result pairs on every next request; with small quantized models that is enough to copy a loop indefinitely.
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import (ByteTokenizer, HIGH_EFFORT, MockEngine, Service, collapse_tool_loop_history,
                          prune_reasoning_history, prune_reasoning_loop, sanitize_history, serve,
                          tool_call_signature)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]


def bash_call(cid, command):
    return {"id": cid, "type": "function",
            "function": {"name": "bash", "arguments": {"command": command}}}


def tool_msg(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def toxic_history(repeats=3):
    msgs = [{"role": "user", "content": "Read /tmp/a.txt and /tmp/b.txt, then summarize them."}]
    for i in range(repeats):
        msgs.append({"role": "assistant",
                     "reasoning_content": "The user repeated the question. I need to read /tmp/a.txt.",
                     "content": "", "tool_calls": [bash_call(f"a{i}", "cat /tmp/a.txt")]})
        msgs.append(tool_msg(f"a{i}", "alpha\n[exit 0]"))
    msgs.append({"role": "assistant",
                 "reasoning_content": "The user repeated the question. I need to read /tmp/b.txt.",
                 "content": "", "tool_calls": [bash_call("b", "cat /tmp/b.txt")]})
    msgs.append(tool_msg("b", "beta\n[exit 0]"))
    return msgs


class ReasoningPrune(unittest.TestCase):
    def test_repeated_phrase_tail_is_cut_to_one_copy(self):
        loop = "Need maybe Agent support agent seven b. " * 700
        got = prune_reasoning_loop("Useful prefix. " + loop)
        self.assertLess(len(got), 200)
        self.assertTrue(got.startswith("Useful prefix. "))
        self.assertEqual(got.count("Need maybe Agent support agent seven b."), 1)

    def test_long_digit_period_is_cut(self):
        text = "Counting the digits of 9^104. " + "58747693387" * 3000
        got = prune_reasoning_loop(text)
        self.assertEqual(got, "Counting the digits of 9^104. 58747693387")

    def test_ordinary_text_is_untouched(self):
        text = " ".join(str(i) for i in range(4000))
        self.assertEqual(prune_reasoning_loop(text), text)
        # a normal trailing run of equal digits is not a loop
        self.assertEqual(prune_reasoning_loop("x " * 200 + "3999"), "x " * 200 + "3999")

    def test_history_prune_keeps_content_and_calls(self):
        msgs = [{"role": "assistant", "content": "answer", "reasoning_content": "A long repeated thought. " * 100,
                 "tool_calls": [bash_call("1", "ls")]}]
        out = prune_reasoning_history(msgs)
        self.assertEqual(out[0]["content"], "answer")
        self.assertEqual(out[0]["tool_calls"], msgs[0]["tool_calls"])
        self.assertLess(len(out[0]["reasoning_content"]), len(msgs[0]["reasoning_content"]))
        self.assertEqual(msgs[0]["reasoning_content"], "A long repeated thought. " * 100)   # input not mutated


class HistorySanitizer(unittest.TestCase):
    def test_duplicate_tool_cycles_are_detected_but_history_is_untouched(self):
        msgs = toxic_history(3)
        clean, info = sanitize_history(msgs)
        self.assertTrue(info["tool_loop_detected"])
        # Detection is READ-ONLY: history, tool calls and every reasoning block stay byte-for-byte intact.
        self.assertIs(clean, msgs)
        self.assertEqual(len(clean), len(msgs))
        self.assertEqual(info["collapsed_tool_cycles"], 0)
        self.assertEqual(info["pruned_reasoning"], 0)
        self.assertEqual(info["dropped_history_reasoning"], 0)
        self.assertEqual(sum(1 for m in clean if m["role"] == "assistant"), 4)
        self.assertTrue(all(m.get("reasoning_content") for m in clean if m["role"] == "assistant"))
        self.assertEqual(clean[1]["tool_calls"][0]["function"]["arguments"], {"command": "cat /tmp/a.txt"})
        self.assertEqual(clean[-2]["tool_calls"][0]["function"]["arguments"], {"command": "cat /tmp/b.txt"})
        self.assertIn(tool_call_signature("bash", {"command": "cat /tmp/a.txt"}),
                      info["executed_signatures"])

    def test_same_call_with_different_results_is_real_polling(self):
        msgs = [{"role": "user", "content": "wait until ready"},
                {"role": "assistant", "content": "", "tool_calls": [bash_call("1", "status")]},
                tool_msg("1", "pending"),
                {"role": "assistant", "content": "", "tool_calls": [bash_call("2", "status")]},
                tool_msg("2", "ready")]
        clean, info = sanitize_history(msgs)
        self.assertFalse(info["tool_loop_detected"])
        self.assertEqual(len(clean), 5)

    def test_same_call_with_different_arguments_is_not_collapsed(self):
        msgs = [{"role": "user", "content": "read both"},
                {"role": "assistant", "content": "", "tool_calls": [bash_call("1", "cat a")]},
                tool_msg("1", "same"),
                {"role": "assistant", "content": "", "tool_calls": [bash_call("2", "cat b")]},
                tool_msg("2", "same")]
        clean, info = sanitize_history(msgs)
        self.assertFalse(info["tool_loop_detected"])
        self.assertEqual(len(clean), 5)

    def test_tight_alternating_cycle_is_detected_without_rewriting_history(self):
        msgs = [{"role": "user", "content": "do the two steps"}]
        for i, (cmd, out) in enumerate([("step_a", "A"), ("step_b", "B"), ("step_a", "A"), ("step_b", "B")]):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [bash_call(str(i), cmd)]})
            msgs.append(tool_msg(str(i), out))
        clean, info = sanitize_history(msgs)
        self.assertTrue(info["tool_loop_detected"])
        self.assertEqual(info["collapsed_tool_cycles"], 0)
        self.assertIs(clean, msgs)
        self.assertEqual(len(clean), len(msgs))

    def test_legitimate_reloads_between_edits_are_not_collapsed(self):
        """Reload/wait/devtools return the same static text each time; separated by real edits and other calls
        they are normal debugging work, not a tool-call loop."""
        msgs = [{"role": "user", "content": "fix the page"}]
        work = [("edit", "cat > page.html", "written"),
                ("reload", "browser_nav", "already reloaded http://localhost/page"),
                ("wait", "browser_wait", "saw FPS"),
                ("console", "browser_devtools", "no errors"),
                ("edit", "fix line 10", "patched"),
                ("reload", "browser_nav", "already reloaded http://localhost/page"),
                ("wait", "browser_wait", "saw FPS"),
                ("screenshot", "browser_screenshot", "screenshot 20KB")]
        for i, (_, cmd, out) in enumerate(work):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [bash_call(str(i), cmd)]})
            msgs.append(tool_msg(str(i), out))
        clean, info = sanitize_history(msgs)
        self.assertFalse(info["tool_loop_detected"])
        self.assertEqual(len(clean), len(msgs))

    def test_earlier_user_turns_are_left_alone(self):
        msgs = [{"role": "user", "content": "first task"},
                {"role": "assistant", "content": "", "tool_calls": [bash_call("1", "cat a")]},
                tool_msg("1", "A"),
                {"role": "user", "content": "run it again"},
                {"role": "assistant", "content": "", "tool_calls": [bash_call("2", "cat a")]},
                tool_msg("2", "A")]
        clean, info = sanitize_history(msgs)
        self.assertFalse(info["tool_loop_detected"])
        self.assertEqual(len(clean), 6)

    def test_repeated_reasoning_head_does_not_modify_or_flag_history(self):
        msgs = [{"role": "user", "content": "check both"},
                {"role": "assistant", "reasoning_content": "The user repeated the question. I need a.",
                 "content": "", "tool_calls": [bash_call("1", "cat a")]},
                tool_msg("1", "A"),
                {"role": "assistant", "reasoning_content": "The user repeated the question. I need b.",
                 "content": "", "tool_calls": [bash_call("2", "cat b")]},
                tool_msg("2", "B")]
        clean, info = sanitize_history(msgs)
        # A shared first sentence is normal in multi-step work; it must not be treated as a loop or touch thinking.
        self.assertFalse(info["loop_detected"])
        self.assertFalse(info["tool_loop_detected"])
        self.assertIs(clean, msgs)
        self.assertEqual(clean[1]["reasoning_content"], msgs[1]["reasoning_content"])
        self.assertEqual(clean[3]["reasoning_content"], msgs[3]["reasoning_content"])


class ResponseToolGuard(unittest.TestCase):
    def service(self, scripts):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, scripts, max_context=100000)
        svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      model_name="qwen4-test")
        svc.answer_room = False
        svc.tool_loop_guard = True
        return svc

    def chat_run(self, svc, msgs, max_new=2000):
        ids, thinking, limit = svc.prepare(msgs, TOOLS, {}, max_new)
        return list(svc.run(ids, thinking, TOOLS, limit, {}, threading.Event()))

    def test_tool_loop_guard_defaults_off(self):
        tok = ByteTokenizer()
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/a.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        svc = self.service(["Need to read again.</think>\n\n" + call, "unused"])
        svc.tool_loop_guard = False
        events = self.chat_run(svc, toxic_history(3))
        calls = [x for kind, x in events if kind == "event" and x.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(svc.engine.turns, 1)

    def test_duplicate_call_is_not_sent_and_one_guard_retry_answers(self):
        tok = ByteTokenizer()
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/a.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        first = "Need to read again.</think>\n\n" + call
        answer = "I have both files.</think>\n\nFinal answer: alpha and beta."
        svc = self.service([first, answer])
        events = self.chat_run(svc, toxic_history(3))
        calls = [x for kind, x in events if kind == "event" and x.kind == "tool_call"]
        content = "".join(x.text or "" for kind, x in events if kind == "event" and x.kind == "content")
        self.assertEqual(calls, [])                # the repeated cat /tmp/a.txt never reaches the client
        self.assertEqual(content, "Final answer: alpha and beta.")
        self.assertEqual(svc.engine.turns, 2)      # one duplicate pass + one corrected pass
        self.assertIn("Tool-loop guard", tok.decode(svc.engine.last_prompt))
        self.assertEqual(events[-1][1]["finish"], "stop")

    def test_a_different_call_is_still_allowed(self):
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/c.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        first = "Read the remaining file.</think>\n\n" + call
        svc = self.service([first, "unused"])
        events = self.chat_run(svc, toxic_history(3))
        calls = [x for kind, x in events if kind == "event" and x.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"command": "cat /tmp/c.txt"})
        self.assertEqual(svc.engine.turns, 1)

    def test_duplicate_in_reasoning_is_also_suppressed_at_finish(self):
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/a.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        first = "Need to read again.\n" + call          # emitted by parser.finish(), not while streaming
        answer = "Already have it.</think>\n\nDone: alpha and beta."
        svc = self.service([first, answer])
        events = self.chat_run(svc, toxic_history(3))
        calls = [x for kind, x in events if kind == "event" and x.kind == "tool_call"]
        content = "".join(x.text or "" for kind, x in events if kind == "event" and x.kind == "content")
        self.assertEqual(calls, [])
        self.assertEqual(content, "Done: alpha and beta.")
        self.assertEqual(svc.engine.turns, 2)


class SamplingRestore(unittest.TestCase):
    """A recovery pass may raise temperature/presence penalty for thinking, but the answer pass must get the request's
    own sampler back."""

    class Engine(MockEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sampling_calls = []

        def generate(self, ids, max_new, sampling, cancel, **kwargs):
            self.sampling_calls.append(sampling)
            yield from super().generate(ids, max_new, sampling, cancel, **kwargs)

    def test_close_retry_after_recovery_restores_the_request_sampler(self):
        tok = ByteTokenizer()
        loop = "Need maybe Agent support agent seven b. " * 700
        engine = self.Engine(tok, [loop, "Still thinking.", "The answer is 4."], max_context=100000)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = False
        svc.reasoning_loop_recovery = True
        svc.reasoning_close_retry = True
        ids = tok.encode("<|im_start|>system\n" + HIGH_EFFORT + "<|im_end|>\n<|im_start|>user\nTask<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n", parse_special=True)
        request = {"temperature": 0.2, "presence_penalty": 0, "top_p": 0.95, "top_k": 64, "seed": 2}
        events = list(svc.run(ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)
        self.assertEqual(len(engine.sampling_calls), 3)
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertGreaterEqual(engine.sampling_calls[1]["temperature"], 1.0)
        self.assertGreaterEqual(engine.sampling_calls[1]["presence_penalty"], 1.5)
        self.assertEqual(engine.sampling_calls[2], request)   # restored for the answer after close_retry
        self.assertIs(engine.sampling_calls[2], request)

    def test_budget_wrap_after_recovery_restores_the_request_sampler(self):
        tok = ByteTokenizer()
        loop = "Need maybe Agent support agent seven b. " * 700
        engine = self.Engine(tok, [loop, loop, "The answer is 4."], max_context=100000)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = False
        svc.reasoning_loop_recovery = True
        ids = tok.encode("<|im_start|>system\n" + HIGH_EFFORT + "<|im_end|>\n<|im_start|>user\nTask<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n", parse_special=True)
        request = {"temperature": 0.2, "presence_penalty": 0, "top_p": 0.95, "top_k": 64, "seed": 2,
                   "reasoning_budget_tokens": 2100}
        events = list(svc.run(ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(events[-1][1]["reasoning_recoveries"], 1)
        self.assertEqual(len(engine.sampling_calls), 3)
        self.assertGreaterEqual(engine.sampling_calls[1]["temperature"], 1.0)
        self.assertIs(engine.sampling_calls[2], request)


class ResponseToolGuardHTTP(unittest.TestCase):
    """The guard works through the OpenAI HTTP path, where a non-streamed tool call is emitted whole."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.httpd = None

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()

    def openai_history(self, msgs):
        out = []
        for m in msgs:
            nm = {k: v for k, v in m.items() if k != "tool_calls"}
            if m.get("tool_calls"):
                nm["tool_calls"] = [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["function"]["name"],
                                  "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                    for c in m["tool_calls"]]
            out.append(nm)
        return out

    def post(self, scripts):
        engine = MockEngine(self.tok, scripts, max_context=100000)
        svc = Service(engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-test")
        svc.answer_room = False
        svc.tool_loop_guard = True
        self.httpd = serve(svc, port=0)
        body = {"model": "m", "messages": self.openai_history(toxic_history(3)),
                "tools": [{"type": "function", "function": t} for t in TOOLS],
                "max_tokens": 1000, "temperature": 0.2, "stream": False}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode()), engine

    def test_duplicate_call_retry_returns_plain_answer(self):
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/a.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        first = "Again.</think>\n\n" + call
        answer = "Have both.</think>\n\nHTTP final answer."
        body, engine = self.post([first, answer])
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertFalse(choice["message"].get("tool_calls"))
        self.assertEqual(choice["message"]["content"], "HTTP final answer.")
        self.assertEqual(engine.turns, 2)

    def test_a_new_call_reaches_the_client_whole_in_guard_mode(self):
        call = ("<tool_call>\n<function=bash>\n<parameter=command>\ncat /tmp/c.txt\n</parameter>\n"
                "</function>\n</tool_call>")
        first = "One more file.</think>\n\n" + call
        body, engine = self.post([first, "unused"])
        choice = body["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "bash")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "cat /tmp/c.txt"})
        self.assertEqual(engine.turns, 1)


if __name__ == "__main__":
    unittest.main()
