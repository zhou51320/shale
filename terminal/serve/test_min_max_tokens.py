"""Unit tests for Service.min_max_tokens bypass on explicit small caps (<= 2048).

Ensures short probes and auto-compaction summary requests (e.g. DeepSeek Harness compaction-basic
sending max_tokens=2048) are NOT forcibly raised to min_max_tokens, while 4K/8K client defaults
(> 2048) are still raised up to min(min_max_tokens, room).

    python -m unittest serve.test_min_max_tokens -v
"""
import http.client
import json
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


class MinMaxTokensFloor(unittest.TestCase):
    def _make_server(self, max_context=131072, min_max_tokens=32768):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=max_context)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = False
        svc.min_max_tokens = min_max_tokens
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return engine, svc, port

    def _post_capture_max_new(self, engine, port, path, key, limit):
        captured = []
        orig = engine.generate

        def spy(ids, max_new, sampling, cancel, embeddings=None, **kw):
            captured.append(max_new)
            return orig(ids, max_new, sampling, cancel, embeddings=embeddings, **kw)

        body = {"input": "hi"} if path == "/v1/responses" else {"messages": [{"role": "user", "content": "hi"}]}
        if limit is not None:
            body[key] = limit
        with mock.patch.object(engine, "generate", side_effect=spy):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            try:
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                raw = r.read()
                self.assertEqual(r.status, 200, raw[:300])
            finally:
                c.close()
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_small_caps_and_compaction_2048_are_not_raised_across_routes(self):
        engine, _svc, port = self._make_server(max_context=131072, min_max_tokens=32768)
        routes = (
            ("/v1/chat/completions", "max_tokens"),
            ("/v1/chat/completions", "max_completion_tokens"),
            ("/v1/messages", "max_tokens"),
            ("/v1/responses", "max_output_tokens"),
        )
        for path, key in routes:
            for cap in (64, 256, 512, 1024, 2048):
                with self.subTest(path=path, key=key, cap=cap):
                    got = self._post_capture_max_new(engine, port, path, key, cap)
                    self.assertEqual(got, cap)

    def test_4k_and_8k_defaults_above_2048_are_raised_to_floor(self):
        engine, _svc, port = self._make_server(max_context=131072, min_max_tokens=32768)
        for path, key in (("/v1/chat/completions", "max_tokens"), ("/v1/messages", "max_tokens")):
            for cap in (2049, 4096, 8192):
                with self.subTest(path=path, cap=cap):
                    got = self._post_capture_max_new(engine, port, path, key, cap)
                    self.assertEqual(got, 32768)

    def test_already_above_floor_and_room_clamping(self):
        engine, _svc, port = self._make_server(max_context=131072, min_max_tokens=32768)
        self.assertEqual(
            self._post_capture_max_new(engine, port, "/v1/chat/completions", "max_tokens", 49152),
            49152,
        )
        engine2, _svc2, port2 = self._make_server(max_context=16384, min_max_tokens=32768)
        got = self._post_capture_max_new(engine2, port2, "/v1/chat/completions", "max_tokens", 4096)
        self.assertGreater(got, 4096)
        self.assertLess(got, 16384)

    def test_disabled_floor_leaves_4096_untouched(self):
        engine, _svc, port = self._make_server(max_context=131072, min_max_tokens=0)
        self.assertEqual(
            self._post_capture_max_new(engine, port, "/v1/chat/completions", "max_tokens", 4096),
            4096,
        )


if __name__ == "__main__":
    unittest.main()
