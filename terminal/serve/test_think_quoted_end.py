"""A literal `</think>` quoted inside the reasoning (inline code, a backtick pair, or a closed code fence) must not end
the thinking, including for compact_think templates (Qwen4) whose answer follows the real end tag on the same line.
Before the fix `quotes_end` was disabled for compact_think, so the first `</think>` ended the turn and the rest of the
reasoning leaked into the answer.

    cd terminal && python -m unittest serve.test_think_quoted_end
"""
import unittest

from serve.frontend import OutputParser

TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]


def run(text, compact_think, piece=1):
    p = OutputParser(thinking=True, tools=TOOLS, compact_think=compact_think)
    evs = []
    for i in range(0, len(text), piece):
        evs += p.feed(text[i:i + piece])
    evs += p.finish("stop")
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    content = "".join(e.text for e in evs if e.kind == "content")
    return reasoning, content.strip()


class QuotedThinkEnd(unittest.TestCase):
    CASES = [
        ("normal end", "正常思考，没有标记。</think>答案是X。", "答案是X。"),
        ("inline code `<think>R</think>C`",
         "格式是 `<think>R</think>C` 这样，注意反引号。继续推理。</think>最终答案。", "最终答案。"),
        ("single backtick pair `</think>`",
         "解析器切在 `<think>` 和 `</think>` 处。更多推理。</think>答案。", "答案。"),
        ("closed fence glued to the tag ```</think>```python",
         "草案：\n```python\nx=1\n```</think>```python\ny=2\n```\n答案代码。", "```python\ny=2\n```\n答案代码。"),
        ("closed fence then a real end", "推理：\n```python\nz=3\n```\n完事了。</think>答案A。", "答案A。"),
        ("compact answer: \"Paris.\"</think>Paris", '我说的是 "Paris."</think>Paris', "Paris"),
        ("compact answer after code `code`</think>结果", "用了 `code` 就好。</think>结果", "结果"),
    ]

    def test_compact_think(self):
        for name, raw, expected in self.CASES:
            for piece in (1, 5, 100000):
                with self.subTest(case=name, piece=piece):
                    reasoning, content = run(raw, compact_think=True, piece=piece)
                    self.assertEqual(content, expected)
                    self.assertTrue(reasoning.strip())

    def test_non_compact_think(self):
        for name, raw, expected in self.CASES:
            for piece in (1, 5, 100000):
                with self.subTest(case=name, piece=piece):
                    reasoning, content = run(raw, compact_think=False, piece=piece)
                    self.assertEqual(content, expected)
                    self.assertTrue(reasoning.strip())


if __name__ == "__main__":
    unittest.main()
