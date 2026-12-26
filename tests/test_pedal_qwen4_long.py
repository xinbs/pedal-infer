import json
import unittest
from unittest.mock import patch

from tools import bench_qwen4_long as long


class LongTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(model=long.MODEL, provider="pedal-qwen4", reasoningEffort="xhigh", maxTokens=32768)
        self.events = [
            dict(type="system/message", data=dict(message=dict(
                role="system", content=[dict(type="text", text="a"), dict(type="text", text="b")]))),
            dict(type="user/message", data=dict(role="user", content=[dict(type="text", text="hi")])),
            dict(type="request/header", data=dict(header=dict(config=self.cfg, tools=[
                dict(name="example", parameters={"type": "object"})]))),
            dict(type="request/context", data=dict(provider="pedal-qwen4", model=long.MODEL)),
            dict(type="assistant/message", data=dict(usage=dict(inputTokens=123))),
            dict(type="tool/call", data=dict(arguments="not for replay")),
        ]

    def test_text_only(self):
        req, n = long.first_turn(self.events)
        self.assertEqual(n, 123)
        self.assertEqual(req["messages"][0]["content"], "a\n\nb")
        self.assertNotIn("not for replay", str(req))
        self.assertNotIn("temperature", req)
        self.assertEqual(req["tools"][0]["function"]["name"], "example")

    def test_refuse_other_profiles(self):
        for key, bad in (("model", "qwen3.8"), ("provider", "strata-local"), ("reasoningEffort", "low"),
                         ("temperature", 0), ("maxTokens", 2048)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                old = self.cfg.copy()
                try:
                    self.cfg[key] = bad
                    long.first_turn(self.events)
                finally:
                    self.cfg.clear()
                    self.cfg.update(old)
        self.events[1]["data"]["content"][0]["type"] = "image"
        with self.assertRaises(ValueError):
            long.first_turn(self.events)

    @staticmethod
    def stream(args, drafts=4):
        def line(**kwargs):
            return b"data: " + json.dumps(kwargs).encode()
        yield line(choices=[dict(index=0, delta=dict(reasoning_content="private"))])
        for part in args:
            yield line(choices=[dict(index=0, delta=dict(tool_calls=[dict(
                index=0, function=dict(arguments=part))]))])
        yield line(choices=[dict(index=0, finish_reason="tool_calls")],
                   usage=dict(completion_tokens=12),
                   timings=dict(cache_n=0, prompt_n=123, prompt_ms=20, predicted_n=12, predicted_ms=75,
                                predicted_per_second=146.7, draft_n=drafts, draft_n_accepted=3))
        yield b"data: [DONE]"

    def test_hashed_metrics_and_chunking(self):
        a = long.capture(self.stream(["sensitive"]))
        b = long.capture(self.stream(["sens", "itive"]))
        self.assertEqual(a, b)
        self.assertNotIn("private", str(a))
        self.assertNotIn("sensitive", str(a))
        self.assertEqual(a["tps"], 146.7)
        self.assertEqual(a["acceptance"], 0.75)
        c = long.capture(self.stream(["changed"]))
        self.assertNotEqual(a["calls_hash"], c["calls_hash"])

    def test_invalid_stream(self):
        with self.assertRaises(ValueError):
            long.capture(self.stream([], drafts=1))
        with self.assertRaises(ValueError):
            long.capture(list(self.stream([]))[:-1])
        with self.assertRaises(ValueError):
            long.capture([b'data: {"error": "failed"}'])

    def test_compare_requires_passing_and_identical_checks(self):
        cases = long.qwen4_quality.CASES
        answers = [dict(reasoning="private", answer=json.dumps(expected), finish_reason="stop")
                   for _, _, expected in cases]
        with patch.object(long.bench_qwen4, "request", side_effect=answers):
            qa = long.quality(None, 18740)
        self.assertNotIn("private", json.dumps(qa))
        self.assertTrue(long.quality_passed(qa))
        row = dict(long.capture(self.stream(["x"])), seed=42, input_hash="abc",
                   request_hash="def", input_n=123, limit=32768)
        baseline = dict(row, quality=qa)
        self.assertEqual(long.compare(baseline, baseline)["mismatches"], [])
        self.assertIsNone(long.compare(baseline, row)["matched_speedup_pct"])
        changed = json.loads(json.dumps(baseline))
        changed["quality"]["outputs"][0]["thought"] = "different"
        self.assertEqual(long.compare(baseline, changed)["mismatches"], ["quality_outputs"])
        failed = dict(row, quality=dict(qa, scores=dict(qa["scores"], python=False)))
        self.assertEqual(long.compare(failed, failed)["mismatches"], ["quality_scores"])
        self.assertFalse(long.quality_passed(dict(qa, outputs=[])))

    def test_compare_requires_same_work(self):
        row = dict(long.capture(self.stream(["x"])), seed=42, input_hash="abc",
                   request_hash="def", input_n=123, limit=8192)
        self.assertEqual(long.compare(row, dict(row, predicted_ms=60))["matched_speedup_pct"], 25)
        for key in ("thought_hash", "answer_hash", "calls_hash", "finish", "predicted_n"):
            result = long.compare(row, dict(row, **{key: "different"}))
            self.assertEqual(result["mismatches"], [key])
            self.assertIsNone(result["matched_speedup_pct"])
        for key in ("request_hash", "seed", "limit", "input_hash"):
            with self.assertRaises(ValueError):
                long.compare(row, dict(row, **{key: None}))
