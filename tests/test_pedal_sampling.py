"""Exercise the options the actual server sends to the decoder, without a GPU."""
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import server


class Recorder(server.MockEngine):
    def generate(self, ids, max_new, sampling, cancel, *args, **kwargs):
        self.options = dict(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, *args, **kwargs)


class SamplingTest(unittest.TestCase):
    def setUp(self):
        tokenizer = server.ByteTokenizer()
        self.engine = Recorder(tokenizer, "ok")
        self.service = server.Service(
            self.engine, tokenizer, server.ChatTemplate(ROOT / "serve/chat_template.jinja")
        )
        self.service.model_arch = "qwen4exp"
        self.service.shared = {"reasoning_budget_tokens": 32768}

    def capture(self, request, thinking=False):
        original = dict(request)
        events = list(self.service._run(
            [100, 101], thinking, None, 256, request, threading.Event()
        ))
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(original, request)
        return server.StrataEngine.sampling_keys(self.engine.options).split()

    def test_unmodified_greedy_warmup(self):
        keys = self.capture(dict(temperature=0.0, seed=42, strata_checkpoint=False,
                                 reasoning_budget_tokens=0))
        self.assertEqual(keys, ["top_p=0.8", "top_k=20", "seed=42", "ckpt=0"])

    def test_greedy_overrides_only_request_penalties_survive(self):
        self.service.sampling_defaults = {"repetition_penalty": 1.1, "penalty_last_n": 96}
        self.service.shared["frequency_penalty"] = 0.35
        keys = self.capture(dict(temperature=0, presence_penalty=0.9,
                                 frequency_penalty=None))
        self.assertIn("penalty_present=0.9", keys)
        self.assertIn("penalty_last_n=64", keys)
        self.assertFalse(any(k.startswith(("penalty_repeat=", "penalty_freq=")) for k in keys))
        self.assertEqual(self.service.sampling_defaults["penalty_last_n"], 96)
        self.assertEqual(self.service.shared["frequency_penalty"], 0.35)

    def test_explicit_window_and_penalties(self):
        keys = self.capture(dict(temperature=0.0, repetition_penalty=1.08,
                                 frequency_penalty=0.4, presence_penalty=0,
                                 penalty_last_n=22))
        self.assertIn("penalty_repeat=1.08", keys)
        self.assertIn("penalty_freq=0.4", keys)
        self.assertIn("penalty_last_n=22", keys)
        self.assertFalse(any(k.startswith("penalty_present=") for k in keys))

    def test_high_sampling_and_defaults(self):
        keys = self.capture(dict(temperature=1.0, seed=10401, strata_checkpoint=False),
                            thinking=True)
        self.assertEqual(keys, ["temperature=1.0", "top_p=0.95", "top_k=20", "seed=10401", "ckpt=0"])
        for request in ({}, {"temperature": None}, {"temperature": 0.35}):
            with self.subTest(request=request):
                self.assertIn("penalty_present=1.5", self.capture(request))

    def test_no_leak_between_requests(self):
        self.assertNotIn("penalty_present=1.5", self.capture({"temperature": 0}))
        self.assertIn("penalty_present=1.5", self.capture({"temperature": 0.7}))


if __name__ == "__main__":
    unittest.main()
