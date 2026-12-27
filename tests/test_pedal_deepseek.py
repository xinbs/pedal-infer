"""Synthetic 1214 tests. No weights, device or live service required."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_deepseek as bench
import pedal_deepseek as ds


class DeepSeekTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = ds.profile(self.root, self.root, self.root / "engine", self.root,
                              self.root, 12345, "packed", 12)

    def test_files(self):
        self.assertEqual(len(ds.FILES), 8)
        self.assertEqual(sum("of-00005" in n for n in ds.FILES), 5)
        body = b"GGUFtest"
        with patch.object(ds, "FILES", {name: (len(body), hashlib.sha256(body).hexdigest())
                                        for name in ds.FILES}):
            for name in ds.FILES:
                (self.root / name).write_bytes(body)
            ds.validate_files(self.root, True)
            for data in (b"GGUF", b"GGUFdiff", b"BAD!test", None):
                path = self.root / ds.ENGRAM
                path.unlink() if data is None else path.write_bytes(data)
                with self.assertRaises(ValueError):
                    ds.validate_files(self.root, True)

    def test_configuration(self):
        bench.validate_profile(self.cfg)
        self.assertNotIn("--suffix-lookahead", self.cfg["args"])
        trial = ds.profile(self.root, self.root, self.root, self.root, self.root,
                           18614, "packed", 12, 0, no_suffix=True)
        self.assertEqual(trial["args"][-2:], ["--suffix-lookahead", "off"])
        self.assertNotIn("--prefill-chunk", trial["args"])
        small = ds.profile(self.root, self.root, self.root, self.root, self.root,
                           18614, "packed", 12, 0, no_suffix=True, prefill_chunk=1024)
        self.assertEqual(small["args"], trial["args"] + ["--prefill-chunk", "1024"])
        bench.validate_profile(small)
        args = self.cfg["args"]
        self.assertEqual(args[args.index("--ssd-cache") + 1], "0")
        self.assertEqual(args[args.index("--mmap-experts") + 1], "off")
        for key, value in [("--experts", "5"), ("--engram", "old.gguf"), ("--max-context", "8192")]:
            invalid = args.copy()
            invalid[invalid.index(key) + 1] = value
            with self.assertRaises(ValueError):
                bench.validate_profile(dict(self.cfg, args=invalid))
        with self.assertRaises(ValueError):
            bench.validate_profile(dict(self.cfg, args=args + ["--experts", "6"]))
        with self.assertRaises(ValueError):
            bench.validate_profile(dict(self.cfg, model_name="other"))

    def test_live_log(self):
        client = Mock()
        client.get.return_value.json.return_value = dict(loaded=True, model=ds.MODEL, max_context=131072)
        log = Path(self.cfg["log"])
        start = "test engine started: " + self.cfg["exe"] + " " + " ".join(self.cfg["args"]) + "\n"
        log.write_text(start + "ds4: experts per word: 6 (full quality)\n", encoding="utf-8")
        launch = bench.suite.launch_info(self.cfg)
        bench.validate_launch(client, "", self.cfg, launch)
        with log.open("a", encoding="utf-8") as f:
            f.write(start + "ds4: experts per word: 5 (faster mode)\n")
        with self.assertRaises(ValueError):
            bench.validate_launch(client, "", self.cfg, launch)

    def test_decode_counters(self):
        rows = [dict(predicted_n=10, draft_n=4, draft_n_accepted=2)]
        log = ("pedal decode: generated=10 fed=11 experts=2640 cpu=1320 streamed=0 "
               "swaps=1 skipped=0 offered=4 accepted=2 "
               "worker_ms=100.0 route_ms=0.0 head_ms=2.0 engram_ms=1.0")
        self.assertEqual(bench.account(rows, log)["cpu_fraction"], 0.5)
        for invalid in ("", log.replace("2640", "2200"), log.replace("skipped=0", "skipped=1"),
                        log.replace("accepted=2", "accepted=3")):
            with self.assertRaises(ValueError):
                bench.account(rows, invalid)

    def test_hybrid_accounting(self):
        log = ("pedal hybrid: verify 1406 MiB\n"
               "pedal hybrid stats: layers=40 gu=2 down=1 checked=9728 upload_mib=24\n"
               "pedal decode: generated=2 fed=1 experts=240 cpu=240 streamed=0 "
               "swaps=0 skipped=0 offered=0 accepted=0 "
               "worker_ms=40.0 route_ms=0.0 head_ms=5.0 engram_ms=0.1")
        rows = [dict(predicted_n=2, draft_n=0, draft_n_accepted=0, hybrid="verify")]
        summary = bench.account(rows, log)
        self.assertEqual(bench.hybrid_stats(log.replace("\n", "\r\n"), "verify"),
                         bench.hybrid_stats(log, "verify"))
        self.assertNotIn("cpu_fraction", summary)
        self.assertEqual(summary["hybrid_cumulative"]["checked"], 9728)
        self.assertEqual(summary["cpu_lane_fraction"], 1)
        cfg = dict(pedal_hybrid="verify", pedal_hybrid_slots=8, pedal_hybrid_all=True)
        self.assertEqual(ds.hybrid_env({})["PEDAL_DS_HYBRID_ALL"], "0")
        cache = "pedal cache: slots=8 extended=1\r\n"
        self.assertEqual(bench.hybrid_stats(cache + log, "verify", cfg)["checked"], 9728)
        loan = dict(cfg, pedal_hybrid_loan=True)
        self.assertEqual(ds.hybrid_env(loan)["PEDAL_DS_HYBRID_LOAN"], "1")
        self.assertEqual(ds.hybrid_env({})["PEDAL_DS_HYBRID_LOAN"], "0")
        record = f"pedal loan: workspace={256 << 20} used={250 << 20} private={1156 << 20}\r\n"
        self.assertEqual(bench.hybrid_stats(record + cache + log, "verify", loan)["checked"], 9728)
        for header in ("", record * 2, record.replace(str(250 << 20), "0"),
                       record.replace(str(256 << 20), "1"), record.replace(str(1156 << 20), "1")):
            with self.assertRaisesRegex(ValueError, "workspace"):
                bench.hybrid_stats(header + cache + log, "verify", loan)
        with self.assertRaisesRegex(ValueError, "workspace"):
            bench.hybrid_stats(record + cache + log, "verify", cfg)
        for bad in ("", cache.replace("8", "7"), cache.replace("=1", "=0")):
            with self.assertRaisesRegex(ValueError, "cache configuration"):
                bench.hybrid_stats(bad + log, "verify", cfg)
        with self.assertRaisesRegex(ValueError, "VRAM"):
            bench.hybrid_stats("pedal hybrid: insufficient headroom, staying on CPU", "overlap")
        full = log.replace("gu=2", "gu=240").replace("checked=9728", "checked=558080")
        self.assertEqual(bench.hybrid_stats(full, "verify")["gate_up"], 240)
        with self.assertRaises(ValueError):
            bench.hybrid_stats(full.replace("gu=240", "gu=241").replace("558080", "560384"), "verify")
        for bad in ("", log.replace("verify", "check"), log.replace("9728", "0"),
                    log.replace("down=1", "down=0"), log + "\npedal hybrid failed"):
            with self.assertRaises(ValueError):
                bench.hybrid_stats(bad, "verify")

    def test_hybrid_timing(self):
        log = ("pedal hybrid: overlap 100 MiB\r\n"
               "pedal hybrid stats: layers=4 gu=6 down=4 checked=0 upload_mib=2\r\n"
               "pedal upload: host_ms=12 copy_ms=10 dependency_ms=0.02\r\n"
               "pedal phase 0 0 2 3 4 0.1 1\r\n"
               "pedal phase 0 1 2 2 5 0.2 1\r\n"
               "pedal phase 2 0 2 3 8 0.1 1\r\n"
               "pedal phase 2 1 2 2 9 0.2 1\r\n")
        result = bench.hybrid_timing(log)
        self.assertEqual(result["positions"], 2)
        self.assertEqual(result["participating_layers"], [0, 2])
        self.assertEqual(result["per_position"]["gate_up"]["cpu_ms"], 6)
        self.assertEqual(result["per_position"]["down"]["hits"], 2)
        self.assertEqual(result["upload_per_position"]["dependency_ms"], 0.01)
        for old, new in (("gu=6", "gu=7"), ("host_ms=12", "host_ms=nan"),
                         ("phase 2 1", "phase 0 1"), ("phase 2 1 2", "phase 2 1 3"),
                         ("9 0.2", "-9 0.2"), ("phase 2 1", "missing")):
            with self.assertRaises(ValueError):
                bench.hybrid_timing(log.replace(old, new))

    def test_layer_trace(self):
        lines = [f"pedal trace {kind} {layer} {n} 19 41 1 2 3 4 5 15"
                 for n in (64, 128) for kind in ("gpu", "cpu") for layer in range(40)]
        report = bench.layers("\n".join(lines))
        self.assertEqual(report["windows"], 128)
        self.assertEqual(report["totals_ms"]["wait_cpu"], 40 * 5 / 64)
        self.assertEqual(report["layers"][39]["cpu_total"], 15 / 64)
        for invalid in (lines[:-1], lines[1:], lines + lines[:1], [],
                        lines[:-1] + [lines[-1].replace("5 15", "5 14")]):
            with self.assertRaises(ValueError):
                bench.layers("\n".join(invalid))

    def test_route_holdout(self):
        def sample(ids):
            layers = [f"pedal route {i} 1048576 {ids}" for i in range(40)]
            return "\n".join(layers + ["pedal decode: generated=2 fed=1 offered=0 "
                                        "experts=240 cpu=240 swaps=0 streamed=0 skipped=0"])
        a = sample("0 1 2 3 4 5")
        b = sample("6 7 8 9 10 11")
        log = "\n".join([b, a, b])
        r = bench.coverage(log, 1, [120])["budgets"][0]
        self.assertEqual((r["slots"], r["hits"], r["static_upper"]), (120, 0, 0.5))
        repeat = bench.coverage(log + "\n" + a, 1, [120], 1)
        self.assertEqual(repeat["budgets"][0], r)
        self.assertEqual(repeat["validation"], 240)
        with self.assertRaises(ValueError):
            bench.coverage(log, 1, [120], 2)
        prompt = a.split("pedal decode:")[0]
        self.assertEqual(bench.coverage(log.replace(b, prompt + b), 1, [120]), repeat)
        for bad in (log.replace("2 3", "3 3"), log.replace("fed=1", "fed=2"),
                    prompt + prompt + log, log.replace("cpu=", "unknown="),
                    log.replace("route 1 ", "route 2 "), log.replace("offered=0", "offered=2"), a):
            with self.assertRaises(ValueError):
                bench.coverage(bad, 1, [120])

    def test_rolling_cache_uses_past_only(self):
        sizes = {i: 2**20 for i in range(40)}
        position = [(i, list(range(6))) for i in range(40)]
        other = [(i, list(range(6, 12))) for i in range(40)]
        result = bench.rolling_coverage([position * 2 + other, position], sizes, [1] * 40, 120, 1)
        self.assertEqual(result["positions"], 4)
        self.assertEqual(result["hit_rate"], 0.125)
        self.assertEqual(result["replaced_mib_per_position"], 30)
        self.assertEqual(result["estimated_cpu_ms_before_overhead"], 30)

    def test_round_gate(self):
        groups = [[dict(model=ds.MODEL, experts=6, run=i, task=task, high=high, predicted_n=15,
                        digest={"answer": "sample"}, fixed=True, prompt_n=10, cache_n=0,
                        draft_n=0, draft_n_accepted=0,
                        predicted_ms=1000, answer_chars=1, reason_chars=int(high), ttft=1,
                        score={"sql": "3/3", "json": "5/5"}.get(task), finish="stop",
                        settings_id="settings", launch_id=str(j))
                   for i in (1, 2) for task, _, high, _ in bench.suite.TASKS[1:]] for j in range(3)]
        self.assertTrue(bench.stability(groups)["all_rounds_at_least_15"])
        self.assertFalse(bench.stability(groups)["all_rounds_at_least_20"])
        self.assertEqual(bench.compare(*groups[:2])["matched_gain_pct"], 0)
        with patch.dict(groups[1][0], draft_n=1):
            self.assertIsNone(bench.compare(*groups[:2])["matched_gain_pct"])
            self.assertEqual(bench.compare(*groups[:2])["draft_only"], ["1/zh"])
            with patch.dict(groups[1][0], digest={"answer": "changed"}):
                self.assertFalse(bench.compare(*groups[:2])["draft_only"])
        with patch.dict(groups[1][0], digest={"answer": "changed"}):
            self.assertEqual(bench.compare(*groups[:2])["mismatches"], ["1/zh"])
        groups[-1][-1]["predicted_ms"] += 1
        self.assertFalse(bench.stability(groups)["all_rounds_at_least_15"])
        with self.assertRaises(ValueError):
            bench.stability([groups[0]] * 3)
        for key, value in (("finish", "length"), ("score", "0/5"), ("experts", 5)):
            with patch.dict(groups[-1][-1], {key: value}), self.assertRaises(ValueError):
                bench.stability(groups)
        groups[-1].pop()
        with self.assertRaises(ValueError):
            bench.stability(groups)


if __name__ == "__main__":
    unittest.main()
