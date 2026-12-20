"""Profile checks use placeholders and never start the engine."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test input"
        (self.path / "pack/tokenizer").mkdir(parents=True)
        (self.path / "mtp").mkdir()
        for file in ("engine.exe", "native.gguf", "ple.gguf", "profile.bin",
                     "pack/dense.bin", "pack/index.txt", "pack/native_experts.txt",
                     "mtp/dense.txt", "mtp/dense.bin", "mtp/experts.bin", "mtp/draft_vocab.bin"):
            (self.path / file).touch()
        self.out = self.path / "tmp/run.json"

    def generate(self, *options, expect=0):
        cmd = [sys.executable, "-B", ROOT / "tools/pedal_profile.py",
               "--exe", "engine.exe", "--pack", "pack", "--native", "native.gguf",
               "--ple-gguf", "ple.gguf", "--mtp", "mtp", "--profile", "profile.bin",
               "--out", self.out, *options]
        result = subprocess.run(cmd, cwd=self.path, capture_output=True)
        self.assertEqual(result.returncode, expect, result.stderr)

    def test_default(self):
        self.generate()
        cfg = json.loads(self.out.read_bytes())
        self.assertEqual((cfg["host"], cfg["port"]), ("127.0.0.1", 18080))
        self.assertTrue(cfg["mtp"])
        self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "4")
        self.assertEqual(cfg["env"]["STRATA_IQ3_REUSE_SLOTS"], "6")
        self.assertEqual(cfg["env"]["STRATA_ROUTE_TAIL_SKIP"], "0")
        self.assertEqual(cfg["env"]["STRATA_ROUTE_PRIOR"], "0")
        self.assertNotIn("IQ3_TEST_IDS", cfg["env"])
        self.assertEqual(Path(cfg["tokenizer"]), self.path / "pack/tokenizer")

    def test_no_reuse_and_custom_cores(self):
        self.generate("--slots", "0", "--cores", "1", "3", "5", "7")
        cfg = json.loads(self.out.read_bytes())
        self.assertEqual(cfg["env"]["STRATA_IQ3_REUSE_SLOTS"], "0")
        self.assertEqual(cfg["env"]["STRATA_POOL_CORES"], "1,3,5,7")

    def test_no_overwrite(self):
        self.generate()
        old = self.out.read_bytes()
        self.generate("--slots", "0", expect=2)
        self.assertEqual(old, self.out.read_bytes())
        self.out = self.out.with_name("second.json")
        self.out.with_suffix(".log").write_bytes(b"prior log")
        self.generate(expect=2)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.out.with_suffix(".log").read_bytes(), b"prior log")

    def test_reject_bad_options(self):
        for args in [("--port", "0"), ("--port", "65536"), ("--slots", "7"),
                     ("--cores", "1", "1", "3", "5"), ("--cores", "-1", "0", "1", "2")]:
            with self.subTest(args=args):
                self.generate(*args, expect=2)
                self.assertFalse(self.out.exists())

    def test_incomplete_draft(self):
        (self.path / "mtp/draft_vocab.bin").unlink()
        self.generate(expect=2)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
