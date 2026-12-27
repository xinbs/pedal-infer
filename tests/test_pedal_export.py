"""Exercise the distribution boundary without accessing any model or GPU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_pedal import allowed


class ExportTest(unittest.TestCase):
    def test_deepseek_distribution(self):
        for name in ("deepseek/CMakeLists.txt", "deepseek/pedal_runtime.hpp", "deepseek/zen3_iq1.inl", "deepseek/zen3_q1.inl",
                     "deepseek/hot_rows.cuh", "deepseek/hybrid.hpp", "deepseek/hybrid.cu",
                     "deepseek/zen3_test.cpp", "deepseek/hot_test.cu", "deepseek/pages.cpp", "tools/pedal_deepseek.py", "tools/bench_deepseek.py",
                     "tests/test_pedal_deepseek.py", "docs/DEEPSEEK1214.md"):
            self.assertTrue(allowed(name))
        for name in ("deepseek/local.hpp", "deepseek/logits.f32", "deepseek/model.gguf",
                     "specs/003-deepseek-1214/tasks.md", "build-ds1214/profiles/deepseek.engine.json"):
            self.assertFalse(allowed(name))

    def test_qwen4_distribution(self):
        for name in ("AGENTS.md", "tools/bench_qwen4_long.py", "tests/test_pedal_qwen4_long.py", "qwen4/pedal_lanes.hpp",
                     "docs/QWEN4-2026-12-26.md", "bench/qwen4_decode.cpp", "bench/qwen4_frequency.py",
                     "bench/qwen4_memory.cpp", "qwen4/engine.patch", "qwen4/CMakeLists.txt", "tests/qwen4_parity.cpp",
                     "tools/bench_qwen4.py", "tools/pedal_qwen4.py", "src/core/iq3_reuse_test.cpp",
                     "qwen4/transfer.patch", "qwen4/pedal_cuda.hpp", "qwen4/pedal_range.cuh", "qwen4/pedal_verify.cuh", "qwen4/pedal_cpu.inl",
                     "qwen4/pedal_transfer.hpp", "qwen4/pedal_transfer.inl", "tests/qwen4_range.cu"):
            self.assertTrue(allowed(name))
        for name in ("qwen4/model.gguf", "qwen4/private.json", "build-q4/pedal-qwen4.exe",
                     ".specify/memory/constitution.md", "specs/002-qwen4-pedal/verification.md",
                     "sessions/request.jsonl.zst", "configs/local/qwen4.json", "screenshots/monitor.png",
                     "serve/web/test.shared-settings.json", "serve/web/private/request.json",
                     "serve/web/run.results.json", "serve/web/model.tokenizer/tokenizer.json",
                     "serve/web/site.local.js", "serve/web/model.engine.json"):
            self.assertFalse(allowed(name))

    def test_release_inputs(self):
        for name in ("tools/strata_tokenizer.py", "tools/gguf_reader.py", "tools/gguf_writer.py",
                     "include/strata/core/serve_stop_bound.hpp", "tests/core/serve_stop_bound_test.cpp",
                     "tests/test_pedal_sampling.py", "CMakeLists.txt", "src/core/iq3_reuse.inl", "include/strata/core/verify.hpp",
                     "LICENSE", "NOTICE", "licenses/Basalt-MIT.txt", "third_party/ggml/LICENSE",
                     "serve/web/fonts/OFL.txt", "serve/web/vendor/katex/LICENSE", "serve/server.py",
                     "tools/pedal_profile.py", "tests/data/native_experts/iq3_s.txt"):
            with self.subTest(name=name):
                self.assertTrue(allowed(name))

    def test_exclusions(self):
        for name in ("build-pedal/local.json", "build-lab/ab/trial.py", "serve/tokenizer.bin",
                     "src/data.gguf", "data/expert-profile.bin", "bin/strata.exe", "src/key.pem",
                     ".git/config", "UPDATE.bat", ".github/workflows/release.yml",
                     "serve/secret.json", "bench/results-local/local.txt", "tests/model.gguf",
                     "serve/../private.py", "src/link:config.cpp", "src/..\\private.cpp", "/src/file.cpp"):
            with self.subTest(name=name):
                self.assertFalse(allowed(name))


if __name__ == "__main__":
    unittest.main()
