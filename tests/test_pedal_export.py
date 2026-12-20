"""Exercise the distribution boundary without accessing any model or GPU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_pedal import allowed


class ExportTest(unittest.TestCase):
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
