"""Create the Pedal source archive from the committed Git tree, excluding build and model data."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = frozenset({
    "README.md", "NOTICE", "LICENSE", ".gitignore", ".gitattributes", "CMakeLists.txt",
    "requirements.txt", "requirements-build.txt", "docs/PEDAL_SOURCES.md",
    "specs/001-pedal-infer/verification.md", "tools/pedal_profile.py", "tools/export_pedal.py",
    "tests/test_pedal_profile.py", "tests/test_pedal_sampling.py", "tests/test_pedal_export.py",
    "tools/compare_pedal.py", "tests/test_pedal_compare.py",
    "tools/strata_tokenizer.py", "tools/gguf_reader.py", "tools/gguf_writer.py",
    "tools/check_cuda_spills.py", "tools/check_isa_guard.py", "tools/iq_fixture.py",
    "tools/hip/tune_hipblaslt.cpp", "tools/hip/tune_rocblas.cpp", "tools/trellis/tqenc.cpp",
    "bench/gdn_chunk_bench.cpp", "bench/gfx906_qsa_query_swizzle_probe.cpp",
    "bench/qsa_prompt_attn_sm70_bench.cpp", "strata_control/update_keys.json",
})
QWEN4_FILES = frozenset({
    "tools/bench_qwen4_long.py", "tests/test_pedal_qwen4_long.py",
    "qwen4/pedal_lanes.hpp",
    "docs/QWEN4-2026-12-26.md", "bench/qwen4_decode.cpp", "bench/qwen4_frequency.py", "bench/qwen4_memory.cpp",
    "qwen4/CMakeLists.txt", "qwen4/adapt.cmake", "qwen4/engine.patch", "qwen4/pedal_qwen4.hpp",
    "qwen4/pedal_xs.inl", "qwen4/pedal_cpu.inl", "tests/qwen4_xs.cpp", "tools/qwen4_quality.py",
    "qwen4/transfer.patch", "qwen4/pedal_cuda.hpp", "qwen4/pedal_transfer.hpp", "qwen4/pedal_transfer.inl",
    "qwen4/pedal_range.cuh", "qwen4/pedal_verify.cuh", "tests/qwen4_range.cu",
    "tools/pedal_qwen4.py", "tools/bench_qwen4.py", "tests/qwen4_parity.cpp",
    "tests/test_pedal_qwen4.py", "docs/QWEN4.md",
})
DEEPSEEK_FILES = frozenset({
    "deepseek/zen3_q1.inl",
    "deepseek/CMakeLists.txt", "deepseek/pedal_runtime.hpp", "deepseek/zen3_iq1.inl",
    "deepseek/hot_rows.cuh", "deepseek/hybrid.hpp", "deepseek/hybrid.cu",
    "deepseek/zen3_test.cpp", "deepseek/hot_test.cu", "deepseek/pages.cpp", "tools/pedal_deepseek.py", "tools/bench_deepseek.py",
    "tests/test_pedal_deepseek.py", "docs/DEEPSEEK1214.md",
})
NATIVE = {".cpp", ".cu", ".hpp", ".cuh", ".h", ".inc", ".inl", ".in"}


def allowed(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or str(path) != name:
        return False
    # These local artifacts can otherwise match broad source or web asset rules.
    if any(part.lower() in {"private", "sessions", "screenshots", ".codex", ".agents", ".specify"}
           or part.lower().endswith(".tokenizer") for part in path.parts):
        return False
    if ".local." in path.name.lower() or path.name.lower().endswith(
            (".shared-settings.json", ".engine.json", ".results.json")):
        return False
    if name in FILES or name in QWEN4_FILES or name in DEEPSEEK_FILES or name == "AGENTS.md":
        return True
    if name.startswith(("src/", "include/", "bench/micro/", "tests/")):
        return path.suffix in NATIVE or (
            name.startswith("tests/data/native_experts/") and path.suffix == ".txt"
        )
    if name.startswith("cmake/"):
        return path.suffix in {".cmake", ".manifest"}
    if name.startswith(("third_party/", "licenses/")):
        return path.name == "LICENSE" or path.suffix in NATIVE | {".txt", ".md"}
    if name.startswith("serve/web/"):
        return path.name == "LICENSE" or path.suffix in {
            ".html", ".svg", ".js", ".css", ".txt", ".woff2", ".json",
        }
    if name.startswith(("serve/", "strata_cli/", "strata_control/")):
        return path.suffix in {".py", ".jinja"} and not path.name.startswith("test_")
    return False


def git(*args, data=None):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, input=data, stdout=subprocess.PIPE).stdout


def archive(revision="HEAD"):
    tree = git("rev-parse", "--verify", revision + "^{tree}").decode().strip()
    entries = {}
    for row in git("ls-tree", "-rz", tree).split(b"\0"):
        if not row:
            continue
        meta, raw = row.split(b"\t", 1)
        name = raw.decode("utf-8")
        if not allowed(name):
            continue
        mode, kind, oid = meta.split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise ValueError(f"Expected a regular file at {name}")
        entries[name] = oid
    missing = (FILES | {"include/strata/core/serve_stop_bound.hpp", "tests/core/serve_stop_bound_test.cpp",
                        "src/core/iq3_reuse.inl", "serve/server.py", "serve/web/vendor/katex/LICENSE",
                        "third_party/ggml/LICENSE", "licenses/Basalt-MIT.txt"}) - entries.keys()
    if QWEN4_FILES.intersection(entries):
        missing |= QWEN4_FILES - entries.keys()
    if DEEPSEEK_FILES.intersection(entries):
        missing |= DEEPSEEK_FILES - entries.keys()
    if missing:
        raise ValueError(f"Missing committed release inputs {sorted(missing)}")
    blobs = BytesIO(git("cat-file", "--batch", data=b"".join(oid + b"\n" for oid in entries.values())))
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as z:
        for name, oid in entries.items():
            actual, kind, size = blobs.readline().split()
            body = blobs.read(int(size))
            if (actual != oid or kind != b"blob" or len(body) != int(size)
                    or blobs.read(1) != b"\n" or (b"\0" in body and not name.endswith(".woff2"))):
                raise ValueError(f"Unexpected blob at {name}")
            info = zipfile.ZipInfo("pedal-infer/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build-release" / "Pedal-v0.1.0-source.zip")
    out = parser.parse_args().out
    if out.suffix.lower() != ".zip" or out.exists():
        parser.error("Choose a fresh .zip path")
    content = archive()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(content)
    print(out, sha256(content).hexdigest())


if __name__ == "__main__":
    main()
