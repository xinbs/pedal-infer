"""Build a local-only DeepSeek 1214 profile for Pedal or the six-expert reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

MODEL = "deepseek-v4.1-flash-gsq-rco-iq1_s"
HOST = "127.0.0.1"
FILES = {
    "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf":
        (110595290720, "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf":
        (5779749, "ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf":
        (20674880256, "57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf":
        (19119145088, "5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf":
        (39443632000, "888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf":
        (24596993728, "d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8"),
    "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf":
        (8506280032, "f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd"),
    "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf":
        (518043616, "56150486a6f469ffc780d11fe75a2f6b506e632889c1b46176823ba7bcf3091d"),
}
ENGRAM, FIRST, *_, DSPARK, VISION = FILES


def validate_files(directory, verify=False):
    for name, (size, digest) in FILES.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete 1214 file: {name}")
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Invalid GGUF: {name}")
            if verify:
                h = hashlib.sha256()
                f.seek(0)
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    h.update(chunk)
                if h.hexdigest() != digest:
                    raise ValueError(f"SHA-256 mismatch: {name}")


def profile(directory, control, engine, libs, out, port, layout, threads, vram_share=None,
            *, no_suffix=False, prefill_chunk=None):
    if not 1 <= port <= 65535 or not 1 <= threads <= 24:
        raise ValueError("Invalid port or thread count")
    if layout not in ("packed", "mapped", "auto"):
        raise ValueError("Unknown memory layout")
    model, eg, draft, vision = (str(directory / n) for n in (FIRST, ENGRAM, DSPARK, VISION))
    args = ["--model", model, "--max-context", "131072", "--eos", "1", "--engram", eg,
            "--dspark-gguf", draft, "--dspark", "auto", "--mmproj", vision, "--vision-mode", "cpu",
            "--experts", "6", "--expert-profile", "none", "--profile-readonly"]
    if layout != "auto":
        args += ["--ssd-cache", "0", "--mmap-experts", "off" if layout == "packed" else "on"]
    if vram_share is not None:
        if not 0 <= vram_share <= 1:
            raise ValueError("Invalid expert VRAM budget fraction")
        args += ["--vram-experts", str(vram_share)]
    args += ["--cpu-threads", str(threads)]
    if no_suffix:
        args += ["--suffix-lookahead", "off"]
    if prefill_chunk is not None:
        if prefill_chunk not in (512, 1024, 2048, 4096):
            raise ValueError("Unsupported prefill chunk size")
        args += ["--prefill-chunk", str(prefill_chunk)]
    return dict(exe=str(engine), args=args, cwd=str(control), tokenizer=str(out / "tokenizer"),
                model_name=MODEL, arch="deepseek41", family="deepseek41", log=str(out / "engine.log"),
                lib_dirs=[str(libs)], port=port, host=HOST, drafting="auto",
                sampling={"temperature": 1.0, "top_p": 1.0}, dsv41_engram=eg, dsv41_dspark=draft,
                dsv41_mmproj=vision, dsv41_vision_device="cpu")


def hybrid_env(cfg):
    mode = cfg.get("pedal_hybrid", "off")
    slots = cfg.get("pedal_hybrid_slots", 7)
    if mode not in ("off", "check", "run", "verify", "overlap") or slots not in range(1, 11):
        raise ValueError("Invalid hybrid configuration")
    return {"PEDAL_DS_HYBRID": mode, "PEDAL_DS_HYBRID_SLOTS": str(slots),
            "PEDAL_DS_HYBRID_LOAN": "1" if cfg.get("pedal_hybrid_loan") else "0",
            "PEDAL_DS_HYBRID_ALL": "1" if cfg.get("pedal_hybrid_all") else "0"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("model-dir", "control-dir", "engine", "lib-dir", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--port", type=int, default=18614)
    p.add_argument("--layout", choices=["packed", "mapped", "auto"], default="packed")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--no-suffix", action="store_true", help="Disable suffix lookahead for comparison")
    p.add_argument("--prefill-chunk", type=int, choices=(512, 1024, 2048, 4096),
                   help="Prompt workspace in tokens. Does not change the context limit.")
    p.add_argument("--vram-share", type=float, help="Fraction of expert cache budget to use, from 0 to 1")
    p.add_argument("--fixed", action="store_true", help="Use CPU for every routed expert, no cache swaps")
    p.add_argument("--hybrid", choices=("check", "run", "verify", "overlap"),
                   help="Experimental resident projections. check/verify recompute and compare on CPU")
    p.add_argument("--hybrid-slots", type=int, choices=range(1, 11), help="Resident expert slots per layer")
    p.add_argument("--hybrid-all", action="store_true", help="Also dispatch IQ1_M, IQ2_XS and IQ2_XXS")
    p.add_argument("--hybrid-loan", action="store_true", help="Reuse chunk prefill scratch between prompts")
    p.add_argument("--large-pages", action="store_true", help="Try Windows large pages for at most 64 GiB")
    p.add_argument("--verify", action="store_true", help="Read all eight files and verify SHA-256")
    p.add_argument("--start", action="store_true", help="Run the server in this terminal")
    opts = p.parse_args()
    directory, control, engine, libs, out = (v.resolve() for v in
        (opts.model_dir, opts.control_dir, opts.engine, opts.lib_dir, opts.out))
    python = control / "python" / "python.exe"
    if (control / "VERSION").read_text().strip() != "0.1.96":
        p.error("Requires Strata Control 0.1.96")
    for path in (engine, python, control / "tools" / "strata_tokenizer.py", control / "serve" / "server.py"):
        if not path.is_file():
            p.error(f"Missing dependency {path.name}")
    if not libs.is_dir():
        p.error("Missing CUDA runtime directory")
    if any(k.upper().startswith(("DS4_", "MAYA_DS4_", "STRATA_DS4_")) for k in os.environ):
        p.error("Remove inherited DS4 engine overrides")
    if sum((opts.fixed, opts.vram_share is not None, bool(opts.hybrid))) > 1:
        p.error("Choose --fixed, --vram-share or --hybrid")
    if opts.hybrid and (opts.layout != "packed" or not opts.no_suffix or opts.threads != 12):
        p.error("Hybrid measurements require --layout packed --threads 12 --no-suffix")
    if not opts.hybrid and (opts.hybrid_slots or opts.hybrid_all or opts.hybrid_loan):
        p.error("Choose a --hybrid mode to configure the resident cache")
    cfg = profile(directory, control, engine, libs, out, opts.port, opts.layout, opts.threads,
                  0 if opts.fixed or opts.hybrid else opts.vram_share, no_suffix=opts.no_suffix,
                  prefill_chunk=opts.prefill_chunk)
    if opts.fixed or opts.hybrid:
        cfg["args"].append("--no-expert-cache")
    if opts.hybrid:
        cfg["pedal_hybrid"] = opts.hybrid
        if opts.hybrid_loan:
            cfg["pedal_hybrid_loan"] = True
        if opts.hybrid_slots or opts.hybrid_all:
            cfg.update(pedal_hybrid_slots=opts.hybrid_slots or 7, pedal_hybrid_all=opts.hybrid_all)
    if opts.large_pages:
        if opts.layout != "packed" or engine.name.lower() != "pedal-deepseek.exe":
            p.error("Large pages require the packed Pedal engine")
        cfg["pedal_large_pages"] = True
    validate_files(directory, opts.verify)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               PATH=str(libs) + os.pathsep + os.environ["PATH"])
    env["PEDAL_DS_PAGES"] = "1" if opts.large_pages else "0"
    env.update(hybrid_env(cfg))
    version = subprocess.check_output([engine, "--version"], env=env, stderr=subprocess.STDOUT, text=True)
    if "0.1.94" not in version or "20026432573c" not in version:
        p.error("Requires the pinned 1214 engine")
    out.mkdir(exist_ok=True, parents=True)
    subprocess.run([python, "-c", "import sys; sys.path.insert(0, 'tools'); import strata_tokenizer as t; "
                    "t.extract_dir(sys.argv[1], sys.argv[2])", directory / FIRST, cfg["tokenizer"]],
                   cwd=control, env=env, check=True)
    config = out / "deepseek.engine.json"
    config.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(config, flush=True)
    if opts.start:
        return subprocess.call([python, "-u", "-m", "serve.server", "--engine", "strata",
                                "--config", config, "--host", HOST, "--port", str(opts.port)],
                               cwd=control, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
