"""Write a local Qwen3.8 Flash Next IQ3_S server profile. Never edits an existing profile."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Match the tested Ampere prefill path explicitly on the older MIT engine.
PREFILL = {
    "STRATA_PLE_COMPACT": "1", "STRATA_PLE_COPY_STREAM": "1",
    "STRATA_HC_UPMIX": "1", "STRATA_PF_FUSED": "1", "STRATA_PF_FUSED_KQ": "1",
    "STRATA_PF_GROUP_SCRATCH": "0", "STRATA_QSA_FUSE_NR": "1",
}


def make_profile(*, exe, pack, native, ple, mtp, profile, log, port, cores, slots):
    """Use existing files only. Cache and scheduling defaults target a 5900X and a 3080 Ti."""
    if not 1 <= port <= 65535 or not 0 <= slots <= 6:
        raise ValueError("Invalid port or reuse slot count")
    if len(cores) != 4 or len(set(cores)) != 4 or min(cores) < 0:
        raise ValueError("Select four distinct logical CPU IDs")
    env = {
        "STRATA_NV_CHUNK": "0", "STRATA_ADAPT_FETCH": "2",
        "STRATA_ADAPT_ASYNC": "0", "STRATA_ADAPT_OVERLAP": "0",
        "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_DECODE_TIMING": "1",
        "STRATA_SPEC_COUPLED": "1", "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_L3_PF": "0", "STRATA_HOST_CORE": "last",
        "STRATA_POOL_CORES": ",".join(map(str, cores)), "STRATA_ROUTE_PRIOR": "0",
        "STRATA_VERIFY_DEFER_CPU": "0", "STRATA_HC_Q8": "1", "STRATA_GDN_TC": "1",
        "STRATA_TOOLCALL_REPAIR": "0", "STRATA_PIN_BY_NEED": "0", "STRATA_PREFILL_RING": "96",
        "STRATA_IQ3_FETCH_STREAM": "1", "STRATA_IQ3_FETCH_TILES": "20",
        "STRATA_NATIVE_SCHEDULE": "3", "STRATA_IQ4_LINE_FETCH": "1",
        "STRATA_IQ3_ARENA_FIRST": "1", "STRATA_IQ3_SPLIT_FETCH": "1",
        "STRATA_IQ3_REUSE_SLOTS": str(slots), "STRATA_IQ3_REUSE_CHECK": "1",
        **PREFILL,
    }
    args = [
        "--pack", str(pack), "--native", str(native), "--ple-gguf", str(ple),
        "--expert-profile", str(profile), "--expert-cache", "640", "--prefill", "2048",
        "--spec", "4", "--max-context", "262144", "--kv", "int8", "--kv-resident", "20480",
        "--vram-reserve-mib", "2304", "--prompt-cache", "3",
        "--conversation-cache-mib", "8192", "--conversation-cache-slots", "8",
        "--conversation-cache-min-tokens", "16384", "--conversation-cache-min-free-mib", "8192",
        "--ple-io", "ram", "--pool-workers", "4", "--suffix-draft", "0",
        "--adapt-async", "0", "--mtp", str(mtp), "--spec-min-p", "0.5", "--pcie-frac", "0.55",
    ]
    return {
        "exe": str(exe), "args": args, "env": env, "cwd": str(ROOT),
        "log": str(log), "tokenizer": str(pack / "tokenizer"), "mtp": True,
        "model_name": "qwen3.8-flash-next-iq3_s", "default_reasoning_effort": "high",
        "reasoning_budget_tokens": 32768, "draft_vocab": "en",
        "host": "127.0.0.1", "port": port, "gpu": 0, "gpus_asked": True, "open_browser": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "build-pedal" / "strata.exe")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--ple-gguf", dest="ple", type=Path, required=True)
    p.add_argument("--mtp", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=ROOT / "data" / "expert-profile.bin")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--cores", nargs=4, type=int, default=[2, 4, 6, 8])
    p.add_argument("--slots", type=int, default=6, choices=range(7))
    p.add_argument("--out", type=Path, default=ROOT / "build-pedal" / "local.json")
    ns = vars(p.parse_args())
    out = ns.pop("out").resolve()
    for key in ("exe", "pack", "native", "ple", "mtp", "profile"):
        ns[key] = ns[key].resolve()
    for path in (ns["exe"], ns["native"], ns["ple"], ns["profile"],
                 ns["pack"] / "index.txt", ns["pack"] / "dense.bin",
                 ns["pack"] / "native_experts.txt", ns["mtp"] / "experts.bin",
                 ns["mtp"] / "dense.bin", ns["mtp"] / "dense.txt", ns["mtp"] / "draft_vocab.bin"):
        if not path.is_file():
            p.error(f"Missing file {path}")
    if not (ns["pack"] / "tokenizer").is_dir():
        p.error("The pack needs a tokenizer directory")
    try:
        config = make_profile(**ns, log=out.with_suffix(".log"))
    except ValueError as error:
        p.error(str(error))
    if out.suffix.lower() != ".json" or out.exists() or out.with_suffix(".log").exists():
        p.error("Choose a fresh .json path with no corresponding log")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(out)


if __name__ == "__main__":
    main()
