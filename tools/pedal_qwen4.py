"""Build a separate loopback Control configuration for the Pedal Qwen4 binary."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


MODEL = "qwen4-35b-a3b-ud-iq4_xs"
AMPERE_PRESET = MODEL + "-3080ti-5900x"
MEMORY_TRIAL = AMPERE_PRESET + "-memory-test"
FIXED_TRIAL = AMPERE_PRESET + "-memory-fixed-test"
AMPERE_SLOTS = 2688
EDITIONS = {"stable": None, "experimental": "gate"}
FOUR_PATHS = {"local": 0, "l3": 1, "tiles8": 2, "l3-tiles8": 3, "tiles16": 6, "l3-tiles16": 7}
VECTOR_PATHS = {"packed": 1, "paired": 2, "both": 3}
DECODE_PATHS = {"single": 1, "shared": 2, "gate": 3, "down": 4,
                "single-down": 5, "shared-down": 6, "all": 7}
BANDWIDTH_PATHS = ("cpu", "gpu", "both", "no-l2", "router")
MEMORY_ENV = {
    "STRATA_DECODE_TIMING": "1", "STRATA_HOST_CORE": "last", "STRATA_FUSE_WAIT": "2",
    "STRATA_L2_PF": "1", "STRATA_L2_PF_MIB": "4", "STRATA_L3_PF_TOP": "2",
}
TRIAL_ENVS = {
    MEMORY_TRIAL: MEMORY_ENV,
    FIXED_TRIAL: dict(MEMORY_ENV, STRATA_REPEATABLE="1", STRATA_ADAPT_LAG="0", STRATA_ADAPT_ASYNC="0"),
}


RAW_JSON_GUIDANCE = (
    "Check your reasoning and the final values carefully. Follow the requested output structure exactly. "
    "When asked for JSON output, return raw JSON without Markdown or commentary unless requested. "
    "Return the requested values directly, in order. Do not add keys, labels or wrapper objects unless requested."
)
JSON_GUIDANCE = (
    "Solve the task first. Work through intermediate states and verify the result before formatting "
    "your answer. When JSON output is requested, give raw JSON in the final answer without Markdown "
    "fences or extra prose unless requested. Preserve the requested types, nesting and order. "
    "Do not add labels, keys or wrapper objects unless requested."
)


def json_format_template(source):
    """Supply format guidance only for standalone text requests without an existing policy."""
    anchor = "{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}"
    if (source.count(anchor) != 1 or "Reasoning effort is set to " not in source
            or "pedal_json_request" in source):
        raise ValueError("expected the original Qwen4 chat template")
    # Use the template's ordinary system-message rendering. Never modify user text,
    # constrain the decoded tokens, or rewrite responses after generation.
    policy = r"""{%- if not tools and messages|length == 1 and messages[0].get('role') == 'user'
        and messages[0].get('content') is string -%}
    {%- set pedal_json_request = messages[0].get('content')|lower -%}
    {%- if 'json' in pedal_json_request and
            ('output' in pedal_json_request or 'return' in pedal_json_request or
             '输出' in pedal_json_request or '返回' in pedal_json_request) -%}
        {%- set raw = 'only' in pedal_json_request or 'raw json' in pedal_json_request
                 or '只输出' in pedal_json_request
                 or '仅输出' in pedal_json_request or '只返回' in pedal_json_request
                 or '仅返回' in pedal_json_request -%}
        {%- set guidance = __RAW__ if raw else __GUIDANCE__ -%}
        {%- set messages = [{'role': 'system', 'content': guidance}] + messages -%}
    {%- endif -%}
{%- endif -%}
"""
    policy = policy.replace("__RAW__", json.dumps(RAW_JSON_GUIDANCE))
    return source.replace(anchor, policy.replace("__GUIDANCE__", json.dumps(JSON_GUIDANCE)) + anchor)


def create_json_tokenizer(source, destination):
    """Copy the text tokenizer to a new private directory, keeping the original pack intact."""
    template = json_format_template((source / "chat_template.jinja").read_text(encoding="utf-8"))
    destination.mkdir()
    try:
        for name in ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json"):
            shutil.copyfile(source / name, destination / name)
        (destination / "chat_template.jinja").write_bytes(template.encode())
    except Exception:
        shutil.rmtree(destination)
        raise
    return str(destination.resolve())


def validate(cfg):
    if cfg.get("arch") != "qwen4exp_q4_lite" or cfg.get("model_name", "").lower() != MODEL:
        raise ValueError(f"expected {MODEL} (qwen4exp_q4_lite)")
    args = cfg["args"]
    if cfg.get("qwen4_mtp_mode") != "on" or cfg.get("qwen4_mtp_spec") != 3:
        raise ValueError("expected MTP on with verification width 3")
    # Width includes the input row. Even --mtp-max-t 3 changes the normal
    # suffix expansion, hence warm-up and prompt processing. Check before
    # applying presets so conflicts cannot get silently overwritten.
    for key in ("args", "args_written", "user_args"):
        flags = cfg.get(key) or []
        if "--mtp-max-t" in flags or any(arg.startswith(("--spec=", "--mtp-max-t=")) for arg in flags):
            raise ValueError(f"unexpected Qwen4 window override in {key}")
        if "--spec" in flags:
            i = flags.index("--spec")
            if key == "user_args" or flags.count("--spec") != 1 or flags[i+1:i+2] != ["3"]:
                raise ValueError(f"expected one Qwen4 --spec 3 in {key}")

    def flag(key):
        if args.count(key) != 1 or args.index(key) + 1 == len(args):
            raise ValueError(f"expected one {key} value")
        return Path(args[args.index(key) + 1])

    pack = flag("--pack")
    mtp = Path(cfg["qwen4_mtp"])
    for path in (flag("--native"), flag("--native-dense-gguf"), flag("--ple-gguf"),
                 flag("--expert-profile"), pack / "native_experts.txt", pack / "dense.bin",
                 pack / "index.txt", mtp / "dense.bin", mtp / "dense.txt", mtp / "experts.txt",
                 mtp / "experts.bin", Path(cfg["cwd"]) / "serve" / "server.py"):
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"missing or relative file {path}")
    tokenizer = Path(cfg["tokenizer"])
    if not tokenizer.is_absolute() or not (tokenizer / "tokenizer.json").is_file():
        raise ValueError(f"missing or relative tokenizer {tokenizer}")
    lines = (pack / "native_experts.txt").read_text(encoding="utf-8").splitlines()
    layers = [line.split()[:3] for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if layers != [[str(i), "23", "12"] for i in range(40)]:
        raise ValueError("expected 40 IQ4_XS/Q4_K expert layers")


def prepare(cfg, engine, out, port, schedule, prefetch, reserve=None, slots=None, pcie=None,
            no_lookup=False, preset=None, xs_avx2=False, reuse_slots=0, split_blocks=0, audit_reuse=False,
            cpu_path=0, cpu_prefetch=0, arena_first=False, verify_path=None, cpu_workers=None, four_path=None,
            vector_path=None, stage_rows=False, pcie_side=False, bandwidth_path=None,
            expert_tiles=None, lane_trace=False, decode_path=None, edition=None, json_format=False):
    validate(cfg)
    if json_format and edition != "experimental":
        raise ValueError("JSON guidance requires the Qwen4 experimental edition")
    template = Path(cfg["tokenizer"]) / "chat_template.jinja"
    if template.is_file() and "pedal_json_request" in template.read_text(encoding="utf-8"):
        raise ValueError("use the original tokenizer, not a generated JSON profile")
    if edition is not None:
        overrides = (schedule, prefetch, reserve, slots, pcie, preset, verify_path, cpu_workers,
                     four_path, vector_path, bandwidth_path, expert_tiles, decode_path)
        switches = (no_lookup, xs_avx2, reuse_slots, split_blocks, audit_reuse, cpu_path, cpu_prefetch,
                    arena_first, stage_rows, pcie_side, lane_trace)
        if edition not in EDITIONS or any(v is not None for v in overrides) or any(switches):
            raise ValueError("use a Qwen4 edition without presets or tuning flags")
        # Only paths and the original Control options may enter a measured edition.
        allowed = {"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile",
                   "--expert-cache", "--prefill", "--vram-reserve-mib", "--kv", "--spec",
                   "--max-context", "--kv-resident", "--pcie-frac"}
        args = cfg["args"]
        if (len(args) % 2 or not set(args[::2]) <= allowed
                or any(v.startswith("--") for v in args[1::2])):
            raise ValueError("use the unmodified Qwen4 Control arguments for an edition")
        preset = FIXED_TRIAL
        cpu_path, cpu_prefetch, cpu_workers = 3, 1, 4
        four_path, vector_path, expert_tiles = "l3-tiles8", "both", 10
        stage_rows = pcie_side = True
        decode_path = EDITIONS[edition]
    transfer = bool(reuse_slots or split_blocks)
    vector_trial = vector_path is not None or stage_rows or pcie_side
    lane_trial = expert_tiles is not None or lane_trace
    if decode_path is not None and (decode_path not in DECODE_PATHS or expert_tiles != 10
                                    or lane_trace or xs_avx2):
        raise ValueError("decode trials require the Qwen4 ten-tile control without tracing or XS overrides")
    if lane_trial and (expert_tiles not in (None, 5, 8, 10) or bandwidth_path is not None
                       or vector_path != "both" or not stage_rows or not pcie_side):
        raise ValueError("lane trials need the full Qwen4 vector control without bandwidth experiments")
    if bandwidth_path is not None and (bandwidth_path not in BANDWIDTH_PATHS
                                       or vector_path != "both" or not stage_rows or not pcie_side):
        raise ValueError("bandwidth trials require both vector kernels, staged rows and PCIe side stream")
    if vector_trial and (four_path != "l3-tiles8" or
                         (vector_path is not None and vector_path not in VECTOR_PATHS)):
        raise ValueError("AVX2 and GPU wait experiments require the Qwen4 four-worker l3-tiles8 profile")
    if four_path is not None and (four_path not in FOUR_PATHS or cpu_workers != 4):
        raise ValueError("four-path requires a supported mode and --cpu-workers 4")
    if verify_path is not None or cpu_workers is not None:
        if (preset != FIXED_TRIAL or (cpu_path, cpu_prefetch) != (3, 1) or transfer or arena_first
                or any(x.split("=")[0] in ("--pool-cores", "--pool-workers", "--host-core")
                       for x in cfg["args"])):
            raise ValueError("verify paths and worker trials need the fixed Qwen4 CPU 3/PF 1 control")
        if verify_path not in (None, "tail", "merge", "both") or cpu_workers not in (None, 4, 8):
            raise ValueError("unknown Qwen4 verification path or worker count")
        if verify_path and cpu_workers:
            raise ValueError("run the worker and verification trials separately")
    if cpu_prefetch and (not cpu_path or cpu_prefetch not in (1, 2)):
        raise ValueError("CPU prefetch requires a CPU path and mode 1 or 2")
    if arena_first and (preset != FIXED_TRIAL or "--ple-io" in cfg["args"]
                        or "--mmap-experts" in cfg["args"] or "--shared-expert-arena" in cfg["args"]):
        raise ValueError("arena-first requires the fixed Qwen4 preset with automatic PLE and a private arena")
    if cpu_path and (preset != FIXED_TRIAL or cpu_path not in (1, 2, 3)):
        raise ValueError("CPU paths 1-3 require the Qwen4 fixed memory preset")
    if cpu_path and transfer and not arena_first:
        raise ValueError("combining CPU and transfer paths requires the arena-first build and preset")
    if audit_reuse and not reuse_slots:
        raise ValueError("reuse audit requires reuse slots")
    if transfer and (preset not in TRIAL_ENVS or reuse_slots not in range(7)
                     or split_blocks not in (0, 8, 20, 32)):
        raise ValueError("transfer requires a Qwen4 memory preset, 0-6 reuse slots and 0/8/20/32 blocks")
    if xs_avx2 and preset != AMPERE_PRESET:
        raise ValueError("the XS AVX2 experiment requires the matching Qwen4 preset")
    if preset is not None:
        if preset not in (AMPERE_PRESET, *TRIAL_ENVS):
            raise ValueError("unknown Qwen4 profile")
        if any(v is not None for v in (schedule, prefetch, reserve, slots, pcie)) or no_lookup:
            raise ValueError("use either a named preset or manual tuning flags")
        if cfg.get("pedal_profile", preset) != preset:
            raise ValueError("source belongs to a different Pedal profile")
        # Avoid inheriting CPU affinity or IQ3-specific transfer policies.
        allowed = {"PEDAL_Q4_SCHEDULE", "PEDAL_Q4_XS_AVX2", "STRATA_L3_PF", "STRATA_ROW_PF",
                   "STRATA_ROW_PF_HINT", "STRATA_LOOKUP_MAX_T"}
        allowed.update(TRIAL_ENVS.get(preset, {}))
        if any(k.upper().startswith(("STRATA_", "PEDAL_")) and k not in allowed
               for k in cfg.get("env", {})):
            raise ValueError("use a clean Qwen4 source without other engine tuning")
        if cfg.get("args_written", cfg["args"]) != cfg["args"]:
            raise ValueError("source args differ from args_written")
        if cfg.get("user_args"):
            raise ValueError("use a clean Qwen4 source without user_args overrides")
        schedule, prefetch, slots, pcie, no_lookup = 0, 2048, AMPERE_SLOTS, 0.30, True
        if preset in TRIAL_ENVS:
            slots, reserve = 3200, 1536
    elif cfg.get("pedal_profile") in TRIAL_ENVS:
        raise ValueError("use the original Qwen4 source for manual tuning")
    schedule = 3 if schedule is None else schedule
    prefetch = 0 if prefetch is None else prefetch
    if not 1 <= port <= 65535:
        raise ValueError("invalid port")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([*cfg.get("lib_dirs", []), env.get("PATH", "")])
    probe = [str(engine.resolve(strict=True)), "--version"]
    capability = "cpu" if cpu_path else "transfer" if transfer else None
    if cpu_prefetch:
        capability = "cpu-pf"
    if arena_first:
        capability = "arena"
    if verify_path:
        capability = "verify"
    if four_path:
        capability = "four"
    if vector_trial:
        capability = "bandwidth" if bandwidth_path else "vector"
    if bandwidth_path == "router":
        capability = "router"
    if lane_trial:
        capability = "lanes"
    if decode_path:
        capability = "decode"
    if capability:
        probe.append(f"--{capability}-api")
    version = subprocess.check_output(probe, env=env, text=True, timeout=15).strip()
    if version != "pedal-qwen4 0.1.94" + (f"\npedal-qwen4-{capability} 1" if capability else ""):
        raise ValueError(f"unexpected engine {version!r}")
    log = out.with_suffix(".engine.log").resolve()
    if log.exists():
        raise FileExistsError(log)
    extra = dict(cfg.get("env", {}), PEDAL_Q4_SCHEDULE=str(schedule), STRATA_L3_PF="1",
                 STRATA_ROW_PF=str(prefetch), STRATA_ROW_PF_HINT="0")
    # Don't silently carry the experimental kernel into a regenerated profile.
    extra.pop("PEDAL_Q4_XS_AVX2", None)
    if xs_avx2:
        extra["PEDAL_Q4_XS_AVX2"] = "1"
    extra.update(TRIAL_ENVS.get(preset, {}))
    extra.pop("PEDAL_Q4_CPU", None)
    extra.pop("PEDAL_Q4_CPU_PF", None)
    extra.pop("PEDAL_Q4_ARENA_FIRST", None)
    extra.pop("PEDAL_Q4_MTP_TAIL", None)
    extra.pop("PEDAL_Q4_MERGE", None)
    extra.pop("PEDAL_Q4_FOUR", None)
    if four_path and FOUR_PATHS[four_path]:
        extra["PEDAL_Q4_FOUR"] = str(FOUR_PATHS[four_path])
    extra.pop("PEDAL_Q4_VECTOR", None)
    extra.pop("PEDAL_Q4_STAGE_ROWS", None)
    extra.pop("PEDAL_Q4_BW", None)
    extra.pop("PEDAL_Q4_EARLY_ROWS", None)
    extra.pop("PEDAL_Q4_TILES", None)
    extra.pop("PEDAL_Q4_LANE_TRACE", None)
    extra.pop("PEDAL_Q4_DECODE", None)
    if decode_path:
        extra["PEDAL_Q4_DECODE"] = str(DECODE_PATHS[decode_path])
    if expert_tiles in (5, 10):
        extra["PEDAL_Q4_TILES"] = str(expert_tiles)
    if lane_trace:
        extra["PEDAL_Q4_LANE_TRACE"] = "1"
    if bandwidth_path in ("cpu", "both"):
        extra["PEDAL_Q4_BW"] = "1"
    if bandwidth_path == "router":
        extra["PEDAL_Q4_BW"] = "2"
    if bandwidth_path in ("gpu", "both"):
        extra["PEDAL_Q4_EARLY_ROWS"] = "1"
    if bandwidth_path == "no-l2":
        extra["STRATA_L2_PF"] = "0"
    if vector_path:
        extra["PEDAL_Q4_VECTOR"] = str(VECTOR_PATHS[vector_path])
    if stage_rows:
        extra["PEDAL_Q4_STAGE_ROWS"] = "1"
    if pcie_side:
        extra["STRATA_PCIE_SIDE"] = "1"
    if verify_path in ("tail", "both"):
        extra["PEDAL_Q4_MTP_TAIL"] = "1"
    if verify_path in ("merge", "both"):
        extra["PEDAL_Q4_MERGE"] = "1"
    if arena_first:
        extra["PEDAL_Q4_ARENA_FIRST"] = "1"
    if cpu_path:
        extra["PEDAL_Q4_CPU"] = str(cpu_path)
    if cpu_prefetch:
        extra["PEDAL_Q4_CPU_PF"] = str(cpu_prefetch)
    for key in ("PEDAL_Q4_REUSE", "PEDAL_Q4_REUSE_AUDIT", "PEDAL_Q4_SPLIT", "PEDAL_Q4_FETCH_BLOCKS"):
        extra.pop(key, None)
    if reuse_slots:
        extra["PEDAL_Q4_REUSE"] = str(reuse_slots)
    if audit_reuse:
        extra["PEDAL_Q4_REUSE_AUDIT"] = "1"
    if split_blocks:
        extra.update(PEDAL_Q4_SPLIT="1", PEDAL_Q4_FETCH_BLOCKS=str(split_blocks))
    if no_lookup:
        extra["STRATA_LOOKUP_MAX_T"] = "0"
    result = dict(cfg, exe=str(engine.resolve()), port=port, host="127.0.0.1",
                  open_browser=False, log=str(log), env=extra)
    result.pop("pedal_profile", None)
    if preset:
        result.update(pedal_profile=preset, qwen4_mtp_min_p=0.5)
    if (reserve is not None and reserve <= 0) or (slots is not None and not 1 <= slots <= 10240):
        raise ValueError("expected a positive VRAM reserve and 1 to 10240 slots")
    if pcie is not None and not 0 <= pcie <= 1:
        raise ValueError("expected PCIe fraction between 0 and 1")
    for key in ("args", "args_written"):
        if key not in cfg:
            continue
        args = list(cfg[key])
        overrides = {"--vram-reserve-mib": reserve, "--expert-cache": slots, "--pcie-frac": pcie}
        if preset:
            overrides.update({"--spec": 3, "--prefill": 4096, "--kv": "q4_0",
                              "--max-context": 131072, "--kv-resident": 16384})
        if cpu_workers:
            # This 5900X has adjacent SMT pairs. Keep the host on core 22.
            # The second 32 MiB L3 on this machine covers logical CPUs 12-23.
            cores = "14,16,18,20" if four_path else ",".join(str(2 * i) for i in range(1, cpu_workers + 1))
            overrides.update({"--pool-workers": cpu_workers, "--pool-cores": cores})
        for flag, value in overrides.items():
            if value is None:
                continue
            if args.count(flag) > 1:
                raise ValueError(f"duplicate {flag}")
            if flag in args:
                args[args.index(flag) + 1] = str(value)
            else:
                args.extend([flag, str(value)])
        result[key] = args
    if json_format:
        if out.exists():
            raise FileExistsError(out)
        if out.suffix.lower() == ".tokenizer":
            raise ValueError("the config and tokenizer must have different paths")
        result["tokenizer"] = create_json_tokenizer(Path(cfg["tokenizer"]), out.with_suffix(".tokenizer"))
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "engine", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--port", type=int, default=18739)
    parser.add_argument("--edition", choices=EDITIONS,
                        help="3080 Ti + 5900X: four workers, ten tiles, experimental adds AVX2 Gate/Up")
    parser.add_argument("--preset", choices=[AMPERE_PRESET, *TRIAL_ENVS])
    parser.add_argument("--xs-avx2", action="store_true", help="enable the optional IQ4_XS and Q4_K AVX2 kernels")
    parser.add_argument("--cpu-path", type=int, choices=range(4), default=0,
                        help="fixed memory preset: 1 pipeline, 2 also AVX2 gate/up, 3 also AVX2 down")
    parser.add_argument("--cpu-prefetch", type=int, choices=range(3), default=0,
                        help="with --cpu-path: 1 align prefetch with 12 slices, 2 align gate/up only")
    parser.add_argument("--arena-first", action="store_true",
                        help="fixed Qwen4 preset: allocate the expert arena before locking PLE")
    trial = parser.add_mutually_exclusive_group()
    parser.add_argument("--four-path", choices=tuple(FOUR_PATHS),
                        help="5900X only: pin four workers to the host L3 and select a scheduling experiment")
    parser.add_argument("--vector-path", choices=tuple(VECTOR_PATHS),
                        help="l3-tiles8: pack activations for IQ4_XS, pair Q4_K rows, or both")
    parser.add_argument("--stage-rows", action="store_true",
                        help="l3-tiles8: stage GPU hits while waiting for the CPU rows")
    parser.add_argument("--decode-path", choices=tuple(DECODE_PATHS),
                        help="experimental AVX2 IQ4_XS and Q4_K paths on the Qwen4 ten-tile control")
    parser.add_argument("--expert-tiles", type=int, choices=(5, 8, 10),
                        help="tiles per expert on the Qwen4 four-worker vector control (8 is the control)")
    parser.add_argument("--lane-trace", action="store_true",
                        help="diagnostic only: trace rows, wait ticks and first-load latency per participant")
    parser.add_argument("--bandwidth-path", choices=BANDWIDTH_PATHS,
                        help="Qwen4 fixed four-worker trial: L3 hints, overlap with L2, or disable L2 prefetch")
    parser.add_argument("--pcie-side", action="store_true",
                        help="l3-tiles8: run the PCIe share on its own CUDA stream")
    trial.add_argument("--cpu-workers", type=int, choices=(4, 8),
                       help="5900X CPU 3/PF 1 control: use fewer workers with native L3 prefetch slices")
    trial.add_argument("--verify-path", choices=("tail", "merge", "both"),
                        help="experiment with deferred MTP sync or fused mapped expert combine on CPU 3/PF 1")
    parser.add_argument("--reuse-slots", type=int, choices=range(7), default=0,
                        help="Qwen4 memory presets only, each slot costs 65 MiB across all layers")
    parser.add_argument("--split-blocks", type=int, choices=(0, 8, 20, 32), default=0,
                        help="CUDA blocks per PCIe segment, 0 disables split transfers")
    parser.add_argument("--audit-reuse", action="store_true", help="read back live reuse slots after every populated request")
    parser.add_argument("--schedule", type=int, choices=range(4))
    parser.add_argument("--prefetch", type=int, choices=(0, 512, 1024, 2048, 4096))
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--reserve-mib", type=int)
    cache.add_argument("--slots", type=int)
    parser.add_argument("--pcie", type=float)
    parser.add_argument("--no-lookup", action="store_true", help="disable extended lookup windows")
    parser.add_argument("--json-format", action="store_true",
                        help="experimental only: guide standalone JSON requests via a private chat template")
    args = parser.parse_args()
    try:
        cfg = json.loads(args.source.read_bytes())
        prepare(cfg, args.engine, args.out, args.port, args.schedule, args.prefetch,
                args.reserve_mib, args.slots, args.pcie, args.no_lookup, args.preset, args.xs_avx2,
                args.reuse_slots, args.split_blocks, args.audit_reuse, args.cpu_path, args.cpu_prefetch,
                args.arena_first, args.verify_path, args.cpu_workers, args.four_path,
                args.vector_path, args.stage_rows, args.pcie_side, args.bandwidth_path,
                args.expert_tiles, args.lane_trace, args.decode_path, args.edition, args.json_format)
    except (KeyError, ValueError, OSError, subprocess.SubprocessError, IndexError) as error:
        parser.error(str(error))
    print(args.out.resolve())


if __name__ == "__main__":
    main()
