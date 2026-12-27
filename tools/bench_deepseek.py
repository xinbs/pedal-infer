"""Measure Pedal's six-expert 1214 profile using the standard two-round workload."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

if __package__:
    from . import bench_qwen4 as suite
    from .pedal_deepseek import HOST, MODEL, FIRST, ENGRAM, hybrid_env
else:
    import bench_qwen4 as suite
    from pedal_deepseek import HOST, MODEL, FIRST, ENGRAM, hybrid_env


def validate_profile(cfg):
    if cfg.get("model_name") != MODEL or cfg.get("host") != HOST or cfg.get("arch") != "deepseek41":
        raise ValueError("Unexpected model or host")
    args = cfg["args"]
    for key, value in (("--experts", "6"), ("--max-context", "131072"), ("--model", FIRST), ("--engram", ENGRAM)):
        if args.count(key) != 1 or args.index(key) + 1 >= len(args):
            raise ValueError(f"Expected one {key}")
        arg = args[args.index(key) + 1]
        if (Path(arg).name if key in ("--model", "--engram") else arg) != value:
            raise ValueError(f"Wrong {key}")


def hybrid_stats(log, mode, cfg=None):
    """Cumulative live counters include prefill tails and warmup. Never infer GPU work from configuration."""
    # subprocess captures raw Windows line endings, unlike Path.read_text().
    log = log.replace("\r\n", "\n")
    if "staying on CPU" in log:
        raise ValueError("Hybrid cache unavailable. Check VRAM and prefill workspace.")
    if cfg and ("pedal_hybrid_slots" in cfg or "pedal_hybrid_all" in cfg):
        actual = re.findall(r"^pedal cache: slots=(\d+) extended=([01])$", log, re.M)
        expected = hybrid_env(cfg)
        if actual != [(expected["PEDAL_DS_HYBRID_SLOTS"], expected["PEDAL_DS_HYBRID_ALL"])]:
            raise ValueError("Unexpected hybrid cache configuration")
    headers = re.findall(r"^pedal hybrid: (\w+) (\d+) MiB$", log, re.M)
    counts = re.findall(r"^pedal hybrid stats: layers=(\d+) gu=(\d+) down=(\d+) checked=(\d+) upload_mib=(\d+)$",
                        log, re.M)
    if mode not in ("check", "run", "verify", "overlap") or len(headers) != 1 or headers[0][0] != mode or not counts:
        raise ValueError("Missing active hybrid lane")
    n, gu, down, checked, mib = map(int, counts[-1])
    expected = gu * 2304 + down * 5120 if mode in ("check", "verify") else 0
    if min(n, gu, down, mib) <= 0 or max(gu, down) > 6 * n or checked != expected or "pedal hybrid failed" in log:
        raise ValueError("Invalid hybrid projection counters")
    if cfg is not None:
        loans = re.findall(r"^pedal loan: workspace=(\d+) used=(\d+) private=(\d+)$", log, re.M)
        if len(loans) != int(bool(cfg.get("pedal_hybrid_loan"))):
            raise ValueError("Unexpected prefill workspace configuration")
        if loans:
            room, used, private = map(int, loans[0])
            if not 0 < used <= room or private <= 0 or (used + private) >> 20 != int(headers[0][1]):
                raise ValueError("Invalid prefill workspace allocation")
    return dict(mode=mode, resident_mib=int(headers[0][1]), layers=n, gate_up=gu, down=down,
                checked=checked, upload_mib=mib)


def validate_launch(session, base, cfg, launch):
    validate_profile(cfg)
    response = session.get(base + "/health", timeout=15, allow_redirects=False)
    response.raise_for_status()
    info = response.json()
    if not info.get("loaded") or info.get("model") != MODEL or info.get("max_context") != 131072:
        raise ValueError("Wrong live model or context")
    if not launch or launch != suite.launch_info(cfg):
        raise ValueError("Missing or changed engine launch")
    log = Path(cfg["log"]).read_text(encoding="utf-8", errors="replace").rsplit(" engine started: ", 1)[-1]
    if re.findall(r"^ds4: experts per word: (.+)$", log, re.M) != ["6 (full quality)"]:
        raise ValueError("Cannot confirm all six experts")
    if FIRST not in log.splitlines()[0] or ENGRAM not in log.splitlines()[0]:
        raise ValueError("Unexpected live weights")
    annotations = {"model": MODEL, "experts": 6}
    pages = re.findall(r"^pedal: large pages (\d+) MiB$", log, re.M)
    if cfg.get("pedal_large_pages"):
        if len(pages) != 1:
            raise ValueError("Missing large page allocation report")
        annotations["large_page_mib"] = int(pages[0])
    if "--no-expert-cache" in cfg["args"] and "--vram-experts" in cfg["args"]:
        if float(cfg["args"][cfg["args"].index("--vram-experts") + 1]) == 0:
            if "(0 of 15360 in VRAM)" not in log:
                raise ValueError("Expected fixed CPU placement")
            if cfg.get("pedal_hybrid"):
                annotations["hybrid"] = cfg["pedal_hybrid"]
                if "pedal decode: " in log:
                    hybrid_stats(log, annotations["hybrid"], cfg)
            elif "pedal hybrid: " in log:
                raise ValueError("Unexpected hybrid execution for fixed CPU profile")
            else:
                annotations["fixed"] = True
    return annotations


def parity(cfg, reference):
    """Force identical placement and compare greedy IDs and exported FP32 logits."""
    validate_profile(cfg)
    env = dict(os.environ, PATH=os.pathsep.join(cfg["lib_dirs"] + [os.environ["PATH"]]))
    if any(k.upper().startswith(("DS4_", "MAYA_DS4_", "STRATA_DS4_")) for k in env):
        raise ValueError("Remove inherited DS4 engine overrides")
    results = []
    common = cfg["args"].copy()
    if "--no-expert-cache" in common:
        common.remove("--no-expert-cache")
    if "--vram-experts" in common:
        index = common.index("--vram-experts")
        del common[index:index + 2]
    with tempfile.TemporaryDirectory(dir=Path(cfg["log"]).parent) as tmp:
        for i, engine in enumerate([reference, cfg["exe"]]):
            env.update(hybrid_env(cfg if i else {}))
            env["PEDAL_DS_PAGES"] = "1" if i and cfg.get("pedal_large_pages") else "0"
            logits = Path(tmp) / f"{i}.f32"
            args = [engine, *common, "--no-expert-cache", "--vram-experts", "0",
                    "--ids", "0,315,902,72,336,17,15,16,19,13,198,20", "--n", "64",
                    "--temperature", "0", "--seed", "42", "--dump-logits", logits]
            p = subprocess.run(args, env=env, cwd=cfg["cwd"], capture_output=True, check=True)
            if b"experts per word: 6 (full quality)" not in p.stderr or b"decode left out" in p.stderr:
                raise ValueError("Cannot verify expert policy")
            for line in p.stderr.decode(errors="replace").splitlines():
                if line.startswith(("decode:", "decode per token:", "ds4: CUDA0 layers", "pedal hybrid")):
                    print(line, flush=True)
            if i and cfg.get("pedal_hybrid"):
                hybrid_stats(p.stderr.decode(errors="replace"), cfg["pedal_hybrid"], cfg)
            tokens = p.stdout.strip().rstrip(b",").split(b",")
            data = logits.read_bytes()
            if len(tokens) != 64 or not all(t.isdigit() for t in tokens) or not data or len(data) % 4:
                raise ValueError("Incomplete engine output")
            results.append((tokens, data))
    return {"tokens": len(results[0][0]), "identical_tokens": results[0][0] == results[1][0],
            "logit_values": len(results[0][1]) // 4, "identical_logits": results[0][1] == results[1][1]}


def stability(groups):
    if any(row.get("model") != MODEL or row.get("experts") != 6 for group in groups for row in group):
        raise ValueError("Expected verified DeepSeek 1214 runs")
    result = {k: v for k, v in suite.stability(groups).items() if "_over_" not in k}
    if any(row.get("fixed") or row.get("hybrid") for group in groups for row in group):
        if len({(row.get("fixed"), row.get("hybrid")) for group in groups for row in group}) != 1:
            raise ValueError("Inconsistent placement")
        result["repeat_mismatches"] = [compare(groups[0], group)["mismatches"] for group in groups[1:]]
    result["all_rounds_at_least_15"] = result["min_round_tps"] >= 15
    result["all_rounds_at_least_20"] = result["min_round_tps"] >= 20
    return result


def hybrid_timing(log):
    """Summarize one finished overlap run. Copy events overlap host work."""
    stats = hybrid_stats(log, "overlap")
    phases = {}
    upload = []
    for line in log.splitlines():
        if line.startswith("pedal phase "):
            _, _, layer, part, calls, hits, cpu, wait, post = line.split()
            key = int(layer), int(part)
            calls, hits = int(calls), int(hits)
            if (key in phases or key[0] not in range(40) or key[1] not in (0, 1)
                    or calls <= 0 or not 0 <= hits <= 6 * calls):
                raise ValueError("Invalid hybrid phase")
            phases[key] = (calls, hits, float(cpu), float(wait), float(post))
        if line.startswith("pedal upload: "):
            upload.append(dict(pair.split("=") for pair in line.split()[2:]))
    if len(upload) != 1 or set(upload[0]) != {"host_ms", "copy_ms", "dependency_ms"}:
        raise ValueError("Missing or duplicate upload timings")
    timings = {k: float(v) for k, v in upload[0].items()}
    if any(not math.isfinite(x) or x < 0 for x in timings.values()) or any(
            not math.isfinite(x) or x < 0 for row in phases.values() for x in row[2:]):
        raise ValueError("Invalid hybrid time")
    counts = {r[0] for r in phases.values()}
    active = sorted({i for i, _ in phases})
    if (len(counts) != 1 or len(phases) != 2 * len(active)
            or len(active) * next(iter(counts)) != stats["layers"]):
        raise ValueError("Incomplete hybrid phases")
    positions = counts.pop()
    summary = {}
    for p, name in enumerate(("gate_up", "down")):
        rows = [phases[i, p] for i in active]
        if sum(r[1] for r in rows) != stats[name]:
            raise ValueError("Hybrid hits disagree with totals")
        summary[name] = dict(zip(("hits", "cpu_ms", "wait_ms", "post_ms"),
                                 (sum(col) / positions for col in list(zip(*rows))[1:])))
    return dict(positions=positions, participating_layers=active, per_position=summary,
                upload_per_position={k: v / positions for k, v in timings.items()})


def layers(log):
    """Mean ms per single-position window, paired by batch index and layer."""
    cpu = ("prepare", "quantize", "gate_up", "hidden_quantize", "down", "cpu_total")
    gpu = ("gap", "attention", "route_shared", "gpu_gate", "wait_cpu", "combine")
    rows = [{} for _ in range(40)]
    types = {}
    for line in log.splitlines():
        if not line.startswith("pedal trace "):
            continue
        kind, index, count, gate, down, *fields = line.split()[2:]
        i, n = int(index), int(count)
        if kind not in ("cpu", "gpu") or not 0 <= i < 40 or len(fields) != 6:
            raise ValueError("Invalid trace record")
        if n != rows[i].get(kind, 0) + 64:
            raise ValueError("Missing or repeated trace block")
        values = list(map(float, fields))
        if not all(math.isfinite(t) and t >= 0 for t in values):
            raise ValueError("Invalid trace duration")
        if kind == "cpu":
            pair = int(gate), int(down)
            if types.setdefault(i, pair) != pair or abs(sum(values[:5]) - values[5]) > 1e-4:
                raise ValueError("Inconsistent trace")
        rows[i][kind] = n
        for key, value in zip(cpu if kind == "cpu" else gpu, values):
            rows[i][key] = rows[i].get(key, 0) + value
    counts = {row.get(k, 0) for row in rows for k in ("cpu", "gpu")}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("Incomplete 40-layer trace")
    n = counts.pop()
    means = [{k: row[k] / n for k in cpu + gpu} for row in rows]
    return dict(windows=n, totals_ms={k: sum(r[k] for r in means) for k in cpu + gpu},
                layers=[dict(layer=i, formats=types[i], **r) for i, r in enumerate(means)])


def route_counts(log, sequences=None):
    """Use only decode positions from fixed placement, with suffix lookahead off."""
    sizes = {}
    requests = []
    pending = []
    for line in log.splitlines():
        if line.startswith("pedal route "):
            layer, size, *ids = map(int, line.split()[2:])
            if (not 0 <= layer < 40 or size <= 0 or sizes.setdefault(layer, size) != size
                    or len(ids) != 6 or len(set(ids)) != 6 or min(ids) < 0 or max(ids) >= 384):
                raise ValueError("Invalid expert trace")
            pending.append((layer, ids))
        elif line.startswith("pedal decode: "):
            stats = dict(pair.split("=") for pair in line.split()[2:])
            if not {"fed", "generated", "offered", "swaps", "streamed", "skipped", "cpu", "experts"} <= stats.keys():
                raise ValueError("Incomplete decode counters")
            n = int(stats["fed"])
            if (n < 1 or int(stats["generated"]) != n + 1 or int(stats["offered"])
                    or any(int(stats[k]) for k in ("swaps", "streamed", "skipped"))
                    or any(int(stats[k]) != n * 240 for k in ("cpu", "experts"))
                    or len(pending) not in (40 * n, 40 * (n + 1))):
                raise ValueError("Expected complete six-expert CPU decode records without drafts")
            counts = Counter()
            # Some prompt tails also use the single-position path.
            for j, (layer, ids) in enumerate(pending):
                if layer != j % 40:
                    raise ValueError("Unexpected layer order")
                if j >= len(pending) - 40 * n:
                    counts.update((layer, eid) for eid in ids)
            requests.append(counts)
            if sequences is not None:
                sequences.append(pending[-40*n:])
            pending.clear()
    if pending or not requests:
        raise ValueError("Unfinished or empty trace")
    return sizes, requests


def rolling_coverage(sequences, sizes, costs, mib, window):
    """Replay with a cold cache per request. Only the preceding window sets placement."""
    hits = transferred = positions = 0
    saved = 0.0
    for seq in sequences:
        cache = set()
        positions += len(seq) // 40
        for start in range(0, len(seq), 40 * window):
            counts = Counter((layer, e) for layer, ids in seq[start:start + 40 * window] for e in ids)
            for key in cache:
                hits += counts[key]
                saved += counts[key] * costs[key[0]]
            if start + 40 * window >= len(seq):
                break
            free = mib * 2**20
            chosen = set()
            for key in sorted(counts, key=lambda k: (-counts[k] * costs[k[0]] / sizes[k[0]], k)):
                size = sizes[key[0]]
                if size <= free:
                    free -= size
                    chosen.add(key)
                    if key not in cache:
                        transferred += size
            cache = chosen
    return dict(mib=mib, window=window, positions=positions, hit_rate=hits / (240 * positions),
                replaced_mib_per_position=transferred / (2**20 * positions),
                estimated_cpu_ms_before_overhead=saved / positions)


def coverage(log, train_count, budgets, validation_count=None, timing=None):
    """First request warms up, then fit only on training routes. Do not export expert IDs."""
    sequences = [] if timing else None
    sizes, requests = route_counts(log, sequences)
    if validation_count is not None:
        end = 1 + train_count + validation_count
        if validation_count < 1 or end > len(requests):
            raise ValueError("Incomplete validation set")
        requests = requests[:end]
    if not 0 < train_count < len(requests) - 1:
        raise ValueError("Require warmup, training and independent validation requests")
    train = sum(requests[1:1 + train_count], Counter())
    test = sum(requests[1 + train_count:], Counter())
    weight_bytes = sum(sizes[l] * n for (l, _), n in test.items())
    def rank(counts):
        return sorted(counts, key=lambda k: (-counts[k] / sizes[k[0]], k))
    trained, oracle = rank(train), rank(test)
    reports = []
    for mib in budgets:
        if mib <= 0:
            raise ValueError("Expected a positive MiB budget")
        left = mib * 2**20
        chosen = set()
        for key in trained:
            size = sizes[key[0]]
            if size <= left:
                left -= size
                chosen.add(key)
        hits = sum(test[k] for k in chosen)
        saved = sum(test[k] * sizes[k[0]] for k in chosen)
        # Fractional knapsack on test counts is an optimistic limit for static hit rate.
        remaining = mib * 2**20
        upper = 0.0
        for key in oracle:
            size = sizes[key[0]]
            upper += test[key] * min(remaining / size, 1)
            remaining -= size
            if remaining <= 0:
                break
        reports.append(dict(mib=mib, slots=len(chosen), hits=hits, hit_rate=hits / sum(test.values()),
                            byte_share=saved / weight_bytes, static_upper=upper / sum(test.values())))
    report = dict(training=sum(train.values()), validation=sum(test.values()), budgets=reports)
    if timing:
        costs = [(r["gate_up"] + r["down"]) / 6 for r in timing["layers"]]
        validation = sequences[1 + train_count:len(requests)]
        report["rolling"] = [rolling_coverage(validation, sizes, costs, max(budgets), window)
                             for window in (8, 16, 32, 64, 128)]
    return report


def account(rows, log):
    """Match a run to the last decode records in its engine log, excluding warmup."""
    lines = re.findall(r"^pedal decode: (.+)$", log.rsplit(" engine started: ", 1)[-1], re.M)
    if not rows or len(lines) < len(rows):
        raise ValueError("Incomplete decode log")
    totals = {}
    for row, line in zip(rows, lines[-len(rows):]):
        record = {}
        for pair in line.split():
            key, value = pair.split("=")
            record[key] = float(value) if key.endswith("_ms") else int(value)
        if (any(v < 0 or not math.isfinite(v) for v in record.values())
                or record["generated"] != row["predicted_n"] or record["skipped"]
                or record["offered"] != row["draft_n"] or record["accepted"] != row["draft_n_accepted"]
                or record["accepted"] > record["offered"]
                or record["cpu"] + record["streamed"] > record["experts"]
                or record["experts"] != 40 * 6 * record["fed"]
                or (row.get("fixed") and (record["cpu"] != record["experts"] or record["swaps"]))):
            raise ValueError("Inconsistent counters or missing expert computation")
        for key, v in record.items():
            totals[key] = totals.get(key, 0) + v
    n = totals["generated"]
    if not n or not totals["experts"]:
        raise ValueError("Empty decode")
    result = dict(totals, cpu_fraction=totals["cpu"] / totals["experts"],
                per_generated={key: totals[key] / n for key in
                               ("worker_ms", "head_ms", "route_ms", "engram_ms", "swaps")})
    if rows[0].get("hybrid"):
        result["cpu_lane_fraction"] = result.pop("cpu_fraction")
        result["hybrid_cumulative"] = hybrid_stats(log.rsplit(" engine started: ", 1)[-1], rows[0]["hybrid"])
    return result


def compare(left, right):
    a, b = suite.summarize(left), suite.summarize(right)
    if any(row.get("model") != MODEL or row.get("experts") != 6 for row in left + right):
        raise ValueError("Unexpected model or expert count")
    mismatches, draft_only = [], []
    for x, y in zip(left, right):
        fields = ("run", "task", "digest", "prompt_n", "cache_n", "predicted_n", "finish")
        drafts = ("draft_n", "draft_n_accepted")
        name = f"{x['run']}/{x['task']}"
        # In either placement all six slots and their merge order are preserved.
        if (not x.get("digest") or bool(x.get("fixed") or x.get("hybrid")) != bool(y.get("fixed") or y.get("hybrid"))
                or any(k not in x or k not in y or x[k] != y[k] for k in fields)
                or any(k not in x or k not in y for k in drafts)):
            mismatches.append(name)
        elif any(x[k] != y[k] for k in drafts):
            mismatches.append(name)
            draft_only.append(name)
    return {"mismatches": mismatches, "draft_only": draft_only, "tps": [a["tps"], b["tps"]],
            "matched_gain_pct": None if mismatches else 100 * (b["tps"] / a["tps"] - 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--stability", nargs=3, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--layers", type=Path, help="Read a single PEDAL_DS_TRACE engine log")
    p.add_argument("--hybrid-timing", type=Path, help="Read a completed PEDAL_DS_HYBRID_TIMING overlap log")
    p.add_argument("--routes", type=Path, help="Analyze a PEDAL_DS_ROUTES log with one warmup")
    p.add_argument("--train-count", type=int, default=2)
    p.add_argument("--validation-count", type=int, default=2,
                   help="Use only the next requests after training, excluding repeated rounds")
    args = p.parse_args()
    if args.hybrid_timing:
        report = hybrid_timing(args.hybrid_timing.read_text(encoding="utf-8", errors="replace"))
    elif args.routes:
        timing = layers(args.layers.read_text(encoding="utf-8", errors="replace")) if args.layers else None
        report = coverage(args.routes.read_text(encoding="utf-8", errors="replace"),
                          args.train_count, [256, 512, 768, 1024, 1536], args.validation_count, timing)
    elif args.layers:
        report = layers(args.layers.read_text(encoding="utf-8", errors="replace"))
    elif args.compare:
        report = compare(*(json.loads(path.read_bytes()) for path in args.compare))
        print(json.dumps(report, indent=2))
        return int(bool(report["mismatches"]))
    elif args.reference and args.config:
        report = parity(json.loads(args.config.read_bytes()), args.reference.resolve())
        print(json.dumps(report, indent=2))
        return int(not (report["identical_tokens"] and report["identical_logits"]))
    elif args.stability:
        report = stability([json.loads(path.read_bytes()) for path in args.stability])
    else:
        if not args.config or not args.out:
            p.error("Provide --config and --out, or --stability with three measurements")
        rows = suite.measure(args.config, args.out, expected_model=MODEL, validate_launch=validate_launch)
        report = suite.summarize(rows)
        cfg = json.loads(args.config.read_bytes())
        if Path(cfg["exe"]).name == "pedal-deepseek.exe":
            for attempt in range(10):
                try:
                    report["decode"] = account(rows, Path(cfg["log"]).read_text(encoding="utf-8", errors="replace"))
                    break
                except ValueError:
                    if attempt == 9:
                        raise
                    time.sleep(0.1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
