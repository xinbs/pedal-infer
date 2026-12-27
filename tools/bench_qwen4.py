"""Compare Qwen4 decode speed and answer checks on a running loopback server."""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import time


SQL_PROMPT = """Write one SQLite query. Return SQL only. Tables:
customers(id INTEGER PRIMARY KEY, name TEXT)
orders(id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT)
order_items(order_id INTEGER, qty INTEGER, unit_price_cents INTEGER)
refunds(id INTEGER PRIMARY KEY, order_id INTEGER, amount_cents INTEGER)

Return exactly customer_id, name, paid_order_count, net_cents, one row for each customer, sorted by customer_id. Count all paid orders including paid orders with no items. Treat an order's gross amount as the sum of qty * unit_price_cents, and subtract every refund on paid orders, once per refund. Ignore all other orders and their items and refunds. Missing items and refunds contribute zero. A refund-only paid order can make the net negative. Customers with no paid orders must still appear with zero count and zero net. Use only the four tables above."""

OPS_PROMPT = """你在检查一张虚构的离线任务日表。按以下规则输出一个 JSON 对象，除此之外不输出任何文字。
- 字段 latest_final_by_date 为字典，键为日期，值为该日期最新一条 FINAL 记录的 ratio_bps。PENDING 记录永远忽略。ratio_bps = floor(10000 * success / total)。total=0 时用 null。
- 字段 first_breach 为首次 ratio_bps 严格小于 9800 的日期，若都不符合则用 null。
- 字段 recovered_on 为首次 breach 之后第一条满足 ratio_bps >= 9800 的日期，若没有则用 null。null 不参加比较。
- 字段 min_ratio_bps 为全部非 null 值的最小值，字段 min_date 为该最小值的最早日期。
各行故意乱序，时间都在同一时区。字段依次为日期、更新时间、状态、success、total。

2026-10-05,09:00,FINAL,490,500
2026-10-03,18:45,PENDING,250,250
2026-10-02,17:06,FINAL,0,0
2026-10-04,08:34,FINAL,980,1000
2026-10-01,08:03,FINAL,1001,1002
2026-10-06,20:15,PENDING,1,100
2026-10-03,12:40,FINAL,196,201
2026-10-05,16:20,FINAL,489,500
2026-10-04,22:01,PENDING,1,1000
2026-10-06,14:30,FINAL,391,400
2026-10-01,21:15,FINAL,980,1000
2026-10-03,08:00,FINAL,198,201"""

EXPECTED_OPS = {
    "latest_final_by_date": {
        "2026-10-01": 9800, "2026-10-02": None, "2026-10-03": 9751,
        "2026-10-04": 9800, "2026-10-05": 9780, "2026-10-06": 9775,
    },
    "first_breach": "2026-10-03", "recovered_on": "2026-10-04",
    "min_ratio_bps": 9751, "min_date": "2026-10-03",
}

SQL_SCHEMA = """
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT);
CREATE TABLE order_items(order_id INTEGER, qty INTEGER, unit_price_cents INTEGER);
CREATE TABLE refunds(id INTEGER PRIMARY KEY, order_id INTEGER, amount_cents INTEGER);
"""
SQL_CASES = [
    {
        "name": "multiple_items_and_refunds",
        "customers": [(1, "A"), (2, "A"), (3, "C")],
        "orders": [(10, 1, "paid"), (11, 1, "paid"), (12, 1, "pending"), (13, 3, "paid")],
        "order_items": [(10, 2, 100), (10, 1, 150), (11, 1, 200), (12, 20, 1000)],
        "refunds": [(1, 10, 50), (2, 10, 30), (3, 12, 50), (4, 13, 20)],
        "expected": [(1, "A", 2, 470), (2, "A", 0, 0), (3, "C", 1, -20)],
    },
    {
        "name": "same_value_rows_and_missing_children",
        "customers": [(3, "Z"), (2, "Y"), (1, "Y")],
        "orders": [(1, 1, "paid"), (2, 1, "paid"), (3, 2, "void"), (4, 3, "paid")],
        "order_items": [(1, 1, 100), (1, 1, 100), (3, 9, 100)],
        "refunds": [(1, 1, 10), (2, 1, 10), (3, 4, 110)],
        "expected": [(1, "Y", 2, 180), (2, "Y", 0, 0), (3, "Z", 1, -110)],
    },
    {
        "name": "no_orders",
        "customers": [(7, "N")], "orders": [], "order_items": [], "refunds": [],
        "expected": [(7, "N", 0, 0)],
    },
]


def request(session, base, model, prompt, high, limit):
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 42, "max_tokens": limit,
        "reasoning_effort": "high" if high else "none", "chat_template_kwargs": {"enable_thinking": high},
        "stream": True, "stream_options": {"include_usage": True},
    }
    parts, reasoning = [], []
    first_token = first_answer = finish = usage = timings = None
    started = time.perf_counter()
    with session.post(base + "/v1/chat/completions", json=payload, stream=True,
                      timeout=180, allow_redirects=False) as response:
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                break
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                thought = delta.get("reasoning_content") or ""
                if first_token is None and (content or thought):
                    first_token = time.perf_counter() - started
                if first_answer is None and content:
                    first_answer = time.perf_counter() - started
                parts.append(content)
                reasoning.append(thought)
                finish = choice.get("finish_reason") or finish
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
        else:
            raise ValueError("incomplete response stream")
    if not timings or not finish or not usage or first_token is None or first_answer is None:
        raise ValueError("missing answer, usage or timings")
    return {
        "request": payload, "answer": "".join(parts), "reasoning": "".join(reasoning),
        "elapsed_s": time.perf_counter() - started, "first_token_s": first_token,
        "first_answer_s": first_answer, "finish_reason": finish, "usage": usage, "timings": timings,
    }


def score_sql(answer):
    statement = re.sub(r"^\s*```(?:sql)?\s*\n|\n\s*```\s*$", "", answer.strip(), flags=re.IGNORECASE)
    results = []
    if not re.match(r"(?i)^(SELECT|WITH)\b", statement):
        return {"passed": 0, "total": len(SQL_CASES), "error": "No single SELECT/WITH query found"}
    for case in SQL_CASES:
        with closing(sqlite3.connect(":memory:")) as database:
            database.executescript(SQL_SCHEMA)
            for table in ("customers", "orders", "order_items", "refunds"):
                values = case[table]
                if values:
                    params = ", ".join("?" for _ in values[0])
                    database.executemany(f"INSERT INTO {table} VALUES ({params})", values)
            database.execute("PRAGMA query_only = ON")
            permitted = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
            database.set_authorizer(lambda op, *_: sqlite3.SQLITE_OK if op in permitted else sqlite3.SQLITE_DENY)
            deadline = time.monotonic() + 1
            database.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            try:
                cursor = database.execute(statement)
                rows = cursor.fetchmany(len(case["expected"]) + 1)
                columns = [column[0] for column in cursor.description]
                passed = rows == case["expected"] and columns == ["customer_id", "name", "paid_order_count", "net_cents"]
                results.append({"name": case["name"], "passed": passed, "columns": columns, "rows": rows, "expected": case["expected"]})
            except sqlite3.Error as error:
                results.append({"name": case["name"], "passed": False, "error": str(error)})
    return {"passed": sum(row["passed"] for row in results), "total": len(results), "cases": results}


def score_ops(answer):
    try:
        actual = json.loads(answer)
    except json.JSONDecodeError as error:
        return {"passed": 0, "total": len(EXPECTED_OPS), "error": str(error), "expected": EXPECTED_OPS}
    fields = {
        name: isinstance(actual, dict) and name in actual
        and json.dumps(actual[name], sort_keys=True) == json.dumps(expected, sort_keys=True)
        for name, expected in EXPECTED_OPS.items()
    }
    return {
        "passed": sum(fields.values()), "total": len(fields), "fields": fields,
        "exact": isinstance(actual, dict) and actual.keys() == EXPECTED_OPS.keys() and all(fields.values()),
        "expected": EXPECTED_OPS,
    }


TASKS = [
    ("warmup", "用中文简单介绍一下自行车变速器的用途。", False, 128),
    ("zh", "给第一次接触大模型的读者写一篇约700字的中文科普文，解释混合专家模型为何只激活部分参数、"
           "显存不足时哪些环节会变慢。用一个具体例子说明，直接给出正文。", False, 512),
    ("code", "Write a complete Python implementation of a TTL cache with an LRU size limit, "
             "monotonic clock injection and three unittest test cases. Use standard library only. "
             "Return only code.", False, 512),
    ("sql", SQL_PROMPT, True, 2048),
    ("json", OPS_PROMPT, True, 2048),
]


def rate(rows):
    return 1000 * sum(r["predicted_n"] for r in rows) / sum(r["predicted_ms"] for r in rows)


def summarize(rows):
    expected = [(i, name, high, cap) for i in (1, 2) for name, _, high, cap in TASKS[1:]]
    if len(rows) != len(expected):
        raise ValueError("expected two complete rounds")
    for row, (i, name, high, cap) in zip(rows, expected):
        if (row["run"], row["task"], row["high"]) != (i, name, high):
            raise ValueError("unexpected task order or reasoning mode")
        n, ms = row["predicted_n"], row["predicted_ms"]
        if (not isinstance(n, int) or not 0 < n <= cap or not math.isfinite(ms) or ms <= 0
                or row["finish"] not in ("length", "stop") or row["answer_chars"] <= 0
                or bool(row["reason_chars"]) != high or not math.isfinite(row["ttft"])
                or row["ttft"] < 0 or (row["finish"] == "length" and n != cap)):
            raise ValueError(f"incomplete timing or answer on {i}/{name}")
        if high and (row["finish"] != "stop" or row["score"] != {"sql": "3/3", "json": "5/5"}[name]):
            raise ValueError(f"answer check failed on {i}/{name}")
    return {
        "tokens": sum(r["predicted_n"] for r in rows),
        "decode_ms": sum(r["predicted_ms"] for r in rows),
        "tps": rate(rows),
        "by_task": {r["task"]: rate([s for s in rows if s["task"] == r["task"]]) for r in rows},
        "round_tps": [rate(rows[:4]), rate(rows[4:])],
        "median_ttft_s": statistics.median(r["ttft"] for r in rows),
        "capped": [f"{r['run']}/{r['task']}" for r in rows if r["finish"] == "length"],
    }


def launch_info(cfg):
    """Identify a local cold start without copying private paths into results."""
    log = Path(cfg["log"]) if cfg.get("log") else None
    if not log or not log.is_file():
        return {}
    start = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if " engine started: " in line:
                start = line
    if not start or f" engine started: {cfg.get('exe')} " not in start:
        return {}
    settings = {k: v for k, v in cfg.items() if k not in ("log", "port")}
    key = json.dumps([settings, TASKS], sort_keys=True).encode()
    return {"settings_id": hashlib.sha256(key).hexdigest(),
            "launch_id": hashlib.sha256(start.encode()).hexdigest()}


def transfer_metrics(log, requests, count):
    """Count planned host reads, excluding warmup and supplementary questions."""
    result = {}
    split = re.findall(r"pedal-qwen4: split T=(\d+) bytes=1703936 cut=1114112 blocks=(\d+)", log)
    if split:
        result["split_windows"] = sorted({int(t) for t, _ in split})
        result["split_blocks"] = int(split[0][1])
    if "pedal-qwen4: reuse active" not in log:
        return result
    checked = re.findall(r"pedal-qwen4: reuse checked=(\d+) bytes=(\d+)", log)
    stats = re.findall(r"pedal-qwen4: reuse demand=(\d+) hits=(\d+) filled=(\d+) bypass=(\d+) "
                       r"full=(\d+) bytes=(\d+) saved=(\d+)", log)
    if (not checked or any(not int(n) or int(size) != int(n) * 1703936 for n, size in checked)
            or len(stats) != requests or "reuse byte verification failed" in log):
        raise ValueError("missing or incomplete Qwen4 reuse verification")
    demand = saved = groups = reused = admissions = filled_requests = 0
    for i, row in enumerate(stats):
        n, hits, filled, bypass, full, size, avoided = map(int, row)
        if n != hits + filled + bypass + full or n * 1703936 != size or hits * 1703936 != avoided:
            raise ValueError("invalid Qwen4 reuse counters")
        filled_requests += int(filled > 0)
        if not 1 <= i < count:
            continue
        groups += n
        reused += hits
        admissions += bypass
        demand += size
        saved += avoided
    if len(checked) > filled_requests:
        raise ValueError("more Qwen4 readbacks than requests with fills")
    if not demand:
        raise ValueError("Qwen4 reuse enabled without eligible transfers")
    return dict(result, reuse_verified_bytes=sum(int(size) for _, size in checked), planned_bytes=demand,
                reuse_readbacks=len(checked), reuse_filled_requests=filled_requests,
                planned_groups=groups, reused_groups=reused, bypass_groups=admissions,
                reused_bytes=saved, reused_pct=100 * saved / demand)


def arena_metrics(log):
    """Require the same PLE table and an actual 2 MiB arena between both records."""
    begin = "pedal-qwen4: PLE lock deferred"
    end = "pedal-qwen4: PLE table locked in RAM after arena"
    if begin not in log and end not in log:
        return {}
    shape = r" rows=(\d+) bytes=(\d+) format=(\S+)"
    deferred = re.search(re.escape(begin) + shape, log)
    locked = re.search(re.escape(end) + shape + r" seconds=(\d+\.\d+)", log)
    pages = re.search(r"expert arena: [^\n]*large pages \(2097152 B,", log)
    if (not deferred or not locked or not pages or log.count(begin) != 1
            or log.count("PLE table locked in RAM") != 1 or "PLE table lock given back" in log
            or not deferred.end() < pages.start() < locked.start()
            or deferred.groups() != locked.groups()[:3] or not int(locked[1]) or not int(locked[2])):
        raise ValueError("invalid Qwen4 arena order, page size or PLE lock")
    return dict(arena_first=True, ple_rows=int(locked[1]), ple_bytes=int(locked[2]),
                ple_format=locked[3], ple_lock_seconds=float(locked[4]))


def lane_metrics(log, count):
    """Use only complete five-lane intervals inside the timed requests."""
    periods = log.split("strata decode timing: ")
    line = (r"pedal-qwen4: lane=(\d+) batches=(\d+) gu=(\d+) down=(\d+) "
            r"ticks=(\d+) wait=(\d+) first=(\d+(?:,\d+){8})")
    blocks = {}
    for period in periods[1:count]:
        for lane, batch, gu, down, ticks, wait, first in re.findall(line, period):
            bucket = blocks.setdefault(int(batch), {})
            if int(lane) in bucket:
                raise ValueError("duplicate lane snapshot")
            bucket[int(lane)] = list(map(int, (gu, down, ticks, wait, *first.split(","))))
    if not blocks:
        if "pedal-qwen4: lane=" in log:
            raise ValueError("no complete timed lane snapshots")
        return None
    ends = sorted(k for k, v in blocks.items() if set(v) == set(range(5)))
    if len(ends) < 2:
        raise ValueError("insufficient lane snapshots")
    lanes = []
    for i in range(5):
        before, after = blocks[ends[0]][i], blocks[ends[-1]][i]
        gu, down, ticks, wait, *hist = [b - a for a, b in zip(before, after)]
        if min(gu, down, ticks, sum(hist)) <= 0 or not 0 <= wait <= ticks or min(hist) < 0:
            raise ValueError("invalid lane counts")
        lanes.append(dict(lane=i, gu_rows=gu, down_rows=down, ticks=ticks, wait_ticks=wait,
                          wait_pct=100 * wait / ticks, first_read_ticks_histogram=hist,
                          weight_bytes=gu * 2176 + down * 288))
    total = sum(q["weight_bytes"] for q in lanes)
    for lane in lanes:
        lane["share_pct"] = lane["weight_bytes"] * 100 / total
    return dict(lanes=lanes, start_batch=ends[0], end_batch=ends[-1],
                wait_pct=100 * sum(q["wait_ticks"] for q in lanes) / sum(q["ticks"] for q in lanes),
                share_span_pct_points=100 * (max(q["weight_bytes"] for q in lanes)
                                             - min(q["weight_bytes"] for q in lanes)) / total)


def engine_metrics(rows, log):
    """Join one fresh engine log to timed requests, excluding warmup and extra QA."""
    starts = [s for s in log.splitlines(keepends=True) if " engine started: " in s]
    if len(starts) != 1 or not rows or any(
            r.get("launch_id") != hashlib.sha256(starts[0].encode()).hexdigest() for r in rows):
        raise ValueError("need one matching engine launch")
    timings = re.findall(r"decode timing: (\d+) windows, .*?GPU-reach wait ([\d.]+).*? CPU ([\d.]+)\]", log)
    hits = re.findall(r"decode expert cache hit rate: .*?\((\d+) hits / (\d+) lookups\); "
                      r"(\d+) more read .*? of all (\d+) routed\)", log)
    tokens = re.findall(r"strata serve: prompt .*?, (\d+) generated in ", log)
    count = len(rows) + 1
    if (len(tokens) not in (count, count + 6) or len(tokens) != len(timings) or len(tokens) != len(hits)
            or list(map(int, tokens[1:count])) != [r["predicted_n"] for r in rows]):
        raise ValueError("expected a fresh STRATA_DECODE_TIMING=1 log with one warmup and matching requests")
    measured = [(int(w), float(wait), float(cpu)) for w, wait, cpu in timings[1:count]]
    phases = re.findall(r"decode timing: .*?verify ([\d.]+) .*?\+ draft ([\d.]+) ", log)
    drafts = re.findall(r"strata serve: prompt .*?drafts accepted (\d+) of (\d+)", log)
    if any(values and len(values) != len(tokens) for values in (phases, drafts)):
        raise ValueError("incomplete verify or draft statistics")
    if any(int(accepted) > int(proposed) for accepted, proposed in drafts):
        raise ValueError("invalid draft counters")

    def phase_metrics(indices, steps):
        resident, lookups, pcie, routed = [
            sum(int(hits[i + 1][field]) for i in indices) for field in range(4)
        ]
        if not routed or not lookups or resident > lookups or lookups + pcie != routed:
            raise ValueError("invalid expert counters")
        result = {
            "cache_hit_pct": 100 * resident / lookups,
            "resident_pct_all_routes": 100 * resident / routed,
            "pcie_pct_all_routes": 100 * pcie / routed,
            "cpu_pct_all_routes": 100 * (lookups - resident) / routed,
        }
        if phases:
            for field, name in enumerate(("verify", "draft")):
                total = sum(measured[i][0] * float(phases[i + 1][field]) for i in indices)
                result[name + "_ms_per_window"] = total / steps
        if drafts:
            for field, name in enumerate(("drafts_accepted", "drafts_proposed")):
                result[name] = sum(int(drafts[i + 1][field]) for i in indices)
        return result

    per_layer = re.findall(r"decode timing: [^\n]*?per layer-window: CPU experts ([\d.]+) ", log)
    if per_layer and len(per_layer) != len(tokens):
        raise ValueError("incomplete CPU expert counts")
    windows = sum(w for w, _, _ in measured)
    if any(not w for w, _, _ in measured):
        raise ValueError("invalid window or expert counters")
    # Use observed windows per round. A change in verified tokens per
    # window affects TPS even when CPU and GPU time stay constant.
    rounds = []
    for run in (1, 2):
        indices = [i for i, row in enumerate(rows) if row.get("run") == run]
        if not indices:
            continue
        steps = sum(measured[i][0] for i in indices)
        rounds.append({
            "run": run, "windows": steps,
            **phase_metrics(indices, steps),
            "tokens_per_window": sum(rows[i]["predicted_n"] for i in indices) / steps,
            "decode_ms_per_window": sum(rows[i]["predicted_ms"] for i in indices) / steps,
            "gpu_wait_ms_per_window": sum(measured[i][0] * measured[i][1] for i in indices) / steps,
            "cpu_ms_per_window": sum(measured[i][0] * measured[i][2] for i in indices) / steps,
        })
        if per_layer:
            # Logs round each per-layer mean to two decimals. This is work
            # per unit time including waits, not a measured DRAM rate.
            experts = sum(measured[i][0] * float(per_layer[i+1]) for i in indices) / steps
            rounds[-1]["approx_cpu_experts_per_layer"] = experts
            if experts:
                rounds[-1]["approx_cpu_us_per_expert"] = rounds[-1]["cpu_ms_per_window"] * 1000 / (40 * experts)
    slots = re.search(r"expert cache (\d+) slots,", log)
    free = re.search(r"(\d+) MiB of VRAM free with everything loaded", log)
    pool = re.search(r"(\d+) pool workers on logical processors ([\d,]+), the host thread on (\d+)", log)
    share = re.search(r"CpuMoeMissPool: active .*?pcie_frac=([\d.]+), calib=off", log)
    four = re.search(r"pedal-qwen4: four workers mode=(\d+) tiles=(\d+)", log)
    five = "pedal-qwen4: five-slice L3 prefetch active" in log
    packed = "pedal-qwen4: packed IQ4_XS active" in log
    paired = "pedal-qwen4: paired Q4_K active" in log
    staged = sorted({int(t) for t in re.findall(r"pedal-qwen4: staged rows T=(\d+)", log)})
    if (packed or paired or staged) and (
            not four or int(four[1]) != 3 or any(t < 2 or t > 5 for t in staged)
            or "pedal-qwen4: mapped verify" in log):
        raise ValueError("unexpected Qwen4 vector or staging path")
    early = sorted({int(t) for t in re.findall(r"pedal-qwen4: overlapped rows T=(\d+)", log)})
    hints = "pedal-qwen4: cancellable L3 hints active" in log
    router = hints or "pedal-qwen4: cancellable router active" in log
    decoded = sorted({int(nt) for nt in re.findall(r"pedal-qwen4: IQ4_XS decode nt=(\d+)", log)})
    aligned = "pedal-qwen4: aligned Q4_K active" in log
    if decoded or aligned:
        if (not four or four.groups() != ("3", "10") or not staged or early or router
                or any(nt < 1 or nt > 5 for nt in decoded)
                or packed == (1 in decoded) or paired == aligned or "pedal-qwen4: lane=" in log):
            raise ValueError("inconsistent Qwen4 ten-tile decode path")
    if (early or router) and (not (staged and packed and paired) or not set(early).issubset(staged)):
        raise ValueError("inconsistent Qwen4 bandwidth path")
    if four or five:
        expected = {1: 0, 2: 8, 3: 8, 6: 16, 7: 16}
        if (four and int(four[2]) in (5, 10) and (packed or 1 in decoded)
                and (paired or aligned) and staged and not (router or early)):
            expected[3] = int(four[2])
        if (not four or not pool or pool.groups() != ("4", "14,16,18,20", "22")
                or expected.get(int(four[1])) != int(four[2]) or bool(int(four[1]) & 1) != five):
            raise ValueError("inconsistent Qwen4 four-worker execution")
    return {
        "windows": windows,
        "four_mode": int(four[1]) if four else 0,
        "tiles_per_expert": int(four[2]) if four else 0,
        "lane_trace": lane_metrics(log, count),
        "five_slice_l3": five,
        "packed_iq4_xs": packed,
        "paired_q4_k": paired,
        "decoded_token_counts": decoded,
        "aligned_q4_k": aligned,
        "staged_windows": staged,
        "early_rows_windows": early,
        "bandwidth_prefetch": hints,
        "cancellable_router": router,
        "pool_workers": int(pool[1]) if pool else None,
        "pool_cores": list(map(int, pool[2].split(","))) if pool else None,
        "host_core": int(pool[3]) if pool else None,
        "fixed_pcie_frac": float(share[1]) if share else None,
        **phase_metrics(range(len(measured)), windows),
        "merge_windows": sorted({int(t) for t in re.findall(r"pedal-qwen4: mapped verify T=(\d+)", log)}),
        "mtp_tail": "pedal-qwen4: greedy MTP tail enabled" in log,
        "rounds": rounds,
        "gpu_wait_ms_per_window": sum(w * wait for w, wait, _ in measured) / windows,
        "cpu_ms_per_window": sum(w * cpu for w, _, cpu in measured) / windows,
        "large_pages_2m": "large pages (2097152 B" in log,
        "ple_locked": "PLE table locked in RAM" in log and "PLE table lock given back" not in log,
        "actual_slots": int(slots[1]) if slots else None,
        "loaded_free_mib": int(free[1]) if free else None,
        **arena_metrics(log),
        **transfer_metrics(log, len(tokens), count),
    }


def stability(groups):
    if len(groups) != 3:
        raise ValueError("expected three cold starts")
    summaries = [summarize(rows) for rows in groups]
    rows = [r for group in groups for r in group]
    configs = {r.get("settings_id") for r in rows}
    launches = [{r.get("launch_id") for r in group} for group in groups]
    if len(configs) != 1 or not all(configs):
        raise ValueError("missing or mismatched settings")
    if (any(len(ids) != 1 or not all(ids) for ids in launches)
            or len(set.union(*launches)) != 3):
        raise ValueError("expected three distinct engine launches")
    rates = [s["tps"] for s in summaries]
    rounds = [v for s in summaries for v in s["round_tps"]]
    first, second = (rate([row for row in rows if row["run"] == i]) for i in (1, 2))
    return {"tps": rate(rows), "start_tps": rates, "round_tps": rounds,
            "start_range_tps": max(rates) - min(rates),
            "start_stddev_tps": statistics.pstdev(rates),
            "round_range_tps": [max(series) - min(series) for series in (rounds[::2], rounds[1::2])],
            "min_round_tps": min(rounds),
            "first_round_tps": first, "second_round_tps": second,
            "second_round_change_pct": 100 * (second / first - 1),
            "tokens": sum(s["tokens"] for s in summaries),
            "median_ttft_s": statistics.median(r["ttft"] for r in rows),
            "all_starts_over_150": min(rates) > 150,
            "all_rounds_over_150": min(rounds) > 150,
            "all_starts_over_160": min(rates) > 160,
            "all_rounds_over_160": min(rounds) > 160,
            "all_starts_over_180": min(rates) > 180,
            "all_rounds_over_180": min(rounds) > 180}


def measure(config, output, quality=False, *, expected_model="qwen4-35b-a3b-ud-iq4_xs",
            validate_launch=None):
    import requests

    cfg = json.loads(config.read_bytes())
    base = f"http://127.0.0.1:{int(cfg['port'])}"
    rows = []
    digests = []
    if quality:
        for path in (output.with_suffix(".quality.json"), output.with_suffix(".hashes.json")):
            if path == output or path.exists():
                raise FileExistsError(path)

    def ask(*args):
        response = request(*args)
        if quality:
            digests.append(response_digest(response))
        return response

    with requests.Session() as session, output.open("x", encoding="utf-8") as stream:
        session.trust_env = False
        response = session.get(base + "/v1/models", timeout=15, allow_redirects=False)
        response.raise_for_status()
        model = response.json()["data"][0]["id"]
        if model.lower() != expected_model:
            raise ValueError(f"unexpected model {model}")
        launch = launch_info(cfg)
        annotations = validate_launch(session, base, cfg, launch) if validate_launch else {}
        for i in (1, 2):
            for name, prompt, high, limit in TASKS:
                if i == 2 and name == "warmup":
                    continue
                r = ask(session, base, model, prompt, high, limit)
                if name == "warmup":
                    continue
                score = None
                if high:
                    check = (score_sql if name == "sql" else score_ops)(r["answer"])
                    score = f"{check['passed']}/{check['total']}"
                    if not check.get("exact", True):
                        score = "unexpected JSON"
                row = dict(run=i, task=name, high=high, ttft=r["first_token_s"],
                           answer_s=r["first_answer_s"], elapsed=r["elapsed_s"],
                           finish=r["finish_reason"], score=score, answer_chars=len(r["answer"]),
                           reason_chars=len(r["reasoning"]), **r["timings"], **launch)
                if validate_launch:
                    row.update(annotations)
                    row["digest"] = response_digest(r)
                rows.append(row)
                print(i, name, row["predicted_n"], round(rate([row]), 2), row["finish"], score, flush=True)
        if validate_launch:
            validate_launch(session, base, cfg, launch)
        json.dump(rows, stream, indent=2)
        if quality:
            if __package__:
                from .qwen4_quality import check
            else:
                from qwen4_quality import check
            scores = check(session, base, model, ask)
            with output.with_suffix(".quality.json").open("x", encoding="utf-8") as checks:
                json.dump(scores, checks, indent=2)
            with output.with_suffix(".hashes.json").open("x", encoding="utf-8") as hashes:
                json.dump(digests, hashes, indent=2)
            print("quality", scores)
    return rows


def response_digest(response):
    """Compare exact responses without storing the generated text."""
    result = {key: hashlib.sha256(response[key].encode("utf-8")).hexdigest()
              for key in ("answer", "reasoning")}
    return dict(result, finish=response["finish_reason"], n=response["timings"]["predicted_n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="existing results or server config with --run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, metavar="RESULTS", help="benchmark and save timings")
    parser.add_argument("--quality", action="store_true", help="run extra answer checks after --run")
    mode.add_argument("--engine-log", type=Path, help="summarize a fresh timed engine log with saved results")
    mode.add_argument("--series", nargs=2, type=Path, metavar=("SECOND", "THIRD"),
                      help="compare three recorded cold starts, starting with file")
    args = parser.parse_args()
    if args.quality and not args.run:
        parser.error("--quality requires --run")
    if args.series:
        result = stability([json.loads(p.read_bytes()) for p in [args.file, *args.series]])
        print(json.dumps(result, indent=2))
        return
    rows = measure(args.file, args.run, args.quality) if args.run else json.loads(args.file.read_bytes())
    report = summarize(rows)
    if args.engine_log:
        report["engine"] = engine_metrics(rows, args.engine_log.read_text(encoding="utf-8", errors="replace"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
