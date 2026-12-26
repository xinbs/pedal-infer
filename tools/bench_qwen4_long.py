"""Replay one local dsh v4 Qwen4 text turn. Never dispatch the model's tool calls."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import requests

if __package__:
    from . import bench_qwen4, qwen4_quality
    from .pedal_qwen4 import MODEL
else:
    import bench_qwen4
    import qwen4_quality
    from pedal_qwen4 import MODEL


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def first_turn(records):
    """Reconstruct the first, text-only turn. No previous assistant/tool output."""
    messages = []
    header = context = None
    for event in records:
        typ = event["type"]
        data = event.get("data", {})
        if typ in ("system/message", "user/message"):
            message = data.get("message", data)
            role = typ.split("/")[0]
            blocks = message["content"]
            if not blocks or message.get("role") != role or any(b.get("type") != "text" for b in blocks):
                raise ValueError("only plain text system and user messages are supported")
            messages.append({"role": role, "content": "\n\n".join(b["text"] for b in blocks)})
        elif typ == "request/header":
            header = data["header"]
        elif typ == "request/context":
            context = data
        elif typ == "assistant/message":
            break
    else:
        raise ValueError("missing first reply")
    if not header or not context or not messages or messages[-1]["role"] != "user":
        raise ValueError("missing dsh request metadata")
    cfg = header["config"]
    for meta in (cfg, context):
        if meta.get("model") != MODEL or meta.get("provider") != "pedal-qwen4":
            raise ValueError("expected the local Pedal Qwen4 UD-IQ4_XS provider")
    if set(cfg) != {"provider", "model", "reasoningEffort", "maxTokens"}:
        raise ValueError("unsupported sampling or provider overrides")
    if cfg["reasoningEffort"] != "xhigh" or cfg["maxTokens"] != 32768:
        raise ValueError("expected dsh Xhigh and 32768 output budget")
    req = dict(model=MODEL, messages=messages, reasoning_effort="xhigh", max_tokens=32768,
               tools=[{"type": "function", "function": f} for f in header["tools"]],
               stream=True, stream_options={"include_usage": True})
    return req, data["usage"]["inputTokens"]


def read_turn(path):
    import zstandard

    with path.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed, read_across_frames=True) as reader:
            return first_turn(json.loads(line) for line in io.TextIOWrapper(reader, encoding="utf-8"))


def capture(lines):
    # Hash streamed text and reassemble function fragments by index, ignoring random call IDs.
    content = hashlib.sha256()
    reasoning = hashlib.sha256()
    calls = {}
    timings = finish = usage = None
    for line in lines:
        if not line.startswith(b"data: "):
            continue
        if line[6:] == b"[DONE]":
            break
        event = json.loads(line[6:])
        if event.get("error"):
            raise ValueError("inference error")
        timings = event.get("timings") or timings
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("expected a single completion")
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            content.update((delta.get("content") or "").encode())
            reasoning.update((delta.get("reasoning_content") or "").encode())
            for call in delta.get("tool_calls") or []:
                parts = calls.setdefault(call["index"], ["", ""])
                fn = call.get("function") or {}
                parts[0] += fn.get("name") or ""
                parts[1] += fn.get("arguments") or ""
    else:
        raise ValueError("incomplete event stream")
    if not timings or not usage or finish not in ("length", "stop", "tool_calls"):
        raise ValueError("missing completion or metrics")
    # The API completion count may include forced tokens at the reasoning boundary.
    # Use the engine's decoded count/time rate for comparisons.
    fields = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
              "predicted_per_second", "draft_n", "draft_n_accepted")
    metrics = {k: timings[k] for k in fields}
    if (metrics["predicted_ms"] <= 0 or metrics["predicted_n"] <= 0
            or not metrics["predicted_per_second"] or metrics["predicted_per_second"] <= 0
            or not 0 <= metrics["draft_n_accepted"] <= metrics["draft_n"]
            or metrics["predicted_n"] != usage["completion_tokens"]):
        raise ValueError("inconsistent timings")
    return dict(metrics, finish=finish, answer_hash=content.hexdigest(), thought_hash=reasoning.hexdigest(),
                calls_hash=digest(calls), call_count=len(calls),
                tps=metrics["predicted_per_second"],
                acceptance=metrics["draft_n_accepted"] / metrics["draft_n"] if metrics["draft_n"] else None)


def measure(session, port, req, expected, seed=None, limit=None):
    base = f"http://127.0.0.1:{port}/v1/"
    status = session.get(base + "status", timeout=5, allow_redirects=False).json()
    if status["model"] != MODEL or not status["loaded"] or status["activity"]["in_flight"]:
        raise ValueError("requires an idle, loaded Qwen4 server")
    req = dict(req)
    if seed is not None:
        if seed < 1:
            raise ValueError("seed must be positive")
        req["seed"] = seed
    if limit is not None:
        if not 1 <= limit <= req["max_tokens"]:
            raise ValueError("invalid screening limit")
        req["max_tokens"] = limit
    encoded = session.post(base + "tokenize", json=req, timeout=30, allow_redirects=False).json()
    if encoded["count"] != expected or len(encoded["tokens"]) != expected:
        raise ValueError("dsh prompt length mismatch")
    start = time.perf_counter()
    with session.post(base + "chat/completions", json=req, stream=True, timeout=240,
                      allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        result = capture(response.iter_lines())
    if result["cache_n"] or result["prompt_n"] != expected:
        raise ValueError("prompt cache reused or prompt changed, restart this test instance")
    return dict(result, elapsed=time.perf_counter() - start, seed=seed, limit=req["max_tokens"],
                input_hash=digest(encoded["tokens"]), input_n=expected, request_hash=digest(req))


def quality(session, port):
    """Run after the replay, on the same process. Keep no generated text."""
    outputs = []

    def checked_request(*args):
        row = bench_qwen4.request(*args)
        outputs.append(dict(thought=hashlib.sha256(row["reasoning"].encode()).hexdigest(),
                            answer=hashlib.sha256(row["answer"].encode()).hexdigest(),
                            finish=row["finish_reason"]))
        return row

    scores = qwen4_quality.check(session, f"http://127.0.0.1:{port}", MODEL, checked_request)
    return dict(scores=scores, outputs=outputs)


def quality_passed(qa):
    names = {name for name, _, _ in qwen4_quality.CASES}
    return (qa.get("scores") == dict.fromkeys(names, True)
            and len(qa.get("outputs", [])) == len(names)
            and all(row.get("finish") == "stop" and row.get("thought") and row.get("answer")
                    for row in qa["outputs"]))


def compare(control, candidate):
    if not control.get("seed") or any(control[k] != candidate[k] for k in
            ("seed", "limit", "input_hash", "input_n", "request_hash")):
        raise ValueError("comparison requires identical seeded requests and tokenized prompts")
    mismatches = [k for k in ("finish", "predicted_n", "thought_hash", "answer_hash", "calls_hash")
                  if control[k] != candidate[k]]
    if "quality" in control or "quality" in candidate:
        if not all(quality_passed(r.get("quality", {})) for r in (control, candidate)):
            mismatches.append("quality_scores")
        if control.get("quality", {}).get("outputs") != candidate.get("quality", {}).get("outputs"):
            mismatches.append("quality_outputs")
    return dict(mismatches=mismatches, control_tps=control["tps"], candidate_tps=candidate["tps"],
                matched_speedup_pct=None if mismatches else
                round((control["predicted_ms"] / candidate["predicted_ms"] - 1) * 100, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18740)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, help="shorter screening budget only")
    parser.add_argument("--compare", type=Path, help="result from the same seeded request")
    parser.add_argument("--quality", action="store_true", help="run exact-answer checks after timing")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new result path")
    with requests.Session() as session:
        session.trust_env = False
        result = measure(session, args.port, *read_turn(args.session), seed=args.seed, limit=args.limit)
        if args.quality:
            result["quality"] = quality(session, args.port)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"{result['predicted_n']} tokens, {result['tps']:.2f} TPS, {result['finish']}")
    if args.quality:
        print(json.dumps(result["quality"]["scores"]))
    if args.compare:
        comparison = compare(json.loads(args.compare.read_bytes()), result)
        print(json.dumps(comparison))
        if comparison["mismatches"]:
            raise SystemExit(1)
    if args.quality and not quality_passed(result["quality"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
