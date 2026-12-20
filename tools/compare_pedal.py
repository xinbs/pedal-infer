"""Compare two serial server runs captured with IQ3_TEST_IDS=1. Never print text or IDs."""
import argparse
import itertools
from pathlib import Path
import re


DONE = re.compile(rb"^\[strata\] done: (\d+) tokens? .*?\((\w+), cancel=False\)")


def requests(lines):
    tokens = []
    completed = []
    for raw in lines:
        line = raw.strip()
        if line.startswith(b"IQ3_TEST_TOKEN"):
            match = re.fullmatch(rb"IQ3_TEST_TOKEN (\d+)", line)
            if not match:
                raise ValueError("Invalid diagnostic token line")
            tokens.append(int(match[1]))
        elif line.startswith(b"[strata] done:"):
            match = DONE.match(line)
            if not match or not tokens or len(tokens) != int(match[1]):
                raise ValueError("Cancelled request, missing IDs or inconsistent token count")
            completed.append((tokens, match[2]))
            tokens = []
    if tokens or not completed:
        raise ValueError("Incomplete trace or no completed requests")
    return completed


def differences(reference, candidate):
    for index, (a, b) in enumerate(itertools.zip_longest(reference, candidate), 1):
        if a is None or b is None:
            yield index, "missing request"
        elif a[0] != b[0]:
            pos = next(i for i, (left, right) in enumerate(itertools.zip_longest(a[0], b[0]), 1)
                       if left != right)
            yield index, f"first mismatch at token {pos} (lengths {len(a[0])} and {len(b[0])})"
        elif a[1] != b[1]:
            yield index, "different engine stop reason"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    try:
        with args.reference.open("rb") as left, args.candidate.open("rb") as right:
            ref, test = requests(left), requests(right)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    mismatches = list(differences(ref, test))
    for index, message in mismatches:
        print(f"Request {index} - {message}")
    print(f"{len(ref)} reference requests, {len(test)} candidate requests, {len(mismatches)} differences")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
