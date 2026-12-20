from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_pedal import differences, requests


def trace(*ids, stop="stop"):
    return [f"IQ3_TEST_TOKEN {i}\n".encode() for i in ids] + [
        f"[strata] done: {len(ids)} tokens in 1 s (1 tok/s) ({stop}, cancel=False)\n".encode()]


class CompareTest(unittest.TestCase):
    def test_identical(self):
        a = requests(trace(4, 7) + trace(10))
        self.assertEqual(list(differences(a, a)), [])

    def test_per_request(self):
        a = requests(trace(4, 7) + trace(10) + trace(1))
        b = requests(trace(4, 7, 8) + trace(10, stop="length"))
        changes = list(differences(a, b))
        self.assertEqual([i for i, _ in changes], [1, 2, 3])
        self.assertIn("token 3", changes[0][1])
        self.assertIn("stop reason", changes[1][1])

    def test_reject_incomplete_or_corrupt(self):
        for lines in ([], trace(4)[:-1], trace(4)[1:], trace(4, 8)[1:], [b"IQ3_TEST_TOKEN a"]):
            with self.assertRaises(ValueError):
                requests(lines)


if __name__ == "__main__":
    unittest.main()
