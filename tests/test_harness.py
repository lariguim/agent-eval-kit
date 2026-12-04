"""Tests for the eval kit. Run: python3 -m unittest discover -s tests -v"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_harness import cost_of, looks_close, matches, normalize, split_cases  # noqa: E402


class TestGrading(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("Refund, please!"), "refund please")

    def test_matches_expected_and_accepted(self):
        self.assertTrue(matches("I open a refund request", {"expected": "I open a refund request."}))
        self.assertTrue(matches("I locate the invoice and send the pdf",
                                {"expected": "send the pdf", "accepted": ["I locate the invoice and send the pdf"]}))
        self.assertFalse(matches("I close the ticket", {"expected": "I open a refund request"}))

    def test_silent_error_heuristic(self):
        case = {"expected": "I locate the invoice and send the pdf"}
        self.assertTrue(looks_close("I locate the invoice and send the file", case))
        self.assertFalse(looks_close("i am not sure how to handle this", case))
        self.assertFalse(looks_close("", case))

    def test_cost_uses_cached_tokens(self):
        pricing = {"input": 0.30, "cached_input": 0.003, "output": 1.20}
        usage = {"input_tokens": 1_000_000, "cached_tokens": 1_000_000, "output_tokens": 0}
        self.assertAlmostEqual(cost_of(usage, pricing), 0.003, places=6)

    def test_split_is_stable_for_same_seed(self):
        cases = [{"id": f"c{i}", "input": "x"} for i in range(10)]
        self.assertEqual(split_cases(cases, 0.3, 7), split_cases(cases, 0.3, 7))
        self.assertEqual(len(split_cases(cases, 0.3, 7)), 3)


class TestCLI(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "eval_harness.py"), *args],
                              capture_output=True, text=True, timeout=180)

    def test_mock_on_example_cases(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.json"
            result = self._run("--cases", str(ROOT / "example-cases.jsonl"), "--mode", "mock",
                               "--repeat", "2", "--output", str(out))
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(out.read_text())
            self.assertEqual(data["overall"]["cases"], 12)
            self.assertIn("cost_per_success_usd", data["overall"])

    def test_fail_under_returns_one(self):
        result = self._run("--cases", str(ROOT / "example-cases.jsonl"), "--mode", "mock", "--fail-under", "1.01")
        self.assertEqual(result.returncode, 1)

    def test_repeat_measures_stability(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.json"
            self._run("--cases", str(ROOT / "example-cases.jsonl"), "--mode", "mock", "--repeat", "3",
                      "--output", str(out))
            data = json.loads(out.read_text())
            self.assertEqual(data["repeat"], 3)
            self.assertIsNotNone(data["overall"]["accuracy_stddev"])

    def test_missing_file_exits_nonzero(self):
        self.assertNotEqual(self._run("--cases", "/nope.jsonl").returncode, 0)


if __name__ == "__main__":
    unittest.main()
