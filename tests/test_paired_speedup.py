import contextlib
import io
import json
import math
import os
import tempfile
import unittest

import paired_speedup as ps

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "..", "examples", "synthetic_runs.csv")


def pairs_with_ratios(*ratios):
    """Passing pairs with time B = 1000 ms and time A = ratio * 1000 ms."""
    return [ps.Pair(f"t:{i}", "1", r * 1000, 1000) for i, r in enumerate(ratios)]


class KnownExample(unittest.TestCase):
    # Ratios A/B: 4, 2.5, 0.8, 2. Their product is 16, so the geomean is 16 ** (1/4) = 2.
    # |log ratio| in increasing order: 0.8 (B slower, rank 1), 2 (rank 2), 2.5 (rank 3), 4 (rank 4).
    # W+ = 2 + 3 + 4 = 9. Mean n(n+1)/4 = 5, variance n(n+1)(2n+1)/24 = 7.5.
    # z = 4 / sqrt(7.5) = 1.4606, one-sided p = 1 - Phi(1.4606) = 0.0721.

    def test_geomean_and_p(self):
        r = ps.compare(pairs_with_ratios(4, 2.5, 0.8, 2))
        self.assertAlmostEqual(r.speedup, 2.0, places=12)
        self.assertEqual((r.pairs, r.faster, r.slower, r.ties), (4, 3, 1, 0))
        self.assertEqual(r.w_plus, 9)
        self.assertAlmostEqual(r.z, 1.4606, places=4)
        self.assertAlmostEqual(r.p_value, 0.0721, places=4)

    def test_b_slower_gives_large_p(self):
        # Same pairs with A and B swapped: geomean 1/2, W+ = 1, p = 1 - 0.0721.
        r = ps.compare(pairs_with_ratios(1 / 4, 1 / 2.5, 1 / 0.8, 1 / 2))
        self.assertAlmostEqual(r.speedup, 0.5, places=12)
        self.assertEqual(r.w_plus, 1)
        self.assertAlmostEqual(r.p_value, 0.9279, places=4)


class Ties(unittest.TestCase):
    def test_tied_ranks_are_averaged(self):
        # Ratios 8, 2, 0.25, 4: |log2 ratio| = 3, 1, 2, 2. Ranks: 1 -> 1, the two 2s -> 2.5 each, 3 -> 4.
        # B is faster for 8, 2 and 4: W+ = 4 + 1 + 2.5 = 7.5. Product 16, geomean 2.
        # Variance with the tie correction: 7.5 - (2**3 - 2) / 48 = 7.375.
        # z = (7.5 - 5) / sqrt(7.375) = 0.9206, p = 1 - Phi(0.9206) = 0.1786.
        r = ps.compare(pairs_with_ratios(8, 2, 0.25, 4))
        self.assertAlmostEqual(r.speedup, 2.0, places=12)
        self.assertEqual(r.w_plus, 7.5)
        self.assertAlmostEqual(r.z, 0.9206, places=4)
        self.assertAlmostEqual(r.p_value, 0.1786, places=4)

    def test_equal_ratios_from_different_times_tie(self):
        pairs = [ps.Pair("t:1", "1", 2000, 1000), ps.Pair("t:2", "1", 4000, 2000), ps.Pair("t:3", "1", 300, 900)]
        # |log ratio|: log 2, log 2, log 3 -> ranks 1.5, 1.5, 3. W+ = 3.
        self.assertEqual(ps.compare(pairs).w_plus, 3)

    def test_mirrored_failures_tie(self):
        # A fails once and B fails once against the same 60 s pass: log ratios +log 2 and -log 2.
        pairs = [ps.Pair("t:1", "1", None, 60000, False, True), ps.Pair("t:2", "1", 60000, None, True, False)]
        r = ps.compare(pairs)
        self.assertAlmostEqual(r.speedup, 1.0, places=12)
        self.assertEqual(r.w_plus, 1.5)
        self.assertAlmostEqual(r.z, 0.0, places=12)
        self.assertAlmostEqual(r.p_value, 0.5, places=12)


class ZeroDifferences(unittest.TestCase):
    def test_zeros_dropped_from_test_but_kept_in_geomean(self):
        # Ratios 5, 2, 0.8, 4, 1: product 32, geomean over all 5 pairs = 32 ** (1/5) = 2.
        # The test drops the ratio of 1 and ranks the other four: 0.8 (rank 1, B slower), 2, 4, 5.
        # W+ = 2 + 3 + 4 = 9 with n = 4, the same as KnownExample: p = 0.0721.
        r = ps.compare(pairs_with_ratios(5, 2, 0.8, 4, 1))
        self.assertAlmostEqual(r.speedup, 2.0, places=12)
        self.assertEqual((r.faster, r.slower, r.ties), (3, 1, 1))
        self.assertEqual(r.w_plus, 9)
        self.assertAlmostEqual(r.p_value, 0.0721, places=4)

    def test_all_ties(self):
        r = ps.compare(pairs_with_ratios(1, 1, 1))
        self.assertEqual(r.speedup, 1.0)
        self.assertEqual(r.ties, 3)
        self.assertIsNone(r.p_value)
        self.assertFalse(ps.clears_takeover(r))


class FailurePenalty(unittest.TestCase):
    pairs = [
        ps.Pair("t:1", "1", 5000, 60000, pass_a=False),  # A's recorded 5 s is ignored: A counts as the timeout
        ps.Pair("t:2", "1", 1000, 1000),
        ps.Pair("t:3", "1", 2000, 1000),
    ]

    def test_default_timeout(self):
        # Ratios 120000/60000 = 2, 1, 2: product 4, geomean 4 ** (1/3) = 1.5874.
        r = ps.compare(self.pairs)
        self.assertAlmostEqual(r.speedup, 4 ** (1 / 3), places=12)
        self.assertAlmostEqual(r.speedup, 1.5874, places=4)
        self.assertEqual((r.fails_a, r.fails_b), (1, 0))

    def test_custom_timeout(self):
        # Ratios 30000/60000 = 0.5, 1, 2: product 1, geomean 1.
        r = ps.compare(self.pairs, timeout_ms=30000)
        self.assertAlmostEqual(r.speedup, 1.0, places=12)
        self.assertEqual((r.faster, r.slower, r.ties), (1, 1, 1))

    def test_both_fail_is_a_tie(self):
        r = ps.compare([ps.Pair("t:1", "1", None, None, False, False), ps.Pair("t:2", "1", 2000, 1000)])
        self.assertEqual(r.ties, 1)
        self.assertEqual((r.fails_a, r.fails_b), (1, 1))
        self.assertAlmostEqual(r.speedup, math.sqrt(2), places=12)


class GroupsAndRule(unittest.TestCase):
    def test_groups_split_on_first_colon(self):
        pairs = [
            ps.Pair("checkout:1", "1", 2000, 1000),
            ps.Pair("login:1", "1", 1000, 1000),
            ps.Pair("checkout:2:b", "1", 8000, 1000),
            ps.Pair("plain", "1", 1000, 2000),
        ]
        g = ps.compare_by_group(pairs)
        self.assertEqual(list(g), ["checkout", "login", "plain"])
        self.assertEqual(g["checkout"].pairs, 2)
        self.assertAlmostEqual(g["checkout"].speedup, 4.0, places=12)
        self.assertEqual(g["login"].ties, 1)
        self.assertAlmostEqual(g["plain"].speedup, 0.5, places=12)

    def test_takeover_rule(self):
        r = ps.compare(pairs_with_ratios(4, 2.5, 0.8, 2))  # speed-up 2, p 0.0721
        self.assertFalse(ps.clears_takeover(r))
        self.assertTrue(ps.clears_takeover(r, margin=0.025, alpha=0.1))
        self.assertFalse(ps.clears_takeover(r, margin=1.5, alpha=0.1))
        self.assertTrue(ps.clears_takeover(r, margin=1.0, alpha=0.1))  # exactly 1 + margin clears


class Loading(unittest.TestCase):
    def write(self, name, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_csv_and_json_agree(self):
        csv_path = self.write(
            "runs.csv",
            "task, attempt, time_a, time_b, pass_a, pass_b\n"
            "a:1, 1, 2000, 1000, yes, 1\n"
            "a:1, 2, , 1500, fail, true\n"
            "b:1, 1, 900, 1000, PASS, True\n",
        )
        json_path = self.write(
            "runs.json",
            json.dumps([
                {"task": "a:1", "attempt": 1, "time_a": 2000, "time_b": 1000, "pass_a": True, "pass_b": True},
                {"task": "a:1", "attempt": 2, "time_a": None, "time_b": 1500, "pass_a": False, "pass_b": True},
                {"task": "b:1", "attempt": 1, "time_a": 900, "time_b": 1000},
            ]),
        )
        from_csv, from_json = ps.load_pairs(csv_path), ps.load_pairs(json_path)
        self.assertEqual(from_csv, from_json)
        self.assertEqual(from_csv[1], ps.Pair("a:1", "2", None, 1500.0, False, True))

    def test_passing_run_needs_a_time(self):
        path = self.write("runs.csv", "task,time_a,time_b,pass_a\nx,,1000,true\n")
        with self.assertRaisesRegex(ValueError, "row 1: time_a"):
            ps.load_pairs(path)

    def test_bad_pass_value(self):
        path = self.write("runs.csv", "task,time_a,time_b,pass_a\nx,1000,1000,maybe\n")
        with self.assertRaisesRegex(ValueError, "pass_a must be true/false"):
            ps.load_pairs(path)

    def test_duplicate_attempt(self):
        path = self.write("runs.csv", "task,attempt,time_a,time_b\nx,1,1000,900\nx,1,1100,900\n")
        with self.assertRaisesRegex(ValueError, "row 2: duplicate pair"):
            ps.load_pairs(path)


class Cli(unittest.TestCase):
    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ps.main([EXAMPLE, *args])
        return code, out.getvalue()

    def test_text_report(self):
        code, out = self.run_main("--groups", "--margin")
        self.assertEqual(code, 0)
        self.assertIn("B vs A: 24 paired runs", out)
        self.assertIn("checkout", out)
        self.assertIn("takeover rule: speed-up >= 1.025 and p < 0.05", out)

    def test_json_matches_module(self):
        code, out = self.run_main("--json", "--margin", "0.5", "--timeout", "60000")
        data = json.loads(out)
        expected = ps.compare(ps.load_pairs(EXAMPLE), timeout_ms=60000)
        self.assertAlmostEqual(data["overall"]["speedup"], expected.speedup, places=12)
        self.assertAlmostEqual(data["overall"]["p_value"], expected.p_value, places=12)
        self.assertEqual(data["takeover"], {"margin": 0.5, "alpha": 0.05, "clears": False})

    def test_missing_file(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = ps.main([os.path.join(HERE, "no-such-file.csv")])
        self.assertEqual(code, 1)
        self.assertIn("error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
