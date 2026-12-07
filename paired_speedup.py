#!/usr/bin/env python3
"""Paired speed-up of build B over build A, with a one-sided Wilcoxon signed-rank test.

Each input row is one task attempt run by both builds. The speed-up is the
geometric mean of time A / time B over all pairs; a failed run counts as a
fixed timeout. The p-value tests whether B is faster than A.

    python3 paired_speedup.py runs.csv [--timeout MS] [--groups] [--margin [M]] [--alpha A] [--json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass

__version__ = "0.1.0"

DEFAULT_TIMEOUT_MS = 120000.0
DEFAULT_MARGIN = 0.025
DEFAULT_ALPHA = 0.05

# Log ratios are rounded to this many decimals before they are ranked or
# compared with zero, so that equal ratios computed from different times
# count as ties instead of differing in the last bit.
_TIE_DECIMALS = 12

_TRUE = {"1", "true", "t", "yes", "y", "pass", "passed", "ok"}
_FALSE = {"0", "false", "f", "no", "n", "fail", "failed"}


@dataclass(frozen=True)
class Pair:
    """One task attempt run by both builds. Times are in milliseconds."""

    task: str
    attempt: str = ""
    time_a: float | None = None
    time_b: float | None = None
    pass_a: bool = True
    pass_b: bool = True

    @property
    def group(self) -> str:
        """The task id up to the first ':' (the whole id if it has none)."""
        return self.task.split(":", 1)[0]

    def log_ratio(self, timeout_ms: float = DEFAULT_TIMEOUT_MS) -> float:
        """log(time A / time B), with a failed run counted as timeout_ms.

        Positive means B was faster.
        """
        a = self.time_a if self.pass_a else timeout_ms
        b = self.time_b if self.pass_b else timeout_ms
        if a is None or b is None:
            raise ValueError(f"task {self.task!r}: a passing run has no time")
        return math.log(a) - math.log(b)


@dataclass
class Result:
    """Comparison of B against A over a set of pairs."""

    pairs: int
    speedup: float  # geometric mean of time A / time B
    faster: int  # pairs where B was faster
    slower: int  # pairs where B was slower
    ties: int  # pairs with equal times (including both failed)
    w_plus: float  # sum of the ranks of the pairs where B was faster
    z: float | None  # None when every pair is a tie
    p_value: float | None  # one-sided, alternative: B faster
    fails_a: int
    fails_b: int


def signed_rank_greater(diffs):
    """One-sided Wilcoxon signed-rank test that the differences are centred above zero.

    Zero differences are dropped. Tied absolute differences get the average
    of their ranks, and the variance gets the usual tie correction. The
    p-value comes from the normal approximation, without a continuity
    correction.

    Returns (w_plus, z, p, n), where n is the number of non-zero differences.
    z and p are None when n is 0.
    """
    d = [round(x, _TIE_DECIMALS) for x in diffs]
    d = sorted((x for x in d if x != 0), key=abs)
    n = len(d)
    if n == 0:
        return 0.0, None, None, 0
    w_plus = 0.0
    tie_term = 0
    i = 0
    while i < n:
        j = i
        while j < n and abs(d[j]) == abs(d[i]):
            j += 1
        rank = (i + 1 + j) / 2  # average of ranks i+1 .. j
        w_plus += rank * sum(1 for x in d[i:j] if x > 0)
        t = j - i
        tie_term += t**3 - t
        i = j
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (w_plus - mean) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return w_plus, z, p, n


def compare(pairs, timeout_ms: float = DEFAULT_TIMEOUT_MS) -> Result:
    """Compare B against A over the given pairs."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no pairs to compare")
    if not timeout_ms > 0:
        raise ValueError("timeout must be positive")
    diffs = [p.log_ratio(timeout_ms) for p in pairs]
    signs = [round(x, _TIE_DECIMALS) for x in diffs]
    w_plus, z, p, _ = signed_rank_greater(diffs)
    return Result(
        pairs=len(pairs),
        speedup=math.exp(math.fsum(diffs) / len(diffs)),
        faster=sum(1 for s in signs if s > 0),
        slower=sum(1 for s in signs if s < 0),
        ties=sum(1 for s in signs if s == 0),
        w_plus=w_plus,
        z=z,
        p_value=p,
        fails_a=sum(1 for x in pairs if not x.pass_a),
        fails_b=sum(1 for x in pairs if not x.pass_b),
    )


def compare_by_group(pairs, timeout_ms: float = DEFAULT_TIMEOUT_MS) -> dict:
    """Compare B against A separately for each group, in order of first appearance."""
    groups: dict = {}
    for p in pairs:
        groups.setdefault(p.group, []).append(p)
    return {name: compare(members, timeout_ms) for name, members in groups.items()}


def clears_takeover(result: Result, margin: float = DEFAULT_MARGIN, alpha: float = DEFAULT_ALPHA) -> bool:
    """True if B's speed-up is at least 1 + margin and p < alpha."""
    return result.speedup >= 1 + margin and result.p_value is not None and result.p_value < alpha


# ---------------------------------------------------------------- input


def _parse_bool(rec, name, where):
    if name not in rec:
        return True
    v = rec[name]
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise ValueError(f"{where}: {name} must be true/false, got {v!r}")


def _parse_time(rec, name, passed, where):
    v = rec.get(name)
    if not passed:
        return None  # a failed run counts as the timeout, whatever was recorded
    try:
        t = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {name} must be a number for a passing run, got {v!r}") from None
    if not (t > 0 and math.isfinite(t)):
        raise ValueError(f"{where}: {name} must be positive, got {v!r}")
    return t


def pairs_from_records(records, source="input"):
    """Build pairs from dicts with keys task, attempt, time_a, time_b, pass_a, pass_b.

    attempt, pass_a and pass_b are optional (a missing pass column means the
    run passed). Other keys are ignored. Two rows with the same task and
    attempt are an error.
    """
    pairs = []
    seen = set()
    for i, rec in enumerate(records, 1):
        where = f"{source} row {i}"
        if not isinstance(rec, dict):
            raise ValueError(f"{where}: expected an object with task, time_a and time_b")
        task = str(rec.get("task") or "").strip()
        if not task:
            raise ValueError(f"{where}: missing task")
        attempt = rec.get("attempt")
        attempt = "" if attempt is None else str(attempt).strip()
        if attempt:
            if (task, attempt) in seen:
                raise ValueError(f"{where}: duplicate pair for task {task!r} attempt {attempt!r}")
            seen.add((task, attempt))
        pass_a = _parse_bool(rec, "pass_a", where)
        pass_b = _parse_bool(rec, "pass_b", where)
        pairs.append(
            Pair(
                task=task,
                attempt=attempt,
                time_a=_parse_time(rec, "time_a", pass_a, where),
                time_b=_parse_time(rec, "time_b", pass_b, where),
                pass_a=pass_a,
                pass_b=pass_b,
            )
        )
    return pairs


def load_pairs(path):
    """Read pairs from a CSV file with a header row, or from a .json file holding a list of objects."""
    with open(path, newline="", encoding="utf-8") as f:
        if str(path).lower().endswith(".json"):
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"{path}: expected a JSON list of pairs")
            return pairs_from_records(data, path)
        reader = csv.DictReader(f, skipinitialspace=True)
        if reader.fieldnames:
            reader.fieldnames = [h.strip() for h in reader.fieldnames]
        return pairs_from_records(reader, path)


# ---------------------------------------------------------------- output


def _fmt_p(p):
    if p is None:
        return "n/a"
    return f"{p:.4f}" if p >= 0.001 else f"{p:.1e}"


def format_report(result, groups=None, names=("A", "B"), timeout_ms=DEFAULT_TIMEOUT_MS, rule=None):
    """Plain-text report. rule is (margin, alpha) or None."""
    a, b = names
    r = result
    n_used = r.faster + r.slower
    if r.p_value is None:
        test = "p n/a  (every pair is a tie)"
    else:
        test = (f"p = {_fmt_p(r.p_value)}  (one-sided, {b} faster; "
                f"W+ = {r.w_plus:g}, z = {r.z:.2f}, n = {n_used})")
    rows = [
        ("speed-up", f"{r.speedup:.3f}x  (geometric mean of time {a} / time {b})"),
        (f"{b} faster", f"{r.faster} of {r.pairs}  ({r.slower} slower, {r.ties} tied)"),
        ("wilcoxon", test),
        ("failures", f"{a} {r.fails_a}, {b} {r.fails_b}"),
    ]
    width = max(len(label) for label, _ in rows)
    lines = [f"{b} vs {a}: {r.pairs} paired runs, a failed run counts as {timeout_ms:g} ms"]
    lines += [f"  {label.ljust(width)}  {text}" for label, text in rows]
    if groups:
        heads = ["group", "pairs", "speed-up", f"{b} faster", "p", f"fails {a}", f"fails {b}"]
        rows = [
            [name, str(g.pairs), f"{g.speedup:.3f}x", f"{g.faster}/{g.pairs}",
             _fmt_p(g.p_value), str(g.fails_a), str(g.fails_b)]
            for name, g in groups.items()
        ]
        widths = [max(len(row[i]) for row in [heads] + rows) for i in range(len(heads))]
        lines.append("")
        for row in [heads] + rows:
            cells = [row[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(row[1:], widths[1:])]
            lines.append("  " + "  ".join(cells))
    if rule is not None:
        margin, alpha = rule
        ok = clears_takeover(r, margin, alpha)
        why = []
        if r.speedup < 1 + margin:
            why.append(f"speed-up {r.speedup:.3f} < {1 + margin:g}")
        if r.p_value is None or r.p_value >= alpha:
            why.append(f"p {_fmt_p(r.p_value)} >= {alpha:g}")
        verdict = f"{b} clears it" if ok else f"{b} does not clear it ({'; '.join(why)})"
        lines.append("")
        lines.append(f"takeover rule: speed-up >= {1 + margin:g} and p < {alpha:g}: {verdict}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="paired_speedup.py",
        description="Paired speed-up of build B over build A, with a one-sided Wilcoxon signed-rank test.",
    )
    ap.add_argument("file", help="CSV with a header row, or .json list of objects: task, attempt, time_a, time_b, pass_a, pass_b")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_MS, metavar="MS",
                    help=f"time counted for a failed run (default {DEFAULT_TIMEOUT_MS:g})")
    ap.add_argument("--groups", action="store_true", help="also break results down by the task id prefix before ':'")
    ap.add_argument("--margin", type=float, nargs="?", const=DEFAULT_MARGIN, default=None, metavar="M",
                    help=f"check the takeover rule: speed-up >= 1+M and p < alpha (M defaults to {DEFAULT_MARGIN:g})")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                    help=f"significance level for --margin (default {DEFAULT_ALPHA:g})")
    ap.add_argument("--names", nargs=2, default=["A", "B"], metavar=("A", "B"), help="labels for the two builds")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = ap.parse_args(argv)

    try:
        pairs = load_pairs(args.file)
        result = compare(pairs, args.timeout)
        groups = compare_by_group(pairs, args.timeout) if args.groups else None
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    rule = None if args.margin is None else (args.margin, args.alpha)

    if args.json:
        out = {"names": args.names, "timeout_ms": args.timeout, "overall": asdict(result)}
        if groups is not None:
            out["groups"] = {k: asdict(v) for k, v in groups.items()}
        if rule is not None:
            out["takeover"] = {"margin": rule[0], "alpha": rule[1], "clears": clears_takeover(result, *rule)}
        print(json.dumps(out, indent=2))
    else:
        print(format_report(result, groups, tuple(args.names), args.timeout, rule))
    return 0


if __name__ == "__main__":
    sys.exit(main())
