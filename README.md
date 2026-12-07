# paired-speedup

Compare two builds or agents on the same benchmark tasks: how much faster is B
than A, and is the difference more than run-to-run noise?

Give it paired runs, one row per task attempt that both builds ran. It reports:

- the geometric-mean speed-up of B over A, `exp(mean(log(time A / time B)))`;
- how many pairs B was faster, slower or tied;
- a one-sided Wilcoxon signed-rank p-value for "B is faster";
- failures on each side. A failed run counts as a fixed timeout, 120 s by default;
- optionally, the same numbers for each task group, and whether B clears a
  takeover rule: speed-up >= 1 + margin and p < alpha.

It is one Python file using only the standard library, tested on Python 3.10
and 3.12. It was written to compare agent builds on latency benchmarks, where
both builds run each task a few times and some runs fail.

## Why a paired geomean and a signed-rank test

Tasks in a benchmark differ much more from each other than two builds differ
on one task: one task takes 6 s, another 30 s. Pairing each run of B with the
matching run of A, and looking only at the ratio of the two times, takes the
task's own difficulty out of the comparison.

- **Ratios, averaged in log space.** Latency changes are multiplicative: a
  build that is 10% faster saves 0.6 s on a 6 s task and 3 s on a 30 s task.
  An average of time differences is dominated by the slow tasks, and an
  average of ratios is not. Averaging the logs keeps ratios symmetric: 2x
  faster on one task and 2x slower on another give 1.0, where the arithmetic
  mean of 2 and 0.5 would report a 1.25x speed-up.
- **A rank test, not a t-test.** Latency has heavy tails: a retry, a slow
  page, a timeout. A t-test on the log ratios can be swung by one bad run. The
  signed-rank test uses only which build was faster on each pair and the rank
  of the size of the difference, so the worst pair counts as the largest rank
  and no more.
- **Failures as a timeout.** Dropping failed runs would reward a build that
  gives up early on hard tasks. Counting a failure as the timeout keeps every
  pair and charges a failure in the same units as a slow pass. When both
  builds fail, the pair is a tie.
- **One-sided.** The usual question is "should B replace A?", so the test asks
  whether B is faster, not whether the two builds differ.

## Input

A CSV file with a header row, or a `.json` file holding a list of objects with
the same keys. One row per pair:

| Column | Meaning |
| --- | --- |
| `task` | Task id. The part before the first `:` is its group: `checkout:2` is in `checkout`. |
| `attempt` | Optional. The same task and attempt may appear only once. |
| `time_a`, `time_b` | Run time in milliseconds. Ignored, and may be empty, for a failed run. |
| `pass_a`, `pass_b` | Optional, default true. `true`/`false`, `1`/`0`, `yes`/`no` or `pass`/`fail`. |

Other columns are ignored.
[`examples/synthetic_runs.csv`](examples/synthetic_runs.csv) is made-up data:
8 tasks in three groups, 3 attempts each.

## Usage

```
$ python3 paired_speedup.py examples/synthetic_runs.csv --groups
B vs A: 24 paired runs, a failed run counts as 120000 ms
  speed-up  1.053x  (geometric mean of time A / time B)
  B faster  16 of 24  (8 slower, 0 tied)
  wilcoxon  p = 0.0070  (one-sided, B faster; W+ = 236, z = 2.46, n = 24)
  failures  A 1, B 1

  group     pairs  speed-up  B faster       p  fails A  fails B
  checkout      9    1.399x       8/9  0.0054        1        0
  search        9    1.042x       6/9  0.0332        0        0
  login         6    0.699x       2/6  0.9135        0        1
```

In the `login` group, B's one failure counts as 120 s against A's 14.9 s. That
single 0.12x pair pulls the group's speed-up down to 0.70x.

Check the takeover rule with `--margin` (default 0.025) and `--alpha`
(default 0.05):

```
$ python3 paired_speedup.py examples/synthetic_runs.csv --margin
...
takeover rule: speed-up >= 1.025 and p < 0.05: B clears it

$ python3 paired_speedup.py examples/synthetic_runs.csv --margin 0.1
...
takeover rule: speed-up >= 1.1 and p < 0.05: B does not clear it (speed-up 1.053 < 1.1)
```

Put `--margin` after the file name: it takes an optional value, so
`--margin runs.csv` would read the file name as the margin.

| Option | Default | Meaning |
| --- | --- | --- |
| `--timeout MS` | `120000` | Time counted for a failed run |
| `--groups` | off | Add a breakdown by task group |
| `--margin [M]` | off | Check the takeover rule; `0.025` if given without a value |
| `--alpha A` | `0.05` | Significance level for the takeover rule |
| `--names A B` | `A B` | Labels for the two builds in the report |
| `--json` | off | Print the results as JSON |

The timeout matters wherever failures are unbalanced. In the example each build
fails once, so the timeout cancels out of the overall speed-up:
`--timeout 60000` still gives 1.053x, while `checkout` moves to 1.295x and
`login` to 0.785x.

As a module:

```python
import paired_speedup as ps

pairs = ps.load_pairs("examples/synthetic_runs.csv")  # or build ps.Pair(...) objects
r = ps.compare(pairs, timeout_ms=120000)
print(f"{r.speedup:.4f} {r.p_value:.4f} {ps.clears_takeover(r, margin=0.025, alpha=0.05)}")
# 1.0531 0.0070 True
groups = ps.compare_by_group(pairs)  # {"checkout": Result(...), ...}
```

## How the p-value is computed

- For each pair, `d = log(time A) - log(time B)`. Pairs with `d = 0` are
  dropped from the test (but not from the speed-up). `d` is rounded to 12
  decimals first, so equal ratios compare equal.
- The `|d|` are ranked; tied values get the average of their ranks. `W+` is
  the sum of the ranks of the pairs where B was faster.
- `z = (W+ - n(n+1)/4) / sqrt(n(n+1)(2n+1)/24 - sum(t^3 - t)/48)`, where `n`
  is the number of non-zero pairs and `t` the size of each group of tied `|d|`.
- `p = 1 - Phi(z)`, without a continuity correction.

## Limits

- **Normal approximation.** p comes from a normal approximation to the
  signed-rank distribution, not from the exact distribution. On the 24-pair
  example it gives 0.0070, where the exact test gives 0.0063. With fewer than
  about 10 non-zero pairs, use an exact signed-rank test instead.
- **Independent pairs.** The test treats every pair as an independent
  observation. Attempts of the same task share that task's quirks, and runs on
  the same machine share its load, so p is too small when pairs are
  correlated. Interleave A and B runs, and prefer more tasks over more
  attempts of the same task.
- **The rule tests against 1.0, not against the margin.** p is evidence that B
  is faster at all; the margin is a check on the point estimate. A speed-up of
  1.03 with p = 0.01 clears a 2.5% margin without showing that the true
  speed-up is above 1.025.
- **Centre versus mean.** The test is about where the log ratios are centred
  (their Hodges-Lehmann median), while the speed-up is their mean. They
  usually agree; when a few large differences dominate, read both.
- **Timeout.** Set it at least as long as the slowest passing run, or a
  failure counts as faster than a slow pass.
- **Groups.** Per-group p-values are not corrected for multiple comparisons.

## Tests

```bash
python3 -m unittest
```

The expected speed-ups and p-values in `tests/` were worked out by hand; the
comments show the arithmetic.

## License

MIT
