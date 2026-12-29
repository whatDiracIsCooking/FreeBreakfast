"""What `aims average` and `aims analyze` do not print of an ensemble: each
sample's end, when its basis was full, its populations against its norm, the
total energy a TBF gains or loses in one step, and a state's mean population
with the interval of its resamples.

    python check_runs.py ethylene-runs/sa3

Reads the runs' text files and their checkpoints' list of refused spawns.
Atomic units.
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

FS = 0.02418884326585747


def rows(path):
    """The file's rows of numbers, by their time."""
    by_time = {}
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            row = np.array(line.split(), dtype=float)
            by_time.setdefault(row[0], []).append(row)
    return by_time


def refused(checkpoint):
    """The refused spawns as (time, reason), from the checkpoint's own list."""
    for line in checkpoint.read_text().splitlines():
        if line.startswith("refusals "):
            words, found = line.split()[2:], []
            while words:
                found.append((float(words[0]), words[1]))
                del words[: 2 if words[1] == "Frustrated" else 3]
            return found
    return []


def energy_steps(tbfs, weights, states):
    """(change of the total energy, time, TBF, state, weight) of every step.

    A TBF keeps its number until one before it is removed; it is then the
    nearest on its state among the rows from its own on.
    """
    width = len(next(iter(tbfs.values()))[0])
    centre = slice(4, 4 + (width - 4 - states) // 2)
    times, found = sorted(tbfs), []
    for before, after in itertools.pairwise(times):
        removed = len(tbfs[after]) < len(tbfs[before])
        for i, row in enumerate(tbfs[after]):
            old = tbfs[before][i:] if removed else tbfs[before][i : i + 1]
            near = [
                (np.linalg.norm(row[centre] - o[centre]), row[3] - o[3])
                for o in old
                if o[2] == row[2]
            ]
            if near:
                found.append(
                    (min(near)[1], before, i, int(row[2]), weights[after][i][5])
                )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--cap", type=int, default=10, help="the config's")
    parser.add_argument("--energies", type=int, default=4, help="steps to print")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--state", type=int, default=1, help="the state resampled")
    parser.add_argument("--every", type=float, default=200.0, help="a.u.")
    args = parser.parse_args()
    dirs = sorted(args.dir.glob("sample-*"), key=lambda d: int(d.name[7:]))

    print("# sample t t/fs ended TBFs full_from full_points capped other_refusals")
    pops, steps, off_sum, off_norm = [], [], (0.0,), (0.0,)
    for d in dirs:
        pop = np.array([r[0] for _, r in sorted(rows(d / "populations.txt").items())])
        tbfs, weights = rows(d / "tbfs.txt"), rows(d / "amplitudes.txt")
        pops.append(pop)
        ended = "horizon" if (d / "outcome.txt").exists() else "stopped"
        full = [t for t, r in sorted(tbfs.items()) if len(r) == args.cap]
        why = refused(d / "checkpoint")
        capped = sum(w == "Capped" for _, w in why)
        others = dict(Counter(w for _, w in why if w != "Capped"))
        end = pop[-1, 0]
        print(
            f"{d.name} {end:.0f} {end * FS:.1f} {ended} {len(tbfs[max(tbfs)])}",
            f"{full[0]:.0f}" if full else "-",
            len(full),
            capped,
            others,
        )
        bad = np.abs(pop[:, 3:].sum(axis=1) - 1)
        off_sum = max(off_sum, (bad.max(), d.name, pop[bad.argmax(), 0]))
        bad = np.abs(pop[:, 1] + pop[:, 2] - 1)
        off_norm = max(off_norm, (bad.max(), d.name, pop[bad.argmax(), 0]))
        steps += [(d.name, *s) for s in energy_steps(tbfs, weights, pop.shape[1] - 3)]

    print("\n# the worst of all points: |sum of populations - 1|, |norm + pruned - 1|")
    print(*off_sum)
    print(*off_norm)

    print(f"\n# the largest of {len(steps)} steps' changes of a TBF's total energy")
    print("# sample change/hartree t TBF state weight")
    for name, change, t, i, state, weight in sorted(steps, key=lambda s: -abs(s[1]))[
        : args.energies
    ]:
        print(f"{name} {change:+.2e} {t:.0f} {i} {state} {weight:.1e}")

    print(
        f"\n# S{args.state}, {args.resamples} resamples of the samples that reached t"
    )
    print("# t t/fs samples mean error low(2.5%) high(97.5%) least most")
    rng = np.random.default_rng(7079)
    ends = sorted({p[-1, 0] for p in pops})
    grid = np.arange(0.0, ends[-1] + 1, args.every)
    for t in sorted({*grid, *ends}):
        at = [p[p[:, 0] == t][0, 3 + args.state] for p in pops if p[-1, 0] >= t]
        n = len(at)
        if n < 2:
            continue
        means = np.array(at)[rng.integers(n, size=(args.resamples, n))].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        error = np.std(at, ddof=1) / np.sqrt(n)
        print(
            f"{t:.0f} {t * FS:.1f} {n} {np.mean(at):.4f} {error:.4f}",
            f"{low:.4f} {high:.4f} {min(at):.4f} {max(at):.4f}",
        )


if __name__ == "__main__":
    main()
