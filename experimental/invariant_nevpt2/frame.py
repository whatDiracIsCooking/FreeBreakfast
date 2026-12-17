#!/usr/bin/env python3
"""The frame-covariant uniform PC-QD-NEVPT2 (note, Eq. `frame`), its pole
check (section 12.4) and its per-class report.

The solve itself is `uniform.py`'s: with a full model-space Hamiltonian h
it already builds A = K + S (h x 1_d) and puts the resolvent (D 1 - h)^-1
in the denominator's place, by C = V C' V^T over h = V e V^T. In the eigen
frame it is #4329's. This module adds what the frame form needs beside the
solve:

- `pole_check`, the intruder rule handed to `uniform.effective_hamiltonian`.
  All roots share one set of omega, so a mode built on one root can have
  beta^N exactly zero for another (a different irrep, say) while its
  denominator omega + Delta_t - e_N crosses zero; the generator's
  `pc_intruder` refuses it regardless of the numerator. Here a mode whose
  |beta^N| is at round-off of the ket's largest, PC_NOISE eps sqrt(n d) of
  it (the generator's own round-off level), is skipped; the rest are
  `pc_intruder`'s rule as written (a denominator at round-off of the
  class's largest, or an amplitude above 1).
- `class_report`, per class: the union's dimension, kept count, smallest
  kept metric eigenvalue and sigma_1, beside each root's own metric S_N
  (the diagonal block of the stacked S in h's eigen frame, cut at
  `pc_cut(d)` of its own largest, as the conventional theory cuts it).
- `denominators`, per root (h's eigenvector) the smallest omega + Delta_t
  - e_N over every class's kept modes and tuples (Sijrs's Delta_t alone).
- `effective_hamiltonian`, the entry point: `uniform`'s with the pole
  check, the report and the denominators added; and `rotate`, a frame
  |N> = sum_M |M> W_MN with every transition RDM rebuilt from the rotated
  CI vectors (`ref.transition_rdms`) and h = W^T diag(E) W.

Run from the repository root, on the host, it prints each case's report in
the eigen frame and the eigenvalues in a seeded rotated one:

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/frame.py [--only <case>]

`test_frame.py` checks the frame rotation and the pole check;
`test_properties.py` the ordering, the metric bound and separability.
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import numpy
import states
import uniform

ref = states.ref
KEYS = uniform.KEYS
SEED = 4330


def round_off(dim: int) -> float:
    """The generator's round-off level for a d-dimensional class:
    PC_NOISE eps sqrt(d)."""
    return ref.PC_NOISE * float(numpy.finfo(float).eps) * float(numpy.sqrt(dim))


def pole_check(y_ket, lam, gap, dim: int) -> str | None:
    """`pc_intruder` over the modes whose numerator is not at round-off:
    why the ket is refused, or None. y_ket (tuples, modes) is the ket's
    beta, lam = omega - e_N, gap Delta_t. A mode with |beta| at or below
    round_off(dim) of the ket's largest |beta| carries no coupling, so its
    denominator is not a pole; the floor on the rest is still relative to
    the class's largest |lambda + Delta|, as the generator's."""
    den = lam[None, :] + gap[:, None]
    if den.size == 0:
        return None
    scale = float(numpy.abs(y_ket).max())
    if scale == 0.0:
        return None
    live = numpy.abs(y_ket) > round_off(dim) * scale
    floor = round_off(dim) * float(numpy.abs(den).max())
    nearest = float(numpy.abs(den[live]).min())
    if not nearest > floor:
        return f"denominator {nearest:.3e} at round-off"
    amplitude = float(numpy.abs(y_ket[live] / den[live]).max())
    if not amplitude <= 1.0:
        return f"intruder, amplitude {amplitude:.3e}"
    return None


def eigen_frame(h: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """h = V diag(e) V^T, as `uniform.effective_hamiltonian` takes it: V = 1
    when h is diagonal."""
    if not numpy.any(h - numpy.diag(numpy.diag(h))):
        return numpy.diag(h).copy(), numpy.eye(len(h))
    return numpy.linalg.eigh(h)


def _metric(sigma: numpy.ndarray, dim: int) -> dict:
    """Kept count, smallest kept and largest of an ascending spectrum cut
    at pc_cut(dim) of its largest (`pc_solve`'s rule)."""
    top = float(sigma[-1])
    if not top > 0.0:
        return {"dim": dim, "kept": 0, "smallest": 0.0, "largest": top, "sigma": sigma}
    kept = sigma > ref.pc_cut(dim) * top
    return {
        "dim": dim,
        "kept": int(kept.sum()),
        "smallest": float(sigma[kept].min()),
        "largest": top,
        "sigma": sigma,
    }


def class_report(pairs: dict, h: numpy.ndarray) -> dict:
    """Per class, the union metric and each root's own (h's eigenvectors):
    {"union": metric, "roots": [metric per root]}, each metric `dim`,
    `kept`, `smallest` (smallest kept eigenvalue), `largest` (sigma_1) and
    `sigma` (ascending)."""
    n = len(h)
    _, v = eigen_frame(h)
    out = {}
    for key in KEYS:
        s = numpy.block([[pairs[m, mp][key][0] for mp in range(n)] for m in range(n)])
        s = 0.5 * (s + s.T)
        d = len(s) // n
        rotation = numpy.kron(v, numpy.eye(d))
        s_frame = rotation.T @ s @ rotation
        roots = []
        for j in range(n):
            own = s_frame[j * d : (j + 1) * d, j * d : (j + 1) * d]
            roots.append(_metric(numpy.linalg.eigvalsh(0.5 * (own + own.T)), d))
        out[key] = {"union": _metric(numpy.linalg.eigvalsh(s), len(s)), "roots": roots}
    return out


def denominators(blk: dict, report: dict, h: numpy.ndarray) -> numpy.ndarray:
    """Per root (h's eigenvector) the smallest omega_lambda + Delta_t - e_N
    over every class's kept modes and tuples, from `uniform`'s report."""
    e, _ = eigen_frame(h)
    tuples = ref.pc_tuples(blk)
    smallest = numpy.full(len(e), numpy.inf)
    for key in KEYS:
        gap = tuples[key][2]
        for entry in report[key]:
            if "omega" not in entry or not len(entry["omega"]) or not len(gap):
                continue
            low = float(entry["omega"].min()) + float(gap.min())
            smallest = numpy.minimum(smallest, low - e)
    e_core, e_virt = blk["e_core"], blk["e_virt"]
    if len(e_core) and len(e_virt):
        sijrs = 2.0 * float(e_virt.min()) - 2.0 * float(e_core.max())
        # Sijrs's functions have no active index: its denominator is Delta_t.
        smallest = numpy.minimum(smallest, sijrs)
    return smallest


def effective_hamiltonian(
    state: ref.State,
    rdms: dict,
    h: numpy.ndarray | None = None,
    pairs: dict | None = None,
) -> dict:
    """The uniform PC-QD-NEVPT2 in the frame whose transition RDMs are
    `rdms` and whose model-space Hamiltonian is h (default diag(E)):
    `uniform.effective_hamiltonian`'s result with `pole_check` as its
    intruder rule, plus `classes` (`class_report`), `denominators` and
    `pairs`."""
    n = len(state.ci)
    if pairs is None:
        pairs = uniform.all_pair_blocks(state.blocks, rdms, n)
    out = uniform.effective_hamiltonian(
        state, rdms, h=h, pairs=pairs, intruder=pole_check
    )
    out["classes"] = class_report(pairs, out["h"])
    out["denominators"] = denominators(state.blocks, out["report"], out["h"])
    out["pairs"] = pairs
    return out


def rotate(state: ref.State, w: numpy.ndarray) -> tuple:
    """The frame |N> = sum_M |M> W_MN: the state with its CI vectors
    rotated, every transition RDM rebuilt from them by the generator's
    `transition_rdms`, and h = W^T diag(E) W."""
    n = len(state.ci)
    if w.shape != (n, n) or not numpy.allclose(w.T @ w, numpy.eye(n)):
        raise ValueError(f"W is not an orthogonal {n} x {n} matrix")
    ci = [
        numpy.ascontiguousarray(sum(w[m, j] * state.ci[m] for m in range(n)))
        for j in range(n)
    ]
    rotated = dataclasses.replace(state, ci=ci)
    rdms, _, _ = ref.transition_rdms(rotated)
    return rotated, rdms, w.T @ numpy.diag(state.energies) @ w


def random_frame(n: int, seed: int = SEED) -> numpy.ndarray:
    """A seeded random n x n orthogonal matrix."""
    w, _ = numpy.linalg.qr(numpy.random.default_rng(seed).standard_normal((n, n)))
    return w


def print_report(out: dict) -> None:
    for key in KEYS:
        union, roots = out["classes"][key]["union"], out["classes"][key]["roots"]
        own = "; ".join(
            f"root {j} {r['kept']}/{r['dim']} min {r['smallest']:.2e}"
            for j, r in enumerate(roots)
        )
        print(
            f"  {key:5s} union {union['kept']}/{union['dim']} "
            f"min {union['smallest']:.2e} (sigma_1 {union['largest']:.2e}); {own}"
        )
    print("  smallest denominators:", out["denominators"])
    print("  refusals:", out["refusals"] or "none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.CASES)
    args = parser.parse_args()
    numpy.set_printoptions(precision=10, linewidth=120)
    for name in [args.only] if args.only else states.CASES:
        case = states.load(name)
        start = time.perf_counter()
        eigen = effective_hamiltonian(case.state, case.rdms)
        print(f"{name}, eigen frame: {time.perf_counter() - start:.1f} s", flush=True)
        print("  eigenvalues =", eigen["eigenvalues"])
        print_report(eigen)
        start = time.perf_counter()
        state, rdms, h = rotate(case.state, random_frame(len(case.state.ci)))
        framed = effective_hamiltonian(state, rdms, h=h)
        shift = numpy.abs(framed["eigenvalues"] - eigen["eigenvalues"]).max()
        print(
            f"{name}, rotated frame (seed {SEED}): "
            f"{time.perf_counter() - start:.1f} s; eigenvalues off the eigen "
            f"frame's by {shift:.1e}; refusals {framed['refusals'] or 'none'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
