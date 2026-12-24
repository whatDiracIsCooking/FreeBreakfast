"""What the projection costs: each core-excited root of P H P against the
states of H it approximates (#5779).

The true core-excited states are high eigenvectors of H, mixed with
valence states near them in energy. Here H is diagonalized whole over two
spaces at #5776's orbitals: the unprojected RAS space (`min_holes = 0`,
`max_holes` the root's) and the CAS sector. `case(name)` writes
`results/cvs/<case>.json`: per root and per space

- `overlap`, the largest |<k|I>| over H's singlets k, that root's energy
  less the projected one's (`difference`, H's minus P H P's), and
  `spread` = 1 - overlap^2, the weight on every other root;
- `mean`, sum_k <k|I>^2 E_k less E_I, zero by the projector identity, and
  `completeness`, sum_k <k|I>^2 - 1;
- `second_order`, sum_k |<k|H|I>|^2 / (E_I - E_k) over the determinants k
  the projection takes out, E_k the determinant's own energy;
  `second_order_roots` the same over the eigenvectors of H among those
  determinants; `coupling`, the norm of the taken-out part of H|I>; and
  `least_gap`, `least_gap_roots`, the least |E_I - E_k| of each.

`second_order` follows `difference`'s sign: the shift H's coupling to the
taken-out space gives the root.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.cvs
"""

from __future__ import annotations

import json
import time

import numpy
from pyscf.data.nist import HARTREE2EV
from pyscf.fci import direct_spin1

from hexs import space as hexs_space
from hexs import states

RESULTS = states.HERE / "results" / "cvs"
# The projected states at the partner's orbitals, which the control shares;
# a relaxed one (`states.EXCITED`) has orbitals of its own.
CASES = [
    n
    for n, (_, suffix) in states.CASES.items()
    if states.VARIANTS[suffix][2] > 0 and suffix not in states.EXCITED
]


def hamiltonian(state: dict) -> numpy.ndarray:
    """H over the whole CAS sector from the state's own `h` and `b`, every
    constant included."""
    e_core, h1, eri = states.active_hamiltonian(state)
    na, nelec = state["nact"], state["nelecas"]
    size = int(numpy.prod(state["shape"]))
    address, h = direct_spin1.pspace(h1, eri, na, nelec, np=size)
    order = numpy.argsort(address)
    return h[numpy.ix_(order, order)] + e_core * numpy.eye(size)


def spin_squared(state: dict) -> numpy.ndarray:
    """S^2 over the whole CAS sector."""
    na, nelec, shape = state["nact"], state["nelecas"], state["shape"]
    size = int(numpy.prod(shape))
    return numpy.array(
        [
            states.spin_op.contract_ss(e.reshape(shape), na, nelec).ravel()
            for e in numpy.eye(size)
        ]
    )


def singlets(h, s2, keep) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The singlet eigenpairs of `h` over the determinants `keep`, the
    vectors full-length columns. H and S^2 commute there, and H is
    diagonalized inside S^2's null space, so no root mixes spins."""
    w, u = numpy.linalg.eigh(s2[numpy.ix_(keep, keep)])
    null = u[:, numpy.abs(w) < 1e-8]
    e, v = numpy.linalg.eigh(null.T @ h[numpy.ix_(keep, keep)] @ null)
    full = numpy.zeros((h.shape[0], len(e)))
    full[keep] = null @ v
    return e, full


def against(h, s2, keep, inside, x, energy: float) -> dict:
    """One root `x` of P H P (P onto `inside`) against H over `keep`."""
    e, v = singlets(h, s2, keep)
    weight = (v.T @ x) ** 2
    k = int(weight.argmax())
    removed = numpy.setdiff1d(keep, inside)
    coupling = h[removed] @ x
    diagonal = h[removed, removed]
    f, w = singlets(h, s2, removed)
    root_coupling = w.T @ h @ x
    return {
        "singlets": len(e),
        "root": k,
        "overlap": float(numpy.sqrt(weight[k])),
        "spread": float(1 - weight[k]),
        "root_energy": float(e[k]),
        "difference": float(e[k] - energy),
        "difference_ev": float((e[k] - energy) * HARTREE2EV),
        "mean": float(weight @ e - energy),
        "completeness": float(weight.sum() - 1),
        "coupling": float(numpy.linalg.norm(coupling)),
        "second_order": float((coupling**2 / (energy - diagonal)).sum()),
        "second_order_roots": float((root_coupling**2 / (energy - f)).sum()),
        "least_gap": float(numpy.abs(energy - diagonal).min()),
        "least_gap_roots": float(numpy.abs(energy - f).min()),
    }


def case(name: str) -> dict:
    state = states.load(name)
    h, s2 = hamiltonian(state), spin_squared(state)
    inside = numpy.sort(state["elements"])
    spec = {k: state[k] for k in ("ras", "max_holes", "max_electrons")}
    spaces = {
        "ras": hexs_space.members(state["nact"], state["nelecas"], spec),
        "cas": numpy.arange(h.shape[0]),
    }
    projected, _ = singlets(h, s2, inside)
    ground = states.load(f"{states.CASES[name][0]}_ground")["energies"][0]
    out = {
        "case": name,
        "spaces": {k: len(v) for k, v in spaces.items()} | {"projected": len(inside)},
        "projected_roots": projected[: len(state["cis"])].tolist(),
        "roots": [],
    }
    for c, energy in zip(state["cis"], state["energies"], strict=True):
        x = c.ravel()
        entry = {
            "energy": energy,
            "above_ground": energy - ground,
            "expectation": float(x @ h @ x),
        }
        for label, keep in spaces.items():
            entry[label] = against(h, s2, keep, inside, x, energy)
        out["roots"].append(entry)
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        start = time.perf_counter()
        out = case(name)
        (RESULTS / f"{name}.json").write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n"
        )
        print(f"{name}: {time.perf_counter() - start:.2f} s")
        for k, r in enumerate(out["roots"]):
            for label in ("ras", "cas"):
                a = r[label]
                print(
                    f"  root {k} {label}: overlap {a['overlap']:.6f} (root {a['root']}"
                    f" of {a['singlets']}), difference {a['difference']:+.3e} Eh "
                    f"({a['difference_ev']:+.4f} eV), second order "
                    f"{a['second_order']:+.3e} / {a['second_order_roots']:+.3e}, gap "
                    f"{a['least_gap']:.2f} / {a['least_gap_roots']:.2f}, mean "
                    f"{a['mean']:.1e}"
                )


if __name__ == "__main__":
    main()
