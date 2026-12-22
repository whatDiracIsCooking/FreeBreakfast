#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/dyall_offroot/: each strongly contracted
class's off-root Dyall block K^(I,J) as plain inner products in the active
space, the reference `tests/device/nevpt2_dyall_offroot_device.rs` holds
`fb_mcscf::nevpt2::intermediates::make_transition` to (#4426).

The port of `experimental/invariant_nevpt2/oracle.py`'s commutator form
(its K alone; the note there, section 7, is the derivation). For a pair of
roots (I, J) and a class with an internal operator nu,

    K^(I,J) = <I| mu^+ [H_act, nu] |J> = <mu I| H_act |nu J> - <mu I| nu H_act J>,

the vectors mu|I>, nu|J> and nu (H_act |J>) formed explicitly with PySCF's
FCI creation and annihilation operators, spin-summed over the channels the
external indices' spins make, in `pc_metrics`' layout (row-major d x d, row
mu, column nu). H_act is sum h1e_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs -
delta_qr E_ps), h1e and h2e[p, q, r, s] = (pr|qs) the case's. Each class's
operator, its row order its index order (E_pq spin-summed, products right
to left):

| class | d     | index     | nu (channel)                                 |
|-------|-------|-----------|----------------------------------------------|
| Sr    | n^3   | (p, q, r) | a_qs E_pr (s)                                |
| Si    | n^3   | (p, q, r) | a^+_qs E_pr (s)                              |
| Sijr  | n     | p         | a^+_ps (s)                                   |
| Srsi  | n     | p         | a_ps (s)                                     |
| Srs   | n^2   | (p, q)    | a_ps a_qt (s, t)                             |
| Sij   | n^2   | (p, q)    | a^+_ps a^+_qt (s, t)                         |
| Sir   | 2 n^2 | (x, p, q) | x=0: d_st E_pq, x=1: -a^+_pt a_qs (s, t)     |

The cases:

- `random_4o4e_seed7`: the prototype's `oracle.random_case(seed=7)`, a
  seeded random active Hamiltonian on 4 orbitals and 4 electrons and its
  two lowest singlet roots, dense eigenvectors. Written whole: h1e, h2e,
  the roots (`ci`, roots x n_alpha_strings x n_beta_strings) and every
  ordered pair's transition dm1, dm2, dm3, f3ca and f3ac
  (`qd_nevpt2_reference.transition_rdms`, bra I, `make_dm123`'s order,
  dm1 in dm2's), with the pair's K.
- `h8_sto3g_sa3_polished`: `qd_nevpt2/`'s case of that name, its three
  roots. Its h1e, h2e, roots and pair RDMs are the committed ones under
  `qd_nevpt2/`, read here and not copied; only the pairs' K are written.

Gates, before anything is written:

- On a root, the oracle's K equals the generator's `pc_dyall` (PySCF's
  `make_*` over the root's own RDMs) to `ROOT_TOL`.
- `h8_sto3g_sa3_polished`'s committed pair RDMs equal
  `transition_rdms` over its committed roots, h1e and h2e to `RDM_TOL`, so
  the K written here are of the RDMs the test reads.

Run from the repository root, on the host (seconds):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/dyall_offroot_reference.py

A rerun agrees to rounding; never hand-edited.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import sys
import types
from importlib.metadata import version

import numpy
import pyscf
from pyscf import fci
from pyscf.fci import addons, direct_spin1, spin_op

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qd_nevpt2_reference as ref  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "dyall_offroot"
QD = DATA / "qd_nevpt2"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/dyall_offroot_reference.py"
)
#: The classes with an internal operator.
KEYS = ("Sr", "Si", "Sijr", "Srsi", "Srs", "Sij", "Sir")
SPINS = (0, 1)
PAIR_KEYS = ("dm1", "dm2", "dm3", "f3ca", "f3ac")
RANDOM_SEED = 7
RANDOM_SHAPE = (4, (2, 2))
H8 = "h8_sto3g_sa3_polished"
H8_SHAPE = (4, (2, 2))
#: The oracle against `pc_dyall` on a root: the prototype's own misses
#: are under 1e-13 (`test_oracle.py`), both double-precision sums of a few
#: hundred terms of order ten.
ROOT_TOL = 1e-10
#: The committed RDMs against a fresh `transition_rdms`, the generator's
#: own `RDM_TOL`.
RDM_TOL = 1e-12


# ------------------------------------------------------------ the operators


def _valid(norb: int, nelec: tuple[int, int]) -> bool:
    return all(0 <= x <= norb for x in nelec)


def _cre(c, norb, nelec, p, s):
    """a^+_{p,s} c, with its sector; None when the sector does not exist."""
    out = (nelec[0] + 1, nelec[1]) if s == 0 else (nelec[0], nelec[1] + 1)
    if c is None or not _valid(norb, out):
        return None, out
    f = addons.cre_a if s == 0 else addons.cre_b
    return f(c, norb, nelec, p), out


def _des(c, norb, nelec, p, s):
    """a_{p,s} c, with its sector; None when the sector does not exist."""
    out = (nelec[0] - 1, nelec[1]) if s == 0 else (nelec[0], nelec[1] - 1)
    if c is None or not _valid(norb, out):
        return None, out
    f = addons.des_a if s == 0 else addons.des_b
    return f(c, norb, nelec, p), out


def _excite(c, norb, nelec, p, q):
    """E_pq c, spin-summed."""
    total = numpy.zeros_like(c)
    for s in SPINS:
        x, mid = _des(c, norb, nelec, q, s)
        x, _ = _cre(x, norb, mid, p, s)
        if x is not None:
            total = total + x
    return total


def class_vectors(key: str, c, norb: int, nelec) -> dict:
    """The class's internal functions on c: per channel, (sector, array of
    shape (d, na, nb)) in the layout's row order; a channel whose sector
    does not exist is left out."""
    n = norb
    out = {}
    if key in ("Sr", "Si"):
        op = _des if key == "Sr" else _cre
        epr = {(p, r): _excite(c, n, nelec, p, r) for p in range(n) for r in range(n)}
        for s in SPINS:
            rows, sector = [], None
            for p, q, r in itertools.product(range(n), repeat=3):
                x, sector = op(epr[p, r], n, nelec, q, s)
                rows.append(x)
            if rows[0] is not None:
                out[(s,)] = (sector, numpy.stack(rows))
    elif key in ("Sijr", "Srsi"):
        op = _cre if key == "Sijr" else _des
        for s in SPINS:
            rows = [op(c, n, nelec, p, s) for p in range(n)]
            if rows[0][0] is not None:
                out[(s,)] = (rows[0][1], numpy.stack([x for x, _ in rows]))
    elif key in ("Srs", "Sij"):
        op = _des if key == "Srs" else _cre
        for s, t in itertools.product(SPINS, repeat=2):
            rows, sector = [], None
            for p, q in itertools.product(range(n), repeat=2):
                x, mid = op(c, n, nelec, q, t)
                x, sector = op(x, n, mid, p, s)
                rows.append(x)
            if rows[0] is not None:
                out[(s, t)] = (sector, numpy.stack(rows))
    elif key == "Sir":
        epq = [
            _excite(c, n, nelec, p, q) for p, q in itertools.product(range(n), repeat=2)
        ]
        for s, t in itertools.product(SPINS, repeat=2):
            first, sector = [], None
            for p, q in itertools.product(range(n), repeat=2):
                x, mid = _des(c, n, nelec, q, s)
                x, sector = _cre(x, n, mid, p, t)
                first.append(x)
            if first[0] is None:
                continue
            second = -numpy.stack(first)
            block0 = numpy.stack(epq) if s == t else numpy.zeros_like(second)
            out[(s, t)] = (sector, numpy.concatenate([block0, second]))
    else:
        raise KeyError(key)
    return out


# ------------------------------------------------------------- the blocks


def apply_h(h1e, h2e, c, nelec) -> numpy.ndarray:
    """H_act c in c's sector, (pq|rs) = h2e[p, r, q, s]."""
    n = h1e.shape[0]
    if sum(nelec) == 0:
        return numpy.zeros_like(c)
    eri = h2e.transpose(0, 2, 1, 3)
    h2 = direct_spin1.absorb_h1e(h1e, eri, n, nelec, 0.5)
    return direct_spin1.contract_2e(h2, c, n, nelec).reshape(c.shape)


def _gram(bra: dict, ket: dict, d: int) -> numpy.ndarray:
    out = numpy.zeros((d, d))
    for ch, (sector, x) in bra.items():
        if ch in ket:
            y = ket[ch][1]
            assert ket[ch][0] == sector, (ch, sector, ket[ch][0])
            out += x.reshape(len(x), -1) @ y.reshape(len(y), -1).T
    return out


def pair_k(h1e, h2e, ci, nelec, key: str, bra: int, ket: int) -> numpy.ndarray:
    """Class `key`'s K^(bra, ket) as plain inner products."""
    norb = h1e.shape[0]
    mu = class_vectors(key, ci[bra], norb, nelec)
    nu = class_vectors(key, ci[ket], norb, nelec)
    d = next(iter(mu.values()))[1].shape[0]
    h_nu = {
        ch: (sector, numpy.stack([apply_h(h1e, h2e, x, sector) for x in xs]))
        for ch, (sector, xs) in nu.items()
    }
    nu_h = class_vectors(key, apply_h(h1e, h2e, ci[ket], nelec), norb, nelec)
    return _gram(mu, h_nu, d) - _gram(mu, nu_h, d)


# -------------------------------------------------------------- the cases


def state(name: str, h1e, h2e, ci, nelec) -> ref.State:
    """A generator `State` carrying what `transition_rdms` reads."""
    norb = h1e.shape[0]
    casci = types.SimpleNamespace(ncore=0, ncas=norb, nelecas=nelec)
    return ref.State(
        name=name,
        record={},
        casci=casci,
        mo=None,
        mo_energy=None,
        ci=list(ci),
        energies=numpy.zeros(len(ci)),
        weights=[1.0 / len(ci)] * len(ci),
        blocks={"h1e": h1e, "h2e": h2e},
    )


def random_case():
    """`oracle.random_case(seed=7)`: h1e, h2e, the two lowest singlet roots
    and every pair's transition RDMs."""
    norb, nelec = RANDOM_SHAPE
    rng = numpy.random.default_rng(RANDOM_SEED)
    h1 = rng.standard_normal((norb, norb))
    h1 = h1 + h1.T
    chol = 0.4 * rng.standard_normal((6, norb, norb))
    chol = chol + chol.transpose(0, 2, 1)
    eri = numpy.einsum("xpq,xrs->pqrs", chol, chol)
    h2 = direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    dim = na * nb
    ham = numpy.empty((dim, dim))
    for col in range(dim):
        unit = numpy.zeros(dim)
        unit[col] = 1.0
        ham[:, col] = direct_spin1.contract_2e(
            h2, unit.reshape(na, nb), norb, nelec
        ).ravel()
    _, vectors = numpy.linalg.eigh(0.5 * (ham + ham.T))
    roots = []
    for vec in vectors.T:
        c = vec.reshape(na, nb)
        if abs(spin_op.spin_square(c, norb, nelec)[0]) < 1e-8:
            roots.append(c)
        if len(roots) == 2:
            break
    h2e = eri.transpose(0, 2, 1, 3).copy()
    name = f"random_4o4e_seed{RANDOM_SEED}"
    rdms, _, _ = ref.transition_rdms(state(name, h1, h2e, roots, nelec))
    return name, h1, h2e, numpy.stack(roots), nelec, rdms


def h8_case():
    """`qd_nevpt2/`'s H8, its committed arrays, the pair RDMs gated
    against a fresh `transition_rdms` over its committed roots."""
    norb, nelec = H8_SHAPE
    load = lambda *p: numpy.load(QD.joinpath(H8, *p))  # noqa: E731
    h1e, h2e, ci = load("h1e.npy"), load("h2e.npy"), load("ci.npy")
    assert h1e.shape == (norb, norb), h1e.shape
    fresh, _, _ = ref.transition_rdms(state(H8, h1e, h2e, ci, nelec))
    miss = 0.0
    rdms = {}
    for pair, want in fresh.items():
        got = {k: load(f"pair_{pair[0]}_{pair[1]}", f"{k}.npy") for k in PAIR_KEYS}
        miss = max(miss, *(numpy.abs(got[k] - want[k]).max() for k in PAIR_KEYS))
        rdms[pair] = got
    assert miss < RDM_TOL, f"{H8}: committed pair RDMs off by {miss}"
    return H8, h1e, h2e, ci, nelec, rdms, float(miss)


def blocks(h1e, h2e, ci, nelec, rdms) -> tuple[dict, float, float]:
    """Every ordered pair's K per class, the largest miss on a root against
    `pc_dyall` and the largest off-root |K|."""
    out, root_miss, size = {}, 0.0, 0.0
    blk = {"h1e": h1e, "h2e": h2e}
    for i, j in itertools.product(range(len(ci)), repeat=2):
        out[i, j] = {key: pair_k(h1e, h2e, ci, nelec, key, i, j) for key in KEYS}
        if i == j:
            want = ref.pc_dyall(blk, rdms[i, j])
            for key in KEYS:
                miss = numpy.abs(out[i, j][key] - want[key]).max()
                root_miss = max(root_miss, float(miss))
        else:
            size = max(size, *(float(numpy.abs(k).max()) for k in out[i, j].values()))
    assert root_miss < ROOT_TOL, f"the oracle off pc_dyall on a root by {root_miss}"
    return out, root_miss, size


def write(path: pathlib.Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy.save(path, numpy.ascontiguousarray(array, dtype=numpy.float64))


def main() -> None:
    cases = []
    name, h1e, h2e, ci, nelec, rdms = random_case()
    k, root_miss, size = blocks(h1e, h2e, ci, nelec, rdms)
    for file, array in (("h1e", h1e), ("h2e", h2e), ("ci", ci)):
        write(OUT / name / f"{file}.npy", array)
    for (i, j), d in rdms.items():
        for key in PAIR_KEYS:
            write(OUT / name / f"pair_{i}_{j}" / f"{key}.npy", d[key])
    cases.append((name, h1e.shape[0], ci, nelec, k, root_miss, size, None))

    name, h1e, h2e, ci, nelec, rdms, rdm_miss = h8_case()
    k, root_miss, size = blocks(h1e, h2e, ci, nelec, rdms)
    cases.append((name, h1e.shape[0], ci, nelec, k, root_miss, size, rdm_miss))

    manifest = []
    for name, norb, ci, nelec, k, root_miss, size, rdm_miss in cases:
        for (i, j), per in k.items():
            for key, array in per.items():
                write(OUT / name / f"pair_{i}_{j}" / f"k_{key}.npy", array)
        manifest.append(
            {
                "name": name,
                "ncas": int(norb),
                "nelecas": list(nelec),
                "nroots": len(ci),
                "inputs": "here" if rdm_miss is None else f"qd_nevpt2/{name}",
                "root_miss_vs_pc_dyall": root_miss,
                "largest_offroot_k": size,
                "committed_rdm_miss": rdm_miss,
            }
        )
    doc = {
        "description": "Each class's Dyall block K^(I,J) = <I|mu^+ [H_act, nu]|J> "
        "over every ordered pair of roots, as plain inner products; "
        "tools/emit/dyall_offroot_reference.py's docstring has the layouts.",
        "provenance": {
            "command": COMMAND,
            "pyscf": pyscf.__version__,
            "numpy": version("numpy"),
        },
        "classes": list(KEYS),
        "tolerances": {"root_vs_pc_dyall": ROOT_TOL, "committed_rdms": RDM_TOL},
        "cases": manifest,
    }
    (OUT / "dyall_offroot.json").write_text(json.dumps(doc, indent=2) + "\n")
    for row in manifest:
        print(
            f"{row['name']}: {row['nroots']} roots; on a root vs pc_dyall "
            f"{row['root_miss_vs_pc_dyall']:.1e}, largest off-root |K| "
            f"{row['largest_offroot_k']:.2f}, committed RDMs "
            f"{row['committed_rdm_miss']}"
        )


if __name__ == "__main__":
    main()
