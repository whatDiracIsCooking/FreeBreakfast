#!/usr/bin/env python3
"""The shared orbitals' response solver, forward and transposed (#6166).

The coupled orbital-CI linear equations of the SA-CASSCF over two singlets
and two triplets, at `sa_harness.py`'s points (`Equations.matrix`), dense:

- **Forward** (`Response.forward`): along a nuclear direction, `U` of
  `dC/dt = C U`, each state's `dc_I/dt` and `dE_I/dt`. `U = κ − ½ Cᵀ S^t C`
  with κ the core-active, core-external and active-external rotations; the
  active-active one is in `dc_I/dt`, and so is the rotation between two
  states of one spin, fixed at the state energies.
- **Transposed** (`Response.transposed`): for a scalar's right-hand sides
  `(g, r_I, w_I)`, in the layout of `soc_adjoint`, one solve, whose
  multipliers come back as `soc_harness.py --adjoint`'s: a `density` that
  meets the core Hamiltonian's derivative, an `overlap` that meets the
  overlap's, and `generator`, the two-electron derivative and nuclear
  repulsion over all `3 n_atom` coordinates.

The core Hamiltonian is `Equations`' matrix and, forward, its derivative
along the direction, a matrix too (`core_derivative`): the transposed solve
needs neither, its `density` is what the derivative meets.

`notes/sa_response.md` derives the equations and documents every file and
bar. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/sa_response.py [--adjoint] [--check]

Without `--adjoint` it runs the checks and writes the forward responses to
`data/sa_response/`. With it, it reads the right-hand sides of
`data/soc_sa_adjoint/<m>_<ham>_rhs.json`, for each molecule and Hamiltonian
that has the file, and writes their multipliers beside it. With `--check`
either writes nothing, holds every committed file to the recomputation and
exits nonzero on any failure.
"""

from __future__ import annotations

import argparse
import sys
import time

import common
import numpy as np
import sa_harness
import soc_harness
import spin_states

OUT = "sa_response"
ADJOINT_OUT = "soc_sa_adjoint"
CASES = sa_harness.CASES
NCAS = sa_harness.NCAS
NDIRECTIONS = sa_harness.NDIRECTIONS
SEED = 6166
NSEEDED = 3

BAR_SOLVE = 1e-11  # every solve's residual, of its right-hand side
BAR_DIFFERENCE = 1e-6  # C U, dc_I/dt, dE_I/dt vs the harness, of the largest
BAR_DOT = 1e-9  # <rhs, forward(v)> vs <transposed(rhs), b(v)>, relative
BAR_GRADIENT = 1e-6  # each state's gradient vs PySCF's, of the largest
BAR_REDUNDANT = 1e-10  # the active-active part vs the CI vectors', relative


def core_derivative(tree, ham: str, ao, d: np.ndarray) -> np.ndarray:
    """The core Hamiltonian's derivative along `d` (PySCF's AO basis):
    analytic for `nr`; for `dlu`, whose own reference has no derivative, the
    harness's Richardson difference of the matrix."""
    if ham == "nr":
        return ao.hcore_t(d)
    coords = tree.mol.atom_coords()
    at = {}
    for h in sa_harness.STEPS:
        for t in (h, -h):
            moved = soc_harness.displaced(tree, coords + t * d.reshape(-1, 3))
            at[t] = sa_harness.core_hamiltonian(moved, ham)
    return soc_harness.richardson(at)[0]


def energy(ints, d, g) -> float:
    """`Σ h D + ½ Σ (pq|rs) Γ` over `ints`' orbitals, no constant."""
    o = ints.nocc
    return float(np.sum(ints.h[:o, :o] * d) + 0.5 * np.sum(ints.coulomb[:o, :o] * g))


def redundant(bra: np.ndarray, ket: np.ndarray, nelec) -> np.ndarray:
    """`⟨bra| E_uv − E_vu |ket⟩`: what an active rotation `κ_uv` does to
    `⟨bra, ket⟩` when `ket` carries it."""
    from pyscf.fci import direct_spin1

    # PySCF's [p, q] is ⟨bra| q† p |ket⟩.
    d1 = direct_spin1.trans_rdm1(bra, ket, NCAS, nelec)
    return d1.T - d1


class Response:
    """The response equations at one converged point: `eq` its `Equations`
    (whose core Hamiltonian is any matrix), `tree` its molecule."""

    def __init__(self, tree, eq, checks):
        from pyscf import scf
        from scipy.linalg import lu_factor

        self.tree, self.eq, self.checks = tree, eq, checks
        mf = scf.RHF(tree.mol)
        self.ao = soc_harness.AoDerivatives(mf)
        self.grad_nuc = mf.nuc_grad_method().grad_nuc().ravel()
        self.npair = eq.pairs[0].size
        self.matrix = eq.matrix()
        self.lu = lu_factor(self.matrix)
        self.lagrangian = eq.fock(*eq.averaged)
        self.linear = eq.fock_response(*eq.averaged)
        self.densities = [
            eq.pair_density(ci, ci, nelec) for _, _, nelec, _, ci in eq.states
        ]

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """The coupled (symmetric) system, refined once."""
        from scipy.linalg import lu_solve

        x = lu_solve(self.lu, rhs)
        x += lu_solve(self.lu, rhs - self.matrix @ x)
        norm = np.linalg.norm(rhs)
        if norm:
            residual = np.linalg.norm(self.matrix @ x - rhs) / norm
            self.checks.bar("residual, of the right-hand side", residual, BAR_SOLVE)
        return x

    def at(self, label: str) -> slice:
        """State `label`'s place in the unknowns."""
        s = self.eq.ci_slices[label]
        return slice(self.npair + s.start, self.npair + s.stop)

    def forward(self, d: np.ndarray, hcore_t: np.ndarray) -> dict:
        """Along `d` (`3 n_atom`), `hcore_t` the core Hamiltonian's
        derivative along it: `u`, `dci` (label: array) and `de` (`dE_I/dt`,
        in the states' order)."""
        eq, o = self.eq, self.eq.nocc
        moved = sa_harness.Integrals(
            hcore_t, self.ao.eri_t(d), self.grad_nuc @ d, eq.c, eq.ncore
        )
        fixed = -0.5 * eq.c.T @ self.ao.overlap(d) @ eq.c
        f = moved.fock(*eq.averaged) + fixed.T @ self.lagrangian
        f[:, :o] += np.einsum("mr,pqmr->pq", fixed[:, :o], self.linear, optimize=True)
        rhs = np.zeros(self.npair + eq.nci)
        rhs[: self.npair] = -eq.rotation(f)
        for w, (label, _, nelec, _, ci) in zip(eq.weights, eq.states, strict=True):
            v = ci.ravel()
            r = np.zeros(v.size)
            for k, unit in enumerate(np.eye(v.size)):
                pair = eq.pair_density(unit.reshape(ci.shape), ci, nelec)
                r[k] = energy(moved, *pair) + 2 * np.sum(eq.fock(*pair) * fixed)
            rhs[self.at(label)] = -2 * w * (r - v * (v @ r))
        x = self.solve(rhs)
        u = fixed + eq.kappa(x[: self.npair])
        de = [
            energy(moved, *pair) + self.grad_nuc @ d + 2 * np.sum(eq.fock(*pair) * u)
            for pair in self.densities
        ]
        dci = {st[0]: x[self.at(st[0])].reshape(st[4].shape) for st in eq.states}
        return {"u": u, "dci": dci, "de": np.array(de)}

    def scalar(self, rhs: dict, moved: dict) -> float:
        """`½ ⟨g, U⟩ + Σ ⟨r_I, dc_I/dt⟩ + Σ w_I dE_I/dt` of `forward`'s
        responses."""
        total = 0.5 * np.sum(self.rotation_rhs(rhs["orbital"]) * moved["u"])
        for w, de, (label, *_) in zip(
            rhs["weights"], moved["de"], self.eq.states, strict=True
        ):
            total += np.sum(rhs["ci"][label] * moved["dci"][label]) + w * de
        return float(total)

    def rotation_rhs(self, orbital: np.ndarray) -> np.ndarray:
        """`g`, antisymmetric, from its active columns."""
        act = slice(self.eq.ncore, self.eq.nocc)
        g = np.zeros((self.eq.nmo,) * 2)
        g[:, act] = orbital
        g[act, :] = -orbital.T
        assert np.abs(g[act, act] - orbital[act]).max() <= 1e-14 * max(
            np.abs(orbital).max(), 1e-300
        )
        return g

    def redundancy(self, rhs: dict) -> float:
        """The active-active part of `g` against the one its `r_I` imply, of
        `g`'s largest element: zero for a scalar that an active rotation
        carried by the orbitals and the CI vectors together leaves alone."""
        want = np.zeros((NCAS, NCAS))
        for label, _, nelec, _, ci in self.eq.states:
            want += redundant(rhs["ci"][label], ci, nelec)
        got = rhs["orbital"][self.eq.ncore : self.eq.nocc]
        scale = max(np.abs(rhs["orbital"]).max(), 1e-300)
        return float(np.abs(got - want).max() / scale)

    def transposed(self, rhs: dict) -> dict:
        """The multipliers of `rhs`: `orbital` (`g`'s active columns,
        `nmo × ncas`), `ci` (label: `r_I`) and `weights` (`w_I`, in the
        states' order). `density` and `overlap` are over the MOs, symmetric.

        `g`'s active-active part meets `κ_uv = 0`: the rotation is in
        `dc_I/dt`, where `r_I` carries it (`redundancy`)."""
        eq, o = self.eq, self.eq.nocc
        # The states' own energies: stationary in c_I, not in the orbitals.
        d, g = np.zeros((o,) * 2), np.zeros((o,) * 4)
        for w, (di, gi) in zip(rhs["weights"], self.densities, strict=True):
            d += w * di
            g += w * gi
        source = np.zeros(self.npair + eq.nci)
        source[: self.npair] = self.rotation_rhs(rhs["orbital"])[eq.pairs]
        source[: self.npair] += eq.rotation(eq.fock(d, g))
        for label, _, _, _, ci in eq.states:
            v, r = ci.ravel(), rhs["ci"][label].ravel()
            source[self.at(label)] = r - v * (v @ r)
        x = self.solve(source)

        # The CI multipliers, as densities on top of the states' own.
        for w, (label, _, nelec, _, ci) in zip(eq.weights, eq.states, strict=True):
            v, z = ci.ravel(), x[self.at(label)]
            z = -2 * w * (z - v * (v @ z))
            dz, gz = eq.pair_density(z.reshape(ci.shape), ci, nelec)
            d += dz
            g += gz
        # The orbital ones, against the averaged densities.
        kappa = eq.kappa(x[: self.npair])
        d_av, g_av = eq.averaged
        density = np.zeros((eq.nmo,) * 2)
        density[:o, :o] = d
        density[:, :o] -= 2 * kappa[:, :o] @ d_av
        turned = -2 * np.einsum("pq,qrst->prst", kappa[:, :o], g_av, optimize=True)
        turned[:o] += 0.5 * g
        # What meets −½ Cᵀ S^t C.
        fixed = 2 * eq.fock(d, g) + 2 * self.lagrangian @ kappa
        fixed[:, :o] -= 2 * np.einsum(
            "pq,pqmr->mr", kappa[:, :o], self.linear[:, :o], optimize=True
        )
        return {
            "density": soc_harness.symmetric(density),
            "overlap": -0.5 * soc_harness.symmetric(fixed),
            "generator": self.two_electron(turned)
            + np.sum(rhs["weights"]) * self.grad_nuc,
        }

    def two_electron(self, g: np.ndarray) -> np.ndarray:
        """`Σ (pr|st)^{A x} g_prst`, `3 n_atom`, p any orbital and the rest
        core or active, all four centres moving."""
        occ = self.eq.c[:, : self.eq.nocc]
        full = np.einsum(
            "prst,mp,nr,ls,kt->mnlk", g, self.eq.c, occ, occ, occ, optimize=True
        )
        full = (
            full
            + full.transpose(1, 0, 2, 3)
            + full.transpose(2, 3, 0, 1)
            + full.transpose(3, 2, 0, 1)
        )
        per_ao = -np.einsum("xmnls,mnls->xm", self.ao.ip1, full)
        natm = self.tree.mol.natm
        out = [per_ao[:, self.ao.atom_of == a].sum(axis=1) for a in range(natm)]
        return np.array(out).ravel()

    def along(self, solved: dict, d: np.ndarray, hcore_t: np.ndarray) -> float:
        """The multipliers' contraction along `d`."""
        c = self.eq.c
        return float(
            np.sum(solved["density"] * (c.T @ hcore_t @ c))
            + np.sum(solved["overlap"] * (c.T @ self.ao.overlap(d) @ c))
            + solved["generator"] @ d
        )

    def gradient(self, solved: dict) -> np.ndarray:
        """The multipliers' contraction over every coordinate, `3 n_atom`,
        with the core Hamiltonian `T + V`."""
        size = 3 * self.tree.mol.natm
        return np.array(
            [self.along(solved, e, self.ao.hcore_t(e)) for e in np.eye(size)]
        )

    def seeded(self, rng) -> dict:
        """A random right-hand side of every part, its active-active part
        the one its CI part implies."""
        eq = self.eq
        ci = {st[0]: rng.standard_normal(st[4].shape) for st in eq.states}
        orbital = rng.standard_normal((eq.nmo, NCAS))
        orbital[eq.ncore : eq.nocc] = sum(
            redundant(ci[st[0]], st[4], st[2]) for st in eq.states
        )
        weights = rng.standard_normal(len(eq.states))
        return {"orbital": orbital, "ci": ci, "weights": weights}


def redundancy_convention(eq, checks) -> None:
    """`redundant`'s sign and order: `⟨a|H|c⟩` of a random a does not see an
    active rotation carried by orbitals and vectors together."""
    rng = np.random.default_rng(SEED)
    act = slice(eq.ncore, eq.nocc)
    for label, _, nelec, _, ci in eq.states:
        a = rng.standard_normal(ci.shape)
        f = eq.fock(*eq.pair_density(a, ci, nelec))[act, act]
        ham = eq.sectors[nelec]
        ha, hc = ((ham @ v.ravel()).reshape(ci.shape) for v in (a, ci))
        got = 2 * (f - f.T)
        want = redundant(hc, a, nelec) + redundant(ha, ci, nelec)
        checks.bar(
            f"active rotation, orbitals vs vectors: {label[:-1]}",
            np.abs(got - want).max() / np.abs(want).max(),
            BAR_REDUNDANT,
        )


def dot_check(solver, rhs: dict, solved: dict, moves, what: str) -> None:
    """The multipliers against the forward responses along every direction
    of `moves` (d, `hcore_t`, responses), of the largest."""
    got = np.array([solver.along(solved, d, h) for d, h, _ in moves])
    want = np.array([solver.scalar(rhs, moved) for _, _, moved in moves])
    error = float(np.abs(got - want).max() / np.abs(want).max())
    solver.checks.bar(f"transposed vs forward, relative: {what}", error, BAR_DOT)


def setup(name: str, ham: str, checks) -> tuple:
    """The solver at `name`'s committed `ham` point, and along each of the
    harness's directions the core derivative and the forward responses."""
    p = sa_harness.committed_point(name, ham)
    solver = Response(p["tree"], p["eq"], checks)
    dirs = np.load(common.DATA / f"{sa_harness.OUT}/{name}_directions.npy")
    moves = []
    for d in dirs.T:
        hcore_t = core_derivative(p["tree"], ham, solver.ao, d)
        moves.append((d, hcore_t, solver.forward(d, hcore_t)))
    return p, solver, moves


def build(name: str, ham: str, checks) -> dict:
    """The forward responses of `name` under `ham` (path: value), and every
    check at the point."""
    t0 = time.perf_counter()
    p, solver, moves = setup(name, ham, checks)
    eq = solver.eq
    t_forward = time.perf_counter() - t0
    redundancy_convention(eq, checks)
    arrays = {}
    for k, (_, _, moved) in enumerate(moves):
        stem = f"{name}_{ham}_d{k}"
        parts = {"dmo": spin_states.coefficients_to_tree(p["tree"], eq.c @ moved["u"])}
        parts["denergies"] = moved["de"]
        parts.update({f"dci_{label}": x for label, x in moved["dci"].items()})
        for key, value in parts.items():
            want = np.load(common.DATA / f"{sa_harness.OUT}/{stem}_{key}.npy")
            checks.bar(
                f"forward vs differenced, {ham}: {key.split('_')[0]}",
                soc_harness.response_error(want, value),
                BAR_DIFFERENCE,
            )
        del parts["dmo"]
        for key, value in {"u": moved["u"], **parts}.items():
            arrays[f"{OUT}/{stem}_{key}"] = value

    rng = np.random.default_rng(SEED)
    t1 = time.perf_counter()
    for _ in range(NSEEDED):
        rhs = solver.seeded(rng)
        dot_check(solver, rhs, solver.transposed(rhs), moves, "seeded")
    t_solve = (time.perf_counter() - t1) / NSEEDED
    if ham == "nr":
        want = sa_harness.state_gradients({"eq": eq, "tree": p["tree"], "c": p["c"]})
        zero = {st[0]: np.zeros_like(st[4]) for st in eq.states}
        for k, weights in enumerate(np.eye(len(eq.states))):
            rhs = {
                "orbital": np.zeros((eq.nmo, NCAS)),
                "ci": zero,
                "weights": weights,
            }
            got = solver.gradient(solver.transposed(rhs))
            checks.bar(
                "transposed dE_I vs PySCF's gradient, of the largest",
                np.abs(got - want[k]).max() / np.abs(want[k]).max(),
                BAR_GRADIENT,
            )
    print(
        f"{name} {ham}: {len(solver.matrix)} unknowns, the forward responses "
        f"{t_forward:.1f} s, a transposed solve and its check {t_solve:.2f} s, "
        f"total {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return arrays


def adjoint_build(name: str, ham: str, checks) -> dict:
    """The multipliers (path: value) of every target of `name`'s committed
    right-hand sides under `ham`; none without the file."""
    path = f"{ADJOINT_OUT}/{name}_{ham}_rhs.json"
    if not (common.DATA / path).exists():
        return {}
    t0 = time.perf_counter()
    meta = common.load_json(path)
    _, solver, moves = setup(name, ham, checks)
    eq = solver.eq
    assert meta["states"] == [st[0] for st in eq.states]
    assert (meta["nmo"], meta["ncore"], meta["ncas"]) == (eq.nmo, eq.ncore, NCAS)
    arrays = {}
    for target in meta["targets"]:
        rhs = {
            "orbital": np.array(target["orbital"]).reshape((eq.nmo, NCAS), order="F"),
            "ci": {
                st[0]: np.array(r).reshape(st[4].shape, order="F")
                for st, r in zip(eq.states, target["ci"], strict=True)
            },
            "weights": np.array(target["weights"]),
        }
        checks.bar(
            "g's active-active part vs its CI part's, of the largest",
            solver.redundancy(rhs),
            BAR_REDUNDANT,
        )
        solved = solver.transposed(rhs)
        dot_check(solver, rhs, solved, moves, "targets")
        pre = f"{ADJOINT_OUT}/{name}_{ham}_{target['name']}"
        arrays[f"{pre}_density"] = soc_harness.packed(solved["density"])
        arrays[f"{pre}_overlap"] = soc_harness.packed(solved["overlap"])
        arrays[f"{pre}_generator"] = solved["generator"]
    print(
        f"{name} {ham}: {len(meta['targets'])} targets, "
        f"{time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return arrays


def main() -> int:
    from pyscf import lib

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; assert the bars and that the committed files are current",
    )
    parser.add_argument(
        "--adjoint",
        action="store_true",
        help="only the transposed solves of soc_sa_adjoint's right-hand sides",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    checks = soc_harness.Checks()
    arrays = {}
    # As sa_harness: one thread in PySCF's own loops.
    with lib.with_omp_threads(1):
        for name in CASES:
            for ham in sa_harness.HAMILTONIANS:
                make = adjoint_build if args.adjoint else build
                arrays.update(make(name, ham, checks))
    if not arrays:
        checks.failures.append(f"no {ADJOINT_OUT}/<m>_<ham>_rhs.json to solve for")
    written = 0
    for path, value in arrays.items():
        stale = sa_harness.staleness(path, value)
        if args.check:
            checks.bar("committed files vs recomputation", stale, sa_harness.BAR_STALE)
        elif stale > sa_harness.BAR_STALE:
            common.save(path, value)
            written += 1
    if not args.check:
        print(f"wrote {written} of {len(arrays)} files")
    checks.report()
    print(f"total: {time.perf_counter() - start:.2f} s")
    if checks.failures:
        for failure in checks.failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
