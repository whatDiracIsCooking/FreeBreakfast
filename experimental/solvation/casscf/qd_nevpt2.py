#!/usr/bin/env python3
"""QD-NEVPT2 in the averaged field, SC and PC: the energies and each state's
relaxed dipole (#6414; `../README.md`, "`nonequilibrium`").

    H_eff = diag(E_I + g_I) + H2,    H_eff c_P = W_P c_P

`H2` is the symmetrized matrix of couplings of the averaged roots, by
`tools/emit/qd_nevpt2_reference.py`'s functions (`sc_qd`, `pc_qd`) on a
`State` built at any orbitals, CI vectors and `Fbar`, which stands in it as
`h + Fbar`. The core and virtuals are canonical over the Fock matrix of the
**averaged** density, `fock_weights` its weights: where `H2` alone reads the
weights at a fixed `Fbar`.

**A state's density.** With `rho` symmetric over the roots, `c_P c_P^T` for a
state, and `E[rho] = tr rho H_eff`,

    dE[rho]/dh = sum_IJ rho_IJ D_IJ + D2 + D_z
    D2 = tr rho dH2/dFbar
    s  = sum_IJ rho_IJ d<I|H + Fbar|J>/dx + tr rho dH2/dx
         + C[K(sum_I rho_II Delta_I + sum_(I != J) rho_IJ D_IJ + D2)]
    H z = -s

at `nevpt2_response`'s names, the first two of `s` at a fixed `Fbar`. `c_P`
needs no response: it is `H_eff`'s eigenvector. `<I|H + Fbar|J>` is zero at
every converged point and in no energy here, so its own total derivative is
zero: leaving the pair out of the density and of `s` together changes only the
split between `D_IJ` and `D_z`, out of one of them the result. `relaxed` takes
any `rho`, so one of trace zero is a coupling's.

**Off the point** the roots lose their orthogonality, where the overlap of two
is still taken as zero in `H2`, and are no eigenvectors: PC's Dyall matrix has
`nevpt2`'s residual metric. The two choices move the split between `D2`,
`dH2/dx` and `z`, not their sum.

PC is at `nevpt2.SMOOTH_CUT` in the differences and in every energy they are
compared with. Run as a script this differences `H2` for `CASES` into
`data/qd_nevpt2/` (one contraction by argument):
`<case>_<method>_<contraction>_d2.npy`, AO x AO x pair, and `_gradient.npy`,
`field`'s layout x pair, the pairs I >= J row by row. From the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/qd_nevpt2.py [sc|pc]
"""

from __future__ import annotations

import itertools
import sys
import time
import types
from collections.abc import Sequence
from dataclasses import dataclass

import common
import field
import nevpt2
import nevpt2_response as response
import numpy as np
import solve
import source
from pyscf import fci, lib

generator = nevpt2.quasi_degenerate

# (case, method key) of the written differences.
CASES = [("skewed_sa3", "iefpcm")]
# `solve.MARGIN` for the multipliers: at its own 100, MINRES stops at 1.5
# times the residual asked for on a source with a large turn of two roots.
MARGIN = 1e4


def _dyall(blocks: dict, rdms: dict) -> dict[str, np.ndarray]:
    """The generator's `pc_dyall` with `nevpt2`'s residual metric."""
    own = _generated_dyall(blocks, rdms)
    shift = generator.pc_metrics(blocks, rdms["residual"], 0.0)
    return {key: k + shift[key][0] for key, k in own.items()}


_generated_dyall = generator.pc_dyall


def _electrons(functional: field.Functional) -> tuple[int, int]:
    electrons, _ = functional.case["cas"]
    return electrons // 2, electrons // 2


@dataclass(frozen=True)
class Roots:
    """The averaged roots over one set of orbitals: what `Fbar` does not
    change."""

    integrals: nevpt2.Integrals
    # C-contiguous alpha x beta matrices.
    ci: tuple[np.ndarray, ...]
    fock_weights: np.ndarray
    # Per ordered pair (I, J) `make_dm1234`'s four, bra I, dm1 as dm2 has it.
    rdms: dict

    @classmethod
    def of(
        cls,
        functional: field.Functional,
        mo: np.ndarray,
        ci: Sequence[np.ndarray],
        fock_weights: np.ndarray | None = None,
    ) -> Roots:
        """At the orthonormal `mo` and one normalized vector a root;
        `fock_weights` are the functional's if not given."""
        weights = functional.weights if fock_weights is None else fock_weights
        integrals = nevpt2.Integrals.of(functional, mo)
        return cls._over(integrals, ci, np.asarray(weights))

    @classmethod
    def _over(cls, integrals, ci, weights) -> Roots:
        assert len(ci) == len(weights)
        assert all(abs(np.linalg.norm(c) - 1) < field.NORMALIZED for c in ci)
        ci = tuple(np.array(c, order="C", copy=True) for c in ci)
        space = integrals.ncas, _electrons(integrals.functional)
        rdms = {}
        for i, j in itertools.product(range(len(ci)), repeat=2):
            four = fci.rdm.make_dm1234("FCI4pdm_kern_sf", ci[i], ci[j], *space)
            rdms[i, j] = (four[0].T, *four[1:])
        return cls(integrals, ci, weights, rdms)

    def moved(self, ci: Sequence[np.ndarray]) -> Roots:
        """Other vectors over the same orbitals."""
        return self._over(self.integrals, ci, self.fock_weights)

    def turned(self, mo: np.ndarray) -> Roots:
        """The same vectors over other orbitals."""
        integrals = nevpt2.Integrals.of(self.integrals.functional, mo)
        return Roots(integrals, self.ci, self.fock_weights, self.rdms)

    def state(self, fock: np.ndarray, energies: np.ndarray) -> generator.State:
        """The generator's `State`, over `h + fock`; `energies` are `H_eff`'s
        zeroth order."""
        here = self.integrals
        own = [self.rdms[r, r][0].T for r in range(len(self.ci))]
        gamma = np.tensordot(self.fock_weights, own, 1)
        canonical = here.canonical(fock, (gamma + gamma.T) / 2)
        mol, hcore = here.functional.mol, here.functional.hcore + fock
        casci = types.SimpleNamespace(
            ncore=here.ncore,
            ncas=here.ncas,
            nelecas=_electrons(here.functional),
            mol=mol,
            get_hcore=lambda: hcore,
            energy_nuc=mol.energy_nuc,
        )
        return generator.State(
            name=here.functional.case["name"],
            record={},
            casci=casci,
            mo=canonical.mo,
            mo_energy=canonical.energies,
            ci=list(self.ci),
            energies=energies,
            weights=list(self.fock_weights),
            blocks=canonical.blocks,
        )

    def _pairs(self, state: generator.State) -> dict:
        """The RDMs the generator's functions read, and of each root's own
        pair those from it to its residual, `nevpt2.Canonical.rdms`' second."""
        h1, h2e = state.blocks["h1e"], state.blocks["h2e"]
        ncas, nelec = state.casci.ncas, state.casci.nelecas
        pairs = {}
        for key, (dm1, dm2, dm3, dm4) in self.rdms.items():
            pairs[key] = {
                "dm1": dm1,
                "dm2": dm2,
                "dm3": dm3,
                "f3ca": np.einsum(generator.F3CA, h2e, dm4, optimize=True),
                "f3ac": np.einsum(generator.F3AC, h2e, dm4, optimize=True),
            }
        aaaa = h2e.transpose(0, 2, 1, 3)
        h2 = fci.direct_spin1.absorb_h1e(h1, aaaa, ncas, nelec, 0.5)
        for r, c in enumerate(self.ci):
            sigma = fci.direct_spin1.contract_2e(h2, c, ncas, nelec)
            left = np.ascontiguousarray(sigma - np.vdot(c, sigma) * c)
            shift = fci.rdm.make_dm123("FCI3pdm_kern_sf", c, left, ncas, nelec)
            pairs[r, r]["residual"] = {
                "dm1": shift[0].T,
                "dm2": shift[1],
                "dm3": shift[2],
            }
        return pairs

    def solved(
        self,
        fock: np.ndarray,
        energies: np.ndarray,
        contraction: str,
        cut: float | None = None,
    ) -> tuple[generator.State, dict, list]:
        """The generator's `State`, its `sc_qd` or `pc_qd` there, and the
        classes PC refuses, empty for SC. `cut` is PC's, `nevpt2.e2`'s."""
        assert contraction in nevpt2.CONTRACTIONS, contraction
        assert cut is None or contraction == "pc", "SC has no metric to cut"
        state = self.state(fock, energies)
        pairs = self._pairs(state)
        sc, _ = generator.sc_qd(state, pairs)
        if contraction == "sc":
            return state, sc, []
        with lib.temporary_env(
            generator, PC_TAU=cut or generator.PC_TAU, pc_dyall=_dyall
        ):
            pc, report = generator.pc_qd(state, pairs, sc)
        # Under `spectrum`'s names, with its counts.
        named = {k.removeprefix("pc_"): v for k, v in pc.items()}
        return state, named, report["refusals"]

    def second(
        self, fock: np.ndarray, contraction: str, cut: float | None = None
    ) -> np.ndarray:
        """`H2`, root x root, symmetrized, hartree."""
        zero = np.zeros(len(self.ci))
        _, found, _ = self.solved(fock, zero, contraction, cut)
        return (found["heff2"] + found["heff2"].T) / 2


@dataclass(frozen=True)
class Effective:
    """`H_eff` over the averaged roots and its states, by energy."""

    # E_I + g_I, and H2.
    zeroth: np.ndarray
    second: np.ndarray
    # W_P, and c_P one a column, its largest component positive.
    energies: np.ndarray
    vectors: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        return np.diag(self.zeroth) + self.second

    def mixing(self, bra: int, ket: int | None = None) -> np.ndarray:
        """`rho` of state `bra`, or of a pair, symmetrized."""
        p = self.vectors[:, bra]
        rho = np.outer(p, p if ket is None else self.vectors[:, ket])
        return (rho + rho.T) / 2


def effective(
    functional: field.Functional,
    point: field.Point,
    contraction: str,
    cut: float | None = None,
    fock_weights: np.ndarray | None = None,
) -> Effective:
    """`H_eff` at `point`, in its own `Fbar`."""
    roots = Roots.of(functional, point.mo, point.ci, fock_weights)
    zeroth = point.energies + point.field_energies
    _, found, _ = roots.solved(point.fock, zeroth, contraction, cut)
    second = (found["heff2"] + found["heff2"].T) / 2
    return Effective(zeroth, second, found["eigenvalues"], found["eigenvectors"])


@dataclass(frozen=True)
class Derivatives:
    """`H2`'s at `point`, every root pair's: `tr rho` of either is a state's."""

    # dH2/dFbar: AO x AO x root x root.
    density: np.ndarray
    # dH2/dx at a fixed Fbar: `field`'s layout x root x root.
    gradient: np.ndarray

    def of(self, rho: np.ndarray) -> response.Correlation:
        return response.Correlation(
            np.tensordot(self.density, rho, 2), np.tensordot(self.gradient, rho, 2)
        )


def derivatives(
    functional: field.Functional, point: field.Point, contraction: str
) -> Derivatives:
    """One five-point difference an MO pair, a rotation and a CI element, as
    `nevpt2_response.correlation`'s, each of the whole matrix."""
    how = response.WAYS[contraction]
    here = Roots.of(functional, point.mo, point.ci)
    n, nmo, fock = len(point.ci), point.mo.shape[1], point.fock
    h = step(here, fock, contraction)

    left = functional.scf.get_ovlp() @ point.mo
    density = np.zeros((nmo, nmo, n, n))
    for i, j in zip(*np.tril_indices(nmo), strict=True):
        pair = np.outer(left[:, i], left[:, j])
        pair = (pair + pair.T) / 2
        density[i, j] = density[j, i] = nevpt2.five_point(
            lambda t, pair=pair: here.second(fock + t * pair, *how), h
        )
    density = np.einsum("mi,ijrs,nj->mnrs", point.mo, density, point.mo, optimize=True)

    columns = []
    for p, q in np.argwhere(functional._pairs):

        def turned(t, p=p, q=q):
            # C exp(kappa) of one element, kappa_pq = t.
            mo = point.mo.copy()
            mo[:, q] = np.cos(t) * point.mo[:, q] + np.sin(t) * point.mo[:, p]
            mo[:, p] = np.cos(t) * point.mo[:, p] - np.sin(t) * point.mo[:, q]
            return here.turned(mo).second(fock, *how)

        columns.append(nevpt2.five_point(turned, h))
    for root, c in enumerate(point.ci):
        for at in np.ndindex(c.shape):

            def moved(t, root=root, c=c, at=at):
                vector = c.copy()
                vector[at] += t
                ci = list(point.ci)
                ci[root] = vector / np.linalg.norm(vector)
                return here.moved(ci).second(fock, *how)

            columns.append(nevpt2.five_point(moved, h))
    gradient = np.array(columns).reshape(-1, n * n)
    gradient = [functional.project(point, g) for g in gradient.T]
    return Derivatives(density, np.stack(gradient, -1).reshape(-1, n, n))


def step(here: Roots, fock: np.ndarray, contraction: str) -> float:
    """`nevpt2_response.step`'s, the spacing the averaged Fock matrix's."""
    if contraction == "pc":
        return response.STEP
    energies = here.state(fock, np.zeros(len(here.ci))).mo_energy
    nocc = here.integrals.ncore + here.integrals.ncas
    spaces = energies[: here.integrals.ncore], energies[nocc:]
    gap = min(np.diff(e).min(initial=np.inf) for e in spaces)
    return min(response.STEP, gap * response.GAP_SHARE)


def read(name: str, key: str, contraction: str) -> Derivatives:
    """The written `derivatives` at `solve.harness(name, key)`."""
    stem = common.DATA / "qd_nevpt2" / f"{name}_{key}_{contraction}"
    n = len(common.case(name)["weights"])
    parts = []
    for part in ("d2", "gradient"):
        packed = np.load(f"{stem}_{part}.npy")
        full = np.zeros((*packed.shape[:-1], n, n))
        for k, (i, j) in enumerate(zip(*np.tril_indices(n), strict=True)):
            full[..., i, j] = full[..., j, i] = packed[..., k]
        parts.append(full)
    return Derivatives(*parts)


@dataclass(frozen=True)
class Relaxed:
    """`dE[rho]/dh` and its pieces, AO matrices and `field`'s gradients."""

    # sum rho_II D_I, and sum_(I != J) rho_IJ D_IJ.
    roots: np.ndarray
    pairs: np.ndarray
    # D2, and dH2/dx.
    correlation: response.Correlation
    # sum_IJ rho_IJ d<I|H + Fbar|J>/dx, and C[K(.)] of what reads Fbar.
    zeroth: np.ndarray
    field: np.ndarray
    # What reads Fbar: sum rho_II Delta_I + `pairs` + D2.
    reader: np.ndarray
    multipliers: response.Multipliers

    @property
    def source(self) -> np.ndarray:
        return self.zeroth + self.correlation.gradient + self.field

    @property
    def total(self) -> np.ndarray:
        """The relaxed AO density."""
        relaxed = self.multipliers.densities.sum(axis=0)
        return self.roots + self.pairs + self.correlation.density + relaxed


def relaxed(
    functional: field.Functional,
    point: field.Point,
    rho: np.ndarray,
    second: Derivatives,
    kernel: bool = True,
    pairs: bool = True,
) -> Relaxed:
    """The relaxed density of `rho` at a stationary `point`. `kernel` leaves
    `K(D2)` out of the source: wrong, and for showing it. `pairs` leaves
    `rho_IJ <I|H + Fbar|J>` out throughout, which changes the split alone."""
    n = len(point.ci)
    diagonal = np.diag(rho)
    correlation = second.of(rho)
    own = np.tensordot(diagonal, point.densities, 1)
    zeroth = sum(diagonal[r] * functional.root_gradient(point, r) for r in range(n))
    between = np.zeros_like(own)
    for i, j in itertools.combinations(range(n), 2) if pairs else ():
        between += 2 * rho[i, j] * source.pair_density(functional, point, i, j)
        zeroth = zeroth + 2 * rho[i, j] * source.pair_gradient(functional, point, i, j)
    reader = own - diagonal.sum() * point.average + between
    reader = reader + correlation.density if kernel else reader
    moving = source.field_source(functional, point, reader)
    rhs = zeroth + correlation.gradient + moving
    with lib.temporary_env(solve, MARGIN=MARGIN):
        found = response.multipliers(functional, point, rhs)
    return Relaxed(own, between, correlation, zeroth, moving, reader, found)


def main() -> int:
    for name, key in CASES:
        functional, point = solve.harness(name, key)
        for contraction in sys.argv[1:] or nevpt2.CONTRACTIONS:
            start = time.perf_counter()
            found = derivatives(functional, point, contraction)
            i, j = np.tril_indices(len(point.ci))
            stem = f"qd_nevpt2/{name}_{key}_{contraction}"
            common.save(f"{stem}_d2", found.density[..., i, j])
            common.save(f"{stem}_gradient", found.gradient[..., i, j])
            print(f"{stem}: {time.perf_counter() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
