"""The state-averaged functional of any orbitals and CI vectors, and its
first derivatives (#5897; `../README.md`, "`nonequilibrium`").

    E_SA(C, c_1..c_n) = sum_I w_I <I|H|I> + G(Dbar),  Dbar = sum_I w_I D_I

`Functional.of(case, method)` is one case in water, `at(mo, ci)` its `Point`
at orthonormal orbitals and normalized CI vectors that need not be
stationary. The surface, `K`, `R` and the potentials are PySCF's `PCM`'s;
the vacuum gradient is `newton_casscf.gen_g_hop`'s, over a CASSCF whose
`get_hcore` returns `h + Fbar`.

**A direction** `x = (kappa, dc_1..dc_n)` is one vector, laid out as
`gen_g_hop`'s:

- `kappa`: the entries p > q of an antisymmetric matrix over
  `uniq_var_indices` (active-core, virtual-core, virtual-active), row-major
  in (p, q). The orbitals move to `C exp(kappa)`, so kappa_pq turns orbital
  q into p: `dC_q = C_p kappa_pq`.
- `dc_r`: root r's whole alpha x beta matrix, row-major, the roots one after
  another, `c_r . dc_r = 0`. The vector moves to `(c_r + dc_r) / |c_r +
  dc_r|`. No weight and no root of two is folded into `dc_r`.

**A gradient** is the plain partial derivative in those coordinates:
`dE = g @ x`. So its orbital block is `2 (F - F^T)_pq` with `F` the averaged
generalized Fock matrix (`gen_g_hop`'s, twice `mc1step`'s), its block of root
r `2 w_r (H + Fbar - e_r) c_r`, orthogonal to `c_r`.

The CASSCF here carries no spin penalty: `fix_spin_`, which
`emit.casscf` puts on a state average, adds `S^2` to the CI's `H`, and so to
`gen_g_hop`'s gradient at a vector that is not of one spin.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import common
import numpy as np
from pyscf import fci, mcscf
from pyscf.mcscf import newton_casscf
from scipy.linalg import expm, expm_frechet

# How far an input may be from orthonormal.
NORMALIZED = 1e-10


@dataclass(frozen=True)
class Solvent:
    """PySCF's `PCM` with its response matrix formed. `v` is the potential of
    a density at the surface points, the nuclei's less the electrons'."""

    model: object
    # Q, the symmetric half of K^-1 R: q_sym = Q v.
    response: np.ndarray

    @classmethod
    def of(cls, model) -> Solvent:
        terms = model._intermediates
        q = np.linalg.solve(terms["K"], terms["R"])
        return cls(model, (q + q.T) / 2)

    def potentials(self, densities: np.ndarray) -> np.ndarray:
        """`v` of each of a stack of AO densities, nuclei included."""
        return self.model.v_grids_n - self.model._get_v(densities)

    def fock(self, charges: np.ndarray) -> np.ndarray:
        """`-(mn|P) q_P`."""
        return self.model._get_vmat(charges)[0]

    def kernel(self, density: np.ndarray) -> np.ndarray:
        """`K(dD)`, the change of `Fbar` with `Dbar`: an AO matrix of a
        symmetric AO density change (no nuclei)."""
        return self.fock(self.response @ -self.model._get_v(density[None])[0])


@dataclass(frozen=True)
class Point:
    """The functional at `mo` and `ci`: AO densities and matrices, hartree."""

    mo: np.ndarray
    # One alpha x beta matrix a root.
    ci: tuple[np.ndarray, ...]
    # D_I, one after another, and Dbar.
    densities: np.ndarray
    average: np.ndarray
    # v_I (nuclei included), one a row, and vbar.
    potentials: np.ndarray
    potential: np.ndarray
    # qbar = Q vbar, and Fbar = -(mn|P) qbar_P.
    charges: np.ndarray
    fock: np.ndarray
    # E_I = <I|H|I>, H the vacuum's, nuclei included.
    energies: np.ndarray
    # g_I = qbar . v_I - 1/2 qbar . vbar: E_I + g_I is root I's energy.
    field_energies: np.ndarray
    # G(Dbar) = 1/2 qbar . vbar.
    solvation: float
    # E_SA.
    energy: float


@dataclass(frozen=True)
class Functional:
    """`E_SA` of one case in one solvent model."""

    case: dict
    mol: object
    # The unrun DF-RHF the CASSCF is over: h, S and the fit.
    scf: object
    solvent: Solvent

    @classmethod
    def of(cls, case: dict, method: str) -> Functional:
        """`case` in water, `method` PySCF's name of the model."""
        mol = common.emit.molecule(case)
        auxbasis, _ = common.emit.aux_basis(case, mol)
        # fitted_scf carries orbitals only for an SCF object's sake.
        mf = common.emit.fitted_scf(mol, auxbasis, np.eye(mol.nao))
        return cls(case, mol, mf, Solvent.of(common.pcm(mol, method)))

    @property
    def weights(self) -> np.ndarray:
        return np.asarray(self.case["weights"])

    @functools.cached_property
    def hcore(self) -> np.ndarray:
        """The vacuum's h."""
        return self.scf.get_hcore()

    def casscf(self, mo: np.ndarray, hcore=None, weights: Sequence | None = None):
        """An unrun PySCF CASSCF at `mo` with the one-electron matrix
        `hcore` (the vacuum's if not given), without a spin penalty.
        `weights` may be any, a unit vector to pick one root."""
        electrons, orbitals = self.case["cas"]
        auxbasis = self.scf.with_df.auxbasis
        mc = mcscf.CASSCF(self.scf, orbitals, electrons).density_fit(auxbasis=auxbasis)
        assert mc.with_df is self.scf.with_df, "the CASSCF fits apart"
        weights = self.weights if weights is None else weights
        if len(weights) > 1:
            mc = mc.state_average_(weights)
        mc.verbose = 0
        mc.mo_coeff = mo
        h = self.hcore if hcore is None else hcore
        mc.get_hcore = lambda *_: h
        return mc

    def at(self, mo: np.ndarray, ci: Sequence[np.ndarray]) -> Point:
        """The point at `mo` and one CI vector a root."""
        overlap = mo.T @ self.scf.get_ovlp() @ mo
        assert np.abs(overlap - np.eye(len(overlap))).max() < NORMALIZED
        assert len(ci) == len(self.weights)
        assert all(abs(np.linalg.norm(c) - 1) < NORMALIZED for c in ci)
        mc = self.casscf(mo)
        ncas, nelec, ncore = mc.ncas, mc.nelecas, mc.ncore
        h1, e_core = mc.get_h1eff(mo)
        h2 = fci.direct_spin1.absorb_h1e(h1, mc.get_h2eff(mo), ncas, nelec, 0.5)
        core, active = mo[:, :ncore], mo[:, ncore : ncore + ncas]
        energies, densities = [], []
        for c in ci:
            sigma = fci.direct_spin1.contract_2e(h2, c, ncas, nelec)
            energies.append(e_core + np.vdot(c, sigma))
            d = fci.direct_spin1.make_rdm1(c, ncas, nelec)
            densities.append(2 * core @ core.T + active @ d @ active.T)
        energies, densities = np.array(energies), np.array(densities)
        potentials = self.solvent.potentials(densities)
        potential = self.weights @ potentials
        charges = self.solvent.response @ potential
        solvation = float(charges @ potential) / 2
        return Point(
            mo=mo,
            ci=tuple(ci),
            densities=densities,
            average=np.einsum("r,rmn->mn", self.weights, densities),
            potentials=potentials,
            potential=potential,
            charges=charges,
            fock=self.solvent.fock(charges),
            energies=energies,
            field_energies=potentials @ charges - solvation,
            solvation=solvation,
            energy=float(self.weights @ energies) + solvation,
        )

    @functools.cached_property
    def _pairs(self) -> np.ndarray:
        """`uniq_var_indices`' mask over (p, q)."""
        nmo = self.mol.nao
        mc = self.casscf(np.eye(nmo))
        return mc.uniq_var_indices(nmo, mc.ncore, mc.ncas, mc.frozen)

    @property
    def _strings(self) -> tuple[int, int]:
        """The shape of a CI vector, alpha x beta strings; closed shells only."""
        electrons, orbitals = self.case["cas"]
        count = fci.cistring.num_strings(orbitals, electrons // 2)
        return count, count

    @property
    def size(self) -> int:
        """The length of a direction."""
        ci = len(self.weights) * np.prod(self._strings)
        return int(np.count_nonzero(self._pairs) + ci)

    def split(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """`x` as `kappa`, antisymmetric over all the orbitals, and one
        alpha x beta matrix a root."""
        kappa = np.zeros(self._pairs.shape)
        rotations = np.count_nonzero(self._pairs)
        kappa[self._pairs] = x[:rotations]
        ci = x[rotations:].reshape(len(self.weights), *self._strings)
        return kappa - kappa.T, list(ci)

    def pack(self, kappa: np.ndarray, ci: Sequence[np.ndarray]) -> np.ndarray:
        """`split`'s inverse. The redundant rotations of `kappa` drop."""
        return np.concatenate([kappa[self._pairs], *(np.ravel(c) for c in ci)])

    def project(self, point: Point, x: np.ndarray) -> np.ndarray:
        """`x` with each `dc_r` made orthogonal to `c_r`."""
        kappa, ci = self.split(x)
        return self.pack(
            kappa, [d - c * np.vdot(c, d) for c, d in zip(point.ci, ci, strict=True)]
        )

    def move(self, point: Point, x: np.ndarray) -> Point:
        """The point at the displacement `x` from `point`."""
        kappa, ci = self.split(x)
        moved = [c + d for c, d in zip(point.ci, ci, strict=True)]
        return self.at(point.mo @ expm(kappa), [c / np.linalg.norm(c) for c in moved])

    def _vacuum_gradient(self, point: Point, weights) -> tuple[np.ndarray, list]:
        """The derivative of `sum_r weights_r <r|H + Fbar|r>` at a fixed
        `Fbar`: the orbitals' as an antisymmetric matrix with its
        active-active block, zero over core-core and virtual-virtual pairs,
        which leave the energy unchanged; and the CI's, one matrix a root."""
        mc = self.casscf(point.mo, self.hcore + point.fock, weights)
        mc.internal_rotation = True
        ci = list(point.ci) if len(point.ci) > 1 else point.ci[0]
        g, *_ = newton_casscf.gen_g_hop(mc, point.mo, ci, mc.ao2mo(point.mo))
        size = g.size - sum(c.size for c in point.ci)
        parts = np.split(g[size:], len(point.ci))
        shaped = [p.reshape(c.shape) for p, c in zip(parts, point.ci, strict=True)]
        return mc.unpack_uniq_var(g[:size]), shaped

    def gradient(self, point: Point) -> np.ndarray:
        """`dE_SA/dx` at `point`."""
        return self.pack(*self._vacuum_gradient(point, self.weights))

    def root_gradient(self, point: Point, root: int) -> np.ndarray:
        """`d<I|H + Fbar|I>/dx` for root I at a fixed `Fbar`: not yet the
        derivative of `E_I + g_I`, whose `Fbar` moves (`source`). The CI rows
        of the other roots are zero."""
        one = np.eye(len(point.ci))[root]
        return self.pack(*self._vacuum_gradient(point, one))

    def average_gradient(self, point: Point, matrix: np.ndarray) -> np.ndarray:
        """`d(tr matrix Dbar)/dx` at a fixed symmetric AO `matrix`: how a
        `kernel` matrix contracts back onto the orbitals and every root's CI
        row, whose block is `2 w_r P_r matrix c_r`."""
        mc = self.casscf(point.mo)
        w = point.mo.T @ matrix @ point.mo
        active = slice(mc.ncore, mc.ncore + mc.ncas)
        d = point.mo.T @ self.scf.get_ovlp() @ point.average
        d = d @ self.scf.get_ovlp() @ point.mo
        rows = [
            2
            * weight
            * fci.direct_spin1.contract_1e(w[active, active], c, mc.ncas, mc.nelecas)
            for weight, c in zip(self.weights, point.ci, strict=True)
        ]
        return self.project(point, self.pack(2 * (w @ d - d @ w), rows))

    def gradient_from(self, point: Point, x: np.ndarray) -> np.ndarray:
        """`dE_SA(move(point, x))/dx`: the gradient at the displaced point in
        the coordinates of `point`, whose difference along `x` is the second
        derivative at `point`.

        `gradient(move(point, x))` is in the displaced point's own
        coordinates. The two agree at x = 0, but off a stationary point their
        derivatives in x do not: they differ by a commutator of `x` with the
        gradient, its active-active block, which `gradient` drops, included.
        """
        kappa, ci = self.split(x)
        moved = self.move(point, x)
        orbital, rows = self._vacuum_gradient(moved, self.weights)
        # The adjoint of A -> exp(-kappa) d exp(kappa)[A].
        orbital = expm_frechet(-kappa, expm(kappa) @ orbital, compute_expm=False)
        rows = [
            g / np.linalg.norm(c + d)
            for g, c, d in zip(rows, point.ci, ci, strict=True)
        ]
        return self.project(point, self.pack(orbital, rows))


def _unit_blocks(functional: Functional, seed: int) -> np.ndarray:
    """A vector laid out as a direction, `kappa` and each root's block drawn
    from `seed` and of norm 1."""
    x = np.random.default_rng(seed).standard_normal(functional.size)
    rotations = np.count_nonzero(functional._pairs)
    x[:rotations] /= np.linalg.norm(x[:rotations])
    _, ci = functional.split(x)
    x[rotations:] = np.concatenate([np.ravel(c / np.linalg.norm(c)) for c in ci])
    return x


def random_point(functional: Functional, mo: np.ndarray, seed: int) -> Point:
    """`mo exp(kappa0)`, `kappa0` of norm 0.1, and normalized CI vectors,
    drawn from `seed`: neither stationary, nor orthogonal root to root, nor
    of one spin."""
    kappa, ci = functional.split(_unit_blocks(functional, seed))
    return functional.at(mo @ expm(0.1 * kappa), ci)


def random_direction(functional: Functional, point: Point, seed: int) -> np.ndarray:
    """A direction at `point` drawn from `seed`: `kappa` of norm 1, each
    `dc_r` a unit vector projected off `c_r`."""
    return functional.project(point, _unit_blocks(functional, seed))
