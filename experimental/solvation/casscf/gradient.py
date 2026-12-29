#!/usr/bin/env python3
"""Each root's nuclear gradient in the state-averaged field (#5903;
`../README.md`, "`nonequilibrium`").

At a stationary point of `field`'s functional, with `H` its second derivative
(`hessian_vector`) and `s_I` root I's `source.root_source`,

    H z = -s_I,    d(E_I + g_I)/dR = the explicit derivative of
                                     E_I + g_I + z . dE_SA/dx

in orbitals that follow the overlap, `C(R) = C S(R)^-1/2` in the MO basis. Its
parts, `D_z = sum_r w_r dD_r[z]` the multipliers' response density:

- `state`: PySCF's CASSCF gradient at root I, and `multipliers`: its
  `Lorb_dot_dgorb_dx` and `Lci_dot_dgci_dx` at `z`. The derivative integrals
  are the vacuum's; the Fock matrices the overlap's derivative meets have
  `h + Fbar`.
- `explicit`: `explicit.explicit` at `D_I` with the nuclei, and without them
  at the orbitals' and the CI's shares of `D_z`.
- `overlap`: `Dbar` too follows the overlap, `dDbar = -1/2 (P S' Dbar + Dbar S'
  P)`, `P = C C^T`, and `Fbar` with it, so `K(D_I - Dbar + D_z)` adds
  `-1/2 tr S' (Dbar K P + P K Dbar)`. The `h + Fbar` in the Fock matrices is
  the same derivative at a fixed `Fbar`. Zero at one state, where `z` and
  `D_I - Dbar` are.

Run as a script this writes `data/gradient/<case>_<method>.json`: the atoms,
and for each root its gradient and the three `explicit` outputs, hartree/bohr;
and `_d.npy`, AO x AO x (1 + 3 roots), `Dbar` and then each root's `D_I` and
the two shares of `D_z`, in the crate's AO order (`common.tree`), what
`tests/state_averaged_gradient.rs` calls its own `explicit` with. From the
repository root:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/solvation/casscf/gradient.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import common
import field
import numpy as np
import solve
import source
from explicit import explicit
from hessian_vector import HessianVector, density_changes
from pyscf.df.grad import casscf as casscf_grad
from pyscf.df.grad import rhf as rhf_grad
from pyscf.df.grad import sacasscf as sacasscf_grad

# Of the Z-vector solve, relative to its right-hand side.
MULTIPLIER_RTOL = 1e-10


@dataclass(frozen=True)
class Response:
    """What the multipliers `z` add to a derivative, atoms x 3 each, whose
    right-hand side held `K(density)`."""

    # AO matrices: the orbitals' and the CI's shares of D_z.
    densities: np.ndarray
    # PySCF's Lagrange terms.
    vacuum: np.ndarray
    # `explicit` at each of `densities`.
    explicit: np.ndarray
    # The overlap's, through Dbar.
    overlap: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return self.vacuum + self.explicit.sum(axis=0) + self.overlap


def overlap_term(
    functional: field.Functional, point: field.Point, density: np.ndarray
) -> np.ndarray:
    """`tr K(density) dDbar` of the change of `Dbar` that keeps the orbitals
    orthonormal."""
    mol = functional.mol
    kernel = functional.solvent.kernel(density)
    half = point.average @ kernel @ point.mo @ point.mo.T
    energy_weighted = (half + half.T) / 2
    # The derivative of S by the centre of its first index.
    s1 = -mol.intor("int1e_ipovlp", comp=3)
    rows = -2 * np.einsum("xij,ij->ix", s1, energy_weighted)
    return np.array([rows[a:b].sum(axis=0) for *_, a, b in mol.aoslice_by_atom()])


def respond(
    functional: field.Functional,
    point: field.Point,
    z: np.ndarray,
    density: np.ndarray,
) -> Response:
    """The multipliers' part of a Lagrangian's derivative, `density` the one
    whose `K` its right-hand side holds (`D_I - Dbar`, or `D_IJ`)."""
    kappa, ci = functional.split(z)
    alone = [
        functional.pack(kappa, [0 * c for c in ci]),
        functional.pack(0 * kappa, ci),
    ]
    shares = np.array(
        [
            np.einsum(
                "r,rmn->mn", functional.weights, density_changes(functional, point, x)
            )
            for x in alone
        ]
    )
    mc = functional.casscf(point.mo, functional.hcore + point.fock)
    single = len(point.ci) == 1
    state = point.ci[0] if single else list(point.ci)
    shared = {
        "mo_coeff": point.mo,
        "ci": state,
        "mf_grad": rhf_grad.Gradients(functional.scf),
        "eris": mc.ao2mo(point.mo),
    }
    vacuum = sacasscf_grad.Lorb_dot_dgorb_dx(kappa, mc, **shared)
    vacuum += sacasscf_grad.Lci_dot_dgci_dx(
        ci[0] if single else ci, functional.weights, mc, **shared
    )
    return Response(
        densities=shares,
        vacuum=vacuum,
        explicit=np.array(
            [explicit(functional.solvent, d, point.average, False) for d in shares]
        ),
        overlap=overlap_term(functional, point, density + shares.sum(axis=0)),
    )


@dataclass(frozen=True)
class RootGradient:
    """`d(E_I + g_I)/dR` of one root, atoms x 3, hartree/bohr."""

    # PySCF's CASSCF gradient of the root, the nuclear repulsion included.
    state: np.ndarray
    # `explicit` at D_I.
    explicit: np.ndarray
    multipliers: Response

    @property
    def total(self) -> np.ndarray:
        return self.state + self.explicit + self.multipliers.total


def root_gradient(
    functional: field.Functional,
    point: field.Point,
    root: int,
    kernel: bool = True,
    ci_source: bool = True,
) -> RootGradient:
    """Root I's gradient at a stationary `point`. `kernel` and `ci_source`
    leave `K` out of the Z-vector's operator, and the CI rows of
    `K(D_I - Dbar)` out of its right-hand side: wrong, and for showing it."""
    mc = functional.casscf(point.mo, functional.hcore + point.fock, [1.0])
    mc.ci = point.ci[root]
    # One root is not stationary: its Fock matrix has an occupied-virtual block.
    mc._tag_gfock_ov_nonzero = True
    vacuum = casscf_grad.Gradients(mc)
    state = vacuum.grad_elec(point.mo, point.ci[root]) + vacuum.grad_nuc()

    delta = point.densities[root] - point.average
    # One root's E_I + g_I is E_SA, stationary: its source is rounding.
    z = np.zeros(functional.size)
    if len(point.ci) > 1:
        rhs = -source.root_source(functional, point, root)
        if not ci_source:
            extra = source.field_source(functional, point, delta)
            kappa, ci = functional.split(extra)
            rhs += functional.pack(0 * kappa, ci)
        hessian = HessianVector(functional, point)
        product = hessian if kernel else hessian.vacuum
        z = solve.linear_solve(hessian, product, rhs, MULTIPLIER_RTOL)
    return RootGradient(
        state=state,
        explicit=explicit(
            functional.solvent, point.densities[root], point.average, True
        ),
        multipliers=respond(functional, point, z, delta),
    )


def follow(
    functional: field.Functional, point: field.Point, shift: np.ndarray
) -> tuple[field.Functional, field.Point]:
    """The converged point with the atoms moved by `shift` (atoms x 3, bohr),
    from `point`'s orbitals, orthonormalized there, and CI vectors."""
    method = functional.solvent.model.method
    there = field.Functional.of(common.displaced(functional.case, shift), method)
    overlap = point.mo.T @ there.scf.get_ovlp() @ point.mo
    values, vectors = np.linalg.eigh(overlap)
    mo = point.mo @ (vectors / np.sqrt(values)) @ vectors.T
    return there, solve.solve(there, mo, point.ci)


def main() -> int:
    for name, case in common.CASES.items():
        tree = common.tree(case)
        for key, _ in common.METHODS:
            functional, point = solve.harness(name, key)
            densities, roots = [point.average], []
            for root in range(len(point.ci)):
                got = root_gradient(functional, point, root)
                densities += [point.densities[root], *got.multipliers.densities]
                values = [got.explicit, *got.multipliers.explicit]
                roots.append(
                    {
                        "gradient": got.total.tolist(),
                        "explicit": [v.tolist() for v in values],
                    }
                )
                print(f"{name} {key} root {root}:\n{got.total}", flush=True)
            stem = f"gradient/{name}_{key}"
            atoms = [{"element": s, "position": list(r)} for s, r in case["atoms"]]
            common.write_json(f"{stem}.json", {"atoms": atoms, "roots": roots})
            mapped = tree.density_to_tree(np.array(densities))
            common.save(f"{stem}_d", np.moveaxis(mapped, 0, -1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
