#!/usr/bin/env python3
"""NEVPT2's nuclear gradient in the averaged field (#6413; `../README.md`,
"`nonequilibrium`").

At a stationary point, with `D2`, `dE2/dx` and `z` `nevpt2_response`'s, the
derivative of `W_I = E_I + g_I + E2_I` is the explicit derivative of

    E_I + g_I + E2_I + z . dE_SA/dx,    H z = -s,
    s = [d<I|H + Fbar|I>/dx + C[K(Delta_I)]] + dE2/dx + C[K(D2)]

in orbitals that follow the overlap, `C(R) = C S(R)^-1/2` in the MO basis,
as `gradient`'s. With `D_z` the multipliers' response density its parts are:

- the vacuum's: PySCF's CASSCF gradient at root I and its Lagrange terms at
  `z`; and `E2`'s own at a fixed AO matrix `Fbar` and a fixed vector, a
  five-point difference of `nevpt2` over displaced integrals
  (`e2_derivatives`), of which `docs/nevpt2_gradient.md` is the closed form;
- the solvent's, in closed form: `explicit` at `D_I` with the nuclei, and at
  `D2` and `D_z` without them; and the overlap's derivative through `Dbar`,
  `gradient.overlap_term`, of `K(Delta_I + D2 + D_z)`.

`assemble` takes the reference state's four quantities (`Reference`), a
`Correlation` and `E2`'s derivative, so a mixture of states goes through it
as one root does: every one is linear in the state's densities.

Run as a script this prints the README's table of the terms, a line a root
and contraction of `CASES`. From the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/nevpt2_gradient.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass

import common
import field
import gradient
import nevpt2
import nevpt2_response as response
import numpy as np
import solve
import source
from explicit import explicit
from pyscf import lib
from pyscf.df.grad import casscf as casscf_grad

CASES = [
    ("water", "iefpcm"),
    ("formaldehyde", "iefpcm"),
    ("skewed_sa3", "iefpcm"),
]


def following(mo: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """`mo` made orthonormal over the AO `overlap`, `C S^-1/2`."""
    values, vectors = np.linalg.eigh(mo.T @ overlap @ mo)
    return mo @ (vectors / np.sqrt(values)) @ vectors.T


def follow(
    functional: field.Functional, point: field.Point, shift: np.ndarray
) -> tuple[field.Functional, field.Point]:
    """`gradient.follow` converged to `nevpt2_response.FOLLOWED`, since `E2`
    is first order in what is left of the gradient, and without its canonical
    orbitals, which `E2` does not read and which take over half the time."""
    case = common.displaced(functional.case, shift)
    there = field.Functional.of(case, functional.solvent.model.method)
    start = there.at(following(point.mo, there.scf.get_ovlp()), point.ci)
    with lib.temporary_env(solve, GRADIENT=response.FOLLOWED):
        found, _ = solve.newton(there, start, kernel=True)
    return there, found


def integrals_at(
    functional: field.Functional, mo: np.ndarray, shift: np.ndarray
) -> nevpt2.Integrals:
    """The fitted integrals with the atoms moved by `shift` (atoms x 3, bohr),
    over `mo` following the overlap. The solvent is not built."""
    case = common.displaced(functional.case, shift)
    mol = common.emit.molecule(case)
    auxbasis, _ = common.emit.aux_basis(case, mol)
    scf = common.emit.fitted_scf(mol, auxbasis, np.eye(mol.nao))
    there = field.Functional(case, mol, scf, None)
    return nevpt2.Integrals.of(there, following(mo, scf.get_ovlp()))


def displaced_derivative(
    functional: field.Functional,
    point: field.Point,
    f: Callable[[nevpt2.Integrals], np.ndarray],
    h: float,
) -> np.ndarray:
    """`df/dR` of an array `f` of the integrals, atoms x 3 x `f`'s shape: a
    five-point difference of step `h`, bohr."""
    atoms = len(functional.case["atoms"])
    rows = []
    for unit in np.eye(3 * atoms).reshape(-1, atoms, 3):

        def moved(t, unit=unit):
            return f(integrals_at(functional, point.mo, t * unit))

        rows.append(nevpt2.five_point(moved, h))
    return np.array(rows).reshape(atoms, 3, *np.shape(rows[0]))


def e2_derivatives(
    functional: field.Functional, point: field.Point, h: float | None = None
) -> dict[tuple[int, str], np.ndarray]:
    """`E2`'s nuclear derivative, atoms x 3, by root and contraction, at a
    fixed AO `Fbar` and fixed vectors; `h` the least of
    `nevpt2_response.step`'s if not given."""
    keys = [(r, how) for r in range(len(point.ci)) for how in response.WAYS]
    h = h or min(response.step(functional, point, *key) for key in keys)

    def energies(there: nevpt2.Integrals) -> np.ndarray:
        return np.array(
            [there.e2(point.ci[r], point.fock, *response.WAYS[k]) for r, k in keys]
        )

    values = displaced_derivative(functional, point, energies, h)
    return {key: values[..., i] for i, key in enumerate(keys)}


@dataclass(frozen=True)
class Reference:
    """What the assembly reads of `E_I + g_I`: of a root, or of any mixture
    of roots and pairs."""

    # The vacuum's gradient, the nuclear repulsion included, atoms x 3: its
    # Fock matrices have h + Fbar.
    vacuum: np.ndarray
    # D_I, an AO matrix; its nuclei's share is one molecule's.
    density: np.ndarray
    # The density whose K the source and the overlap's term hold: Delta_I,
    # D_IJ for a pair.
    delta: np.ndarray
    # d(E_I + g_I)/dx, `source`'s.
    source: np.ndarray

    @classmethod
    def of(
        cls, functional: field.Functional, point: field.Point, root: int
    ) -> Reference:
        """Root I's."""
        mc = functional.casscf(point.mo, functional.hcore + point.fock, [1.0])
        mc.ci = point.ci[root]
        # One root is not stationary (`gradient.root_gradient`).
        mc._tag_gfock_ov_nonzero = True
        vacuum = casscf_grad.Gradients(mc)
        return cls(
            vacuum=vacuum.grad_elec(point.mo, point.ci[root]) + vacuum.grad_nuc(),
            density=point.densities[root],
            delta=point.densities[root] - point.average,
            source=source.root_source(functional, point, root),
        )


@dataclass(frozen=True)
class Gradient:
    """`dW_I/dR` by its terms, atoms x 3 each, hartree/bohr."""

    # The vacuum's: the reference state's, E2's and the multipliers'.
    state: np.ndarray
    second: np.ndarray
    lagrange: np.ndarray
    # The solvent's explicit derivative at D_I with the nuclei, at D2, and at
    # the orbitals' and the CI's shares of D_z.
    explicit_state: np.ndarray
    explicit_second: np.ndarray
    explicit_response: np.ndarray
    # The overlap's derivative through Dbar, of K(Delta_I), K(D2), K(D_z).
    overlap_state: np.ndarray
    overlap_second: np.ndarray
    overlap_response: np.ndarray

    @property
    def total(self) -> np.ndarray:
        vacuum = self.state + self.second + self.lagrange
        explicit = self.explicit_state + self.explicit_second
        explicit = explicit + self.explicit_response.sum(axis=0)
        overlap = self.overlap_state + self.overlap_second + self.overlap_response
        return vacuum + explicit + overlap


def assemble(
    functional: field.Functional,
    point: field.Point,
    reference: Reference,
    second: response.Correlation,
    derivative: np.ndarray,
    kernel: bool = True,
) -> Gradient:
    """The gradient at a stationary `point`, `derivative` `E2`'s own (atoms x
    3). `kernel` leaves `K(D2)` out of the source: wrong, and for showing
    it."""
    rhs = reference.source + second.gradient
    if kernel:
        rhs = rhs + source.field_source(functional, point, second.density)
    z = response.multipliers(functional, point, rhs).z
    # At no other density, so its overlap term is D_z's alone.
    answer = gradient.respond(functional, point, z, 0 * point.average)
    solvent, average = functional.solvent, point.average
    return Gradient(
        state=reference.vacuum,
        second=derivative,
        lagrange=answer.vacuum,
        explicit_state=explicit(solvent, reference.density, average, True),
        explicit_second=explicit(solvent, second.density, average, False),
        explicit_response=answer.explicit,
        overlap_state=gradient.overlap_term(functional, point, reference.delta),
        overlap_second=gradient.overlap_term(functional, point, second.density),
        overlap_response=answer.overlap,
    )


def root_gradients(
    name: str, key: str, kernel: bool = True
) -> dict[tuple[int, str], Gradient]:
    """Every root's gradient at `solve.harness(name, key)`, by root and
    contraction, over `nevpt2_response`'s written differences."""
    functional, point = solve.harness(name, key)
    references = [Reference.of(functional, point, r) for r in range(len(point.ci))]
    return {
        (root, how): assemble(
            functional,
            point,
            references[root],
            response.read(name, key, root, how),
            derivative,
            kernel,
        )
        for (root, how), derivative in e2_derivatives(functional, point).items()
    }


def main() -> int:
    """The largest element of each term, hartree/bohr."""
    print(" | ".join(["total", *Gradient.__dataclass_fields__]))
    for name, key in CASES:
        for (root, how), got in root_gradients(name, key).items():
            terms = {"total": got.total, **vars(got)}
            terms["explicit_response"] = got.explicit_response.sum(axis=0)
            row = " | ".join(f"{np.abs(t).max():.1e}" for t in terms.values())
            print(f"{name} {key} {root} {how} | {row}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
