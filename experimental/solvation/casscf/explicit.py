"""The state-averaged field's explicit nuclear derivative, as one function of
two densities (#5898; `../README.md`, "`nonequilibrium`").

    with nuclei:    d(qbar . v_a - 1/2 qbar . vbar)
                    = qbar . dv_a + Q[v_a - vbar] . dvbar + vbar . dQ (v_a - 1/2 vbar)
    without:        d(qbar . v_a) = qbar . dv_a + Q[v_a] . dvbar + vbar . dQ v_a

`Q` is the symmetrized `K^-1 R` and `vbar` has the nuclei in it. The first is
a root's, `v_a` the potential of `D_I` and the nuclei; the second a response
density's or a symmetrized transition density's, `v_a` that density's alone.
Both densities are fixed AO matrices. The derivatives of the surface, of `S`,
`D`, `F` and `A` and of the integrals are PySCF's (`solvent/grad/pcm.py`), the
contractions with two different vectors are written here, that file's own
taking one density. Results are atoms x 3, hartree/bohr.
"""

from __future__ import annotations

import numpy as np
from field import Solvent
from pyscf import df, gto
from pyscf.solvent.grad import pcm as pcm_grad


def _over_atoms(slices, rows: np.ndarray) -> np.ndarray:
    """The sums of `rows` (n x 3) over each atom's `(start, end)`."""
    return np.array([rows[start:end].sum(axis=0) for start, end in slices])


def _points(surface: dict):
    """The surface charges' s functions."""
    return gto.fakemol_for_charges(
        surface["grid_coords"], expnt=surface["charge_exp"] ** 2
    )


def electron_gradient(model, density: np.ndarray, q: np.ndarray) -> np.ndarray:
    """`q . dv` of the electrons' potential of the symmetric `density`, their
    sign in `v` included."""
    mol, surface = model.mol, model.surface
    points = _points(surface)
    bra = df.incore.aux_e2(mol, points, intor="int3c2e_ip1", aosym="s1")
    shells = df.incore.aux_e2(mol, points, intor="int3c2e_ip2", aosym="s1")
    functions = 2 * np.einsum("xijk,ij,k->ix", bra, density, q, optimize=True)
    charges = np.einsum("xijk,ij,k->kx", shells, density, q, optimize=True)
    return _over_atoms(mol.aoslice_by_atom()[:, 2:], functions) + _over_atoms(
        surface["gslice_by_atom"], charges
    )


def nuclear_gradient(model, q: np.ndarray) -> np.ndarray:
    """`q . dv` of the nuclei's potential."""
    mol, points = model.mol, _points(model.surface)
    nuclei, z = gto.fakemol_for_charges(mol.atom_coords()), mol.atom_charges()
    at_nuclei = gto.mole.intor_cross("int2c2e_ip1", nuclei, points)
    at_points = gto.mole.intor_cross("int2c2e_ip1", points, nuclei)
    return -np.einsum("a,xap,p->ax", z, at_nuclei, q) - _over_atoms(
        model.surface["gslice_by_atom"], np.einsum("p,xpa,a->px", q, at_points, z)
    )


class SurfaceDerivative:
    """`a . dK b` and `a . dR b` of a built C-PCM or IEF-PCM `model`."""

    def __init__(self, model):
        self.terms, surface = model._intermediates, model.surface
        self.slices = surface["gslice_by_atom"]
        self.double_layer = model.method == "IEF-PCM"
        assert self.double_layer or model.method == "C-PCM", model.method
        d_f, self.d_a = pcm_grad.get_dF_dA(surface)
        self.d_d, self.d_s, self.d_s_diagonal = pcm_grad.get_dD_dS(
            surface, d_f, with_D=self.double_layer
        )

    def _pairs(self, a, derivative, b) -> np.ndarray:
        """`a_P b_Q dM_PQ`, `derivative` by `r_P`, its negative by `r_Q`."""
        rows = a[:, None] * np.einsum("pqx,q->px", derivative, b)
        columns = b[:, None] * np.einsum("pqx,p->qx", derivative, a)
        return _over_atoms(self.slices, rows - columns)

    def _s(self, a, b) -> np.ndarray:
        diagonal = np.einsum("p,pnx->nx", a * b, self.d_s_diagonal)
        return self._pairs(a, self.d_s, b) + diagonal

    def _area(self, a) -> np.ndarray:
        return np.einsum("p,pnx->nx", a, self.d_a)

    def k(self, a, b) -> np.ndarray:
        """`K = S`, or `S - f/(2 pi) D A S`."""
        out = self._s(a, b)
        if self.double_layer:
            area, s = self.terms["A"], self.terms["S"]
            left, right = self.terms["D"].T @ a, s @ b
            das = self._pairs(a, self.d_d, area * right)
            das += self._area(left * right) + self._s(area * left, b)
            out -= self.terms["f_epsilon"] / (2 * np.pi) * das
        return out

    def r(self, a, b) -> np.ndarray:
        """`R = -f`, or `-f (1 - D A / (2 pi))`."""
        if not self.double_layer:
            return np.zeros((len(self.slices), 3))
        da = self._pairs(a, self.d_d, self.terms["A"] * b)
        da += self._area((self.terms["D"].T @ a) * b)
        return self.terms["f_epsilon"] / (2 * np.pi) * da


def explicit(
    solvent: Solvent, density: np.ndarray, average: np.ndarray, nuclei: bool
) -> np.ndarray:
    """The derivative at the symmetric AO `density` (`D_a`) in the field of
    `average` (`Dbar`), with the nuclei in `v_a` or without."""
    model, response = solvent.model, solvent.response
    v, mean = solvent.potentials(np.array([density, average]))
    if nuclei:
        shift, right = v - mean, v - mean / 2
    else:
        shift = right = v - model.v_grids_n
    charges, answer = response @ mean, response @ shift
    out = electron_gradient(model, density, charges)
    out += electron_gradient(model, average, answer)
    out += nuclear_gradient(model, answer + charges if nuclei else answer)

    # vbar . dQ x is the mean of a . d(K^-1 R) b = p . (dR b - dK q),
    # p = K^-T a and q = K^-1 R b, over (a, b) = (vbar, x) and (x, vbar).
    surface = SurfaceDerivative(model)
    k, r = model._intermediates["K"], model._intermediates["R"]
    pair = np.column_stack([mean, right])
    p, q = np.linalg.solve(k.T, pair).T, np.linalg.solve(k, r @ pair).T
    for a, b in ((0, 1), (1, 0)):
        out += (surface.r(p[a], pair[:, b]) - surface.k(p[a], q[b])) / 2
    return out
