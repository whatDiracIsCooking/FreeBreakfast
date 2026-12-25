"""Atomic masses, geomeTRIC's optimiser, and an RHF gradient and Hessian.

Compiled into fb-aims-pyscf with include_str! and called through PyO3 by
src/hessian.rs and src/minimum.rs. Stateless; every setting is passed from
Rust. Atomic units: the geometry in bohr, the gradient in hartree/bohr, the
Hessian in hartree/bohr^2. The masses are in daltons; Rust converts them.
"""

import configparser

import numpy as np
from pyscf import gto, hessian, lib, scf
from pyscf.data import elements


def masses(symbols):
    """Each atom's isotope-averaged mass in daltons, PySCF's elements.MASSES."""
    return np.array([elements.MASSES[elements.charge(s)] for s in symbols], float)


def stationary(symbols, charge, geometry, call, criteria, steps):
    """PySCF's geomeTRIC driver over call(x) -> (energy, gradient), x natom x 3.

    Returns whether every criterion was met within steps geometries, and the
    last geometry. The driver's method is a stand-in that holds the atoms alone:
    no PySCF method is made here, so its basis and spin say nothing.
    """
    from pyscf.geomopt import geometric_solver

    class Scanner(lib.GradScanner):
        converged = True  # call raises where the CASSCF did not

        def __init__(self, mol):
            self.mol, self.base, self.verbose = mol, None, 0

        def __call__(self, mol):
            return call(np.ascontiguousarray(mol.atom_coords()))

    atoms = list(zip(symbols, geometry.tolist(), strict=True))
    mol = gto.M(
        atom=atoms, basis="sto-3g", charge=charge, spin=None, unit="Bohr", verbose=0
    )
    # geomeTRIC's log goes nowhere: the caller prints its own line a call.
    log = configparser.ConfigParser()
    log.read_string(
        "[loggers]\nkeys=root\n[handlers]\nkeys=none\n[formatters]\nkeys=\n"
        "[logger_root]\nhandlers=none\n[handler_none]\nclass=NullHandler\nargs=()\n"
    )
    converged, mol = geometric_solver.kernel(
        Scanner(mol), maxsteps=steps, logIni=log, **criteria
    )
    return converged, np.ascontiguousarray(mol.atom_coords())


def _rhf(symbols, basis, geometry, settings):
    lib.num_threads(settings["threads"])
    atoms = list(zip(symbols, geometry.tolist(), strict=True))
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = settings["conv_tol"]
    mf.conv_tol_grad = settings["conv_tol_grad"]
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("the RHF did not converge")
    return mf


def rhf_gradient(symbols, basis, geometry, settings):
    """The RHF energy's analytic gradient, natom x 3."""
    mf = _rhf(symbols, basis, geometry, settings)
    return np.ascontiguousarray(mf.nuc_grad_method().kernel())


def rhf_hessian(symbols, basis, geometry, settings):
    """The RHF energy's analytic Hessian, 3N x 3N, row 3a + c atom a's c."""
    mf = _rhf(symbols, basis, geometry, settings)
    h = hessian.rhf.Hessian(mf).kernel()
    n = 3 * mf.mol.natm
    return np.ascontiguousarray(h.transpose(0, 2, 1, 3).reshape(n, n))
