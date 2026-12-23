"""One state-averaged CASSCF point: the N state energies and one state's gradient.

Compiled into fb-aims-pyscf with include_str! and called through PyO3. It is
stateless and makes no decision: the Rust caller passes every setting, and
the start (projected here, or none) as arrays it owns. Atomic units.
"""

import numpy as np
from pyscf import gto, lib, mcscf, scf


def _molecule(symbols, geometry, basis):
    atoms = list(zip(symbols, geometry.tolist(), strict=True))
    return gto.M(atom=atoms, basis=basis, unit="Bohr", verbose=0)


def _start(mol, symbols, basis, start, carry):
    """The previous orbitals on mol's basis, orthonormalised in its metric.

    carry "follow" keeps their coefficients, each AO having moved with its
    atom; "overlap" takes each old orbital's least-squares image in the new
    basis, C0 = S⁻¹ S(new, old) C_old. Either is then orthonormalised with
    the least change, C0 (C0ᵀ S C0)^(-1/2) (Löwdin's symmetric scheme).
    """
    s_new = mol.intor_symmetric("int1e_ovlp")
    c0 = start["mo"]
    if carry == "overlap":
        old = _molecule(symbols, start["geometry"], basis)
        s_cross = gto.intor_cross("int1e_ovlp", mol, old)
        c0 = np.linalg.solve(s_new, s_cross @ c0)
    elif carry != "follow":
        raise ValueError(f"no orbital carry {carry!r}")
    w, v = np.linalg.eigh(c0.T @ s_new @ c0)
    return c0 @ (v * w**-0.5) @ v.T


def evaluate(
    symbols, basis, ncas, nelecas, nstates, two_s, state, geometry, settings, start
):
    lib.num_threads(settings["threads"])
    mol = _molecule(symbols, geometry, basis)
    mf = scf.RHF(mol)
    if start is None:
        mf.conv_tol = settings["scf_conv_tol"]
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("the RHF behind the cold start did not converge")
        mo0, ci0 = None, None
    else:
        mo0 = _start(mol, symbols, basis, start, settings["carry"])
        ci0 = list(start["ci"])
    na = (nelecas + two_s) // 2
    mc = mcscf.CASSCF(mf, ncas, (na, nelecas - na))
    mc = mc.state_average_([1.0 / nstates] * nstates)
    mc.fix_spin_(ss=0.25 * two_s * (two_s + 2))
    mc.conv_tol = settings["conv_tol"]
    mc.conv_tol_grad = settings["conv_tol_grad"]
    mc.max_cycle_macro = settings["max_cycle_macro"]
    mc.ah_conv_tol = settings["ah_conv_tol"]
    mc.ah_start_tol = settings["ah_start_tol"]
    mc.ah_max_cycle = settings["ah_max_cycle"]
    mc.fcisolver.conv_tol = settings["ci_conv_tol"]
    iterations = [0]

    def count(env):
        iterations[0] = env["imacro"] + 1

    mc.callback = count
    mc.kernel(mo0, ci0)
    gradient = None
    if mc.converged and state is not None:
        grad = mc.nuc_grad_method()
        gradient = grad.kernel(state=state)
        if not grad.converged:
            raise RuntimeError("the gradient's Lagrange multipliers did not converge")
    return {
        "converged": bool(mc.converged),
        "iterations": iterations[0],
        "energies": np.ascontiguousarray(mc.e_states, dtype=float),
        "gradient": None if gradient is None else np.ascontiguousarray(gradient),
        "mo": np.ascontiguousarray(mc.mo_coeff),
        "ci": [np.ascontiguousarray(c) for c in mc.ci],
    }
