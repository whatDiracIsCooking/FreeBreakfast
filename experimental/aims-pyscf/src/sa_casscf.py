"""One state-averaged CASSCF point: the N state energies, the asked states'
gradients, derivative couplings and the state overlap with a carried point,
and (between) the state overlap of two carried points with no CASSCF.

Compiled into fb-aims-pyscf with include_str! and called through PyO3. It
makes no decision: the Rust caller passes every setting, and the start
(projected here, or none) as arrays it owns. Its one state is CALLS, a
count of each kind of PySCF call made, which no call reads. Atomic units.
"""

import numpy as np
from pyscf import gto, lib, mcscf, scf
from pyscf.data import elements
from pyscf.fci import addons, direct_spin1, spin_op
from pyscf.mcscf import newton_casscf
from scipy.linalg import block_diag, expm
from scipy.sparse.linalg import LinearOperator, gmres

# Calls made since the module was loaded, by kind: a CASSCF solve, a
# gradient kernel (one per state), a coupling kernel (one per unordered
# pair) and a state overlap. Read by Pyscf::calls; nothing here reads it.
CALLS = {"casscf": 0, "gradient": 0, "coupling": 0, "overlap": 0}

# The spin penalty, hartree per unit of <S²> (#7075). The CI solver keeps the
# lowest N of H + SPIN_SHIFT (S² - s(s + 1)), so another spin stays out only
# while it is lifted past the highest state wanted. A triplet is lifted by
# twice this. In ethylene's (2, 2) space it lies up to 0.48 hartree under the
# third singlet, which PySCF's default of 0.2 does not cover: SA-3 then
# averaged the triplet in. 1.0 lifts it by four times that. On the states
# wanted the penalty is 0, and so is it in their gradients' and couplings'
# response.
SPIN_SHIFT = 1.0

# The most a state's <S²> may be off, as spectrum.rs's SPIN.
SPIN_TOL = 1e-6


def _molecule(symbols, geometry, basis, charge=0):
    atoms = list(zip(symbols, geometry.tolist(), strict=True))
    return gto.M(atom=atoms, basis=basis, charge=charge, unit="Bohr", verbose=0)


def _start(mol, symbols, basis, charge, start, carry):
    """The previous orbitals on mol's basis, orthonormalised in its metric.

    carry "follow" keeps their coefficients, each AO having moved with its
    atom; "overlap" takes each old orbital's least-squares image in the new
    basis, C0 = S⁻¹ S(new, old) C_old. Either is then orthonormalised with
    the least change, C0 (C0ᵀ S C0)^(-1/2) (Löwdin's symmetric scheme).
    """
    s_new = mol.intor_symmetric("int1e_ovlp")
    c0 = start["mo"]
    if carry == "overlap":
        old = _molecule(symbols, start["geometry"], basis, charge)
        s_cross = gto.intor_cross("int1e_ovlp", mol, old)
        c0 = np.linalg.solve(s_new, s_cross @ c0)
    elif carry != "follow":
        raise ValueError(f"no orbital carry {carry!r}")
    w, v = np.linalg.eigh(c0.T @ s_new @ c0)
    return c0 @ (v * w**-0.5) @ v.T


def _hold_step_cap(mc):
    """Keeps PySCF's orbital step cap when the energy has settled (#6214).

    PySCF's max_stepsize_scheduler multiplies the cap by 0.3 after each
    macro iteration whose energy did not fall by more than conv_tol,
    against a rise. Where the least curvature of the averaged energy is
    small (7.5e-3 at #5191's sample 8), the energy settles to conv_tol while
    the orbital gradient is still 1e-5 and falls 9% an iteration; the cap
    then shrinks each time, under the step still to take (from 3.9e-7 to
    3.5e-8 about iteration 40), and |g| stands at 2.4e-6 to the iteration
    cap, warm or cold. A change within conv_tol is no rise: the cap stays,
    and the same call converges in 43. A larger rise still shrinks it.
    """
    scheduler = mc.max_stepsize_scheduler

    def held(envs):
        if abs(envs["de"]) <= mc.conv_tol and "max_stepsize" in envs:
            return envs["max_stepsize"]
        return scheduler(envs)

    mc.max_stepsize_scheduler = held


def _ritz(mc, mo, ci, shape):
    """The CI vectors rotated among themselves to diagonalise H, and their energies.

    The equal-weight average is invariant under that rotation, so the
    Newton step leaves it undetermined; this fixes it. A spin-pure state
    has no spin penalty, so the bare H is the one fix_spin_ shifts.
    """
    ncas, nelec = mc.ncas, mc.nelecas
    h1, ecore = mc.get_h1eff(mo)
    h2 = direct_spin1.absorb_h1e(h1, mc.get_h2eff(mo), ncas, nelec, 0.5)
    c = np.array([np.asarray(v).ravel() for v in ci])
    hc = np.array(
        [direct_spin1.contract_2e(h2, v.reshape(shape), ncas, nelec).ravel() for v in c]
    )
    w, u = np.linalg.eigh(c @ hc.T)
    rotated = [r.reshape(shape) for r in u.T @ c]
    return rotated, w + ecore


def _polish(mc, tol, max_cycle):
    """Newton steps on the SA orbitals and CI vectors until |g| <= tol.

    PySCF's own solvers stop short of the residual the coupling's check
    needs (#5261). Its Davidson drops a correction whose squared norm is
    under lindep (1e-12), so the CI vectors kept residuals up to 8.2e-7 at
    #5182's seed 5182; its augmented Hessian does the same at ah_lindep
    (1e-14), so the orbital gradient stalls near 1e-7 whatever
    conv_tol_grad says. The overlap's difference divides the error either
    leaves at a displaced point by 4h, and it put that check 1.7e-5 off
    the coupling (4.2e-4 relative). Lowering the CI solver's lindep instead
    stopped PySCF's own CASSCF converging at ethylene's planar minimum.

    Each step solves the joint orbital+CI Newton equation H x = -g of
    newton_casscf.gen_g_hop by GMRES, preconditioned by its diagonal, and
    takes the CI vectors from the step itself (then _ritz), not from a
    Davidson. Two steps took the residual from 8.2e-7 through 2e-10 to
    4e-13.

    Beside the twisted-pyramidalised intersection (#5190) the Hessian's
    least nonzero eigenvalue falls to about 2e-3 (two more are the state
    rotations the average leaves free, zero to 1e-14), and the
    preconditioned GMRES stalls: a step took |g| from 3e-9 to 7.7e-9. So
    once a step fails to divide |g| by 10, the rest are exact: the Hessian
    built from n products with hop (about 1 s at n = 265) and solved by
    least squares, its zero modes cut at 1e-10 of the largest. One such
    step took 3.8e-7 to 1.3e-12 there.

    A GMRES step that raises |g| is undone, and the exact steps start from
    the point before it (#5598). Beside the seam the joint Hessian is
    indefinite (eigenvalues -3.9e-2 and 1.4e-3 beside the two zero modes),
    and the preconditioned GMRES step raised |g| from about 1e-6 to as much
    as 1.5e-4; from such a point each exact step only halved |g|, or grew
    it: at a back-propagation 3.3e-7 went to 6.6e-6, then exactly to
    4.4e-4, 2.2e-4 and 2.4e-6, past the cap. From the point before it, one
    or two exact steps reach 8e-11 to 3e-13. Returns whether tol was
    reached.
    """
    mo, ci = mc.mo_coeff, list(mc.ci)
    shape = np.asarray(ci[0]).shape
    exact, last = False, None
    for _ in range(max_cycle + 1):
        g, _, hop, hdiag = newton_casscf.gen_g_hop(mc, mo, ci, mc.ao2mo(mo))
        norm = np.linalg.norm(g)
        if last is not None and not exact and norm > last[0]:
            norm, g, hop, mo, ci = last
            exact = True
        if norm <= tol:
            ci, e = _ritz(mc, mo, ci, shape)
            mc.mo_coeff, mc.ci = mo, ci
            mc.fcisolver.e_states = list(e)
            mc.e_tot = float(np.mean(e))
            return True
        exact = exact or (last is not None and norm > 0.1 * last[0])
        last = (norm, g, hop, mo, ci)
        n = g.size
        if exact:
            h = np.array([hop(e) for e in np.eye(n)]).T
            x = np.linalg.lstsq(0.5 * (h + h.T), -g, rcond=1e-10)[0]
        else:
            d = np.where(np.abs(hdiag) < 1e-8, 1e-8, hdiag)
            x, _ = gmres(
                LinearOperator((n, n), matvec=hop),
                -g,
                rtol=1e-6,
                atol=0.01 * tol,
                restart=min(n, 100),
                maxiter=2,
                M=LinearOperator((n, n), matvec=lambda v, d=d: v / d),
            )
        u, ci = newton_casscf.extract_rotation(mc, x, 1, ci)
        mo = mc.rotate_mo(mo, u)
        ci, _ = _ritz(mc, mo, ci, shape)
    return False


def _gradients(mc, states):
    """dE_I/dR for each asked I, one kernel per distinct state."""
    grad = mc.nuc_grad_method() if states else None
    found = {}
    for state in states:
        if state not in found:
            CALLS["gradient"] += 1
            g = grad.kernel(state=state)
            if not grad.converged:
                raise RuntimeError(
                    "the gradient's Lagrange multipliers did not converge"
                )
            found[state] = np.ascontiguousarray(g)
    return [found[state] for state in states]


def _root_overlap(mol):
    """S^½ of mol's AOs, with S's eigenvalues' roots and its eigenvectors."""
    w, u = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    r = np.sqrt(w)
    return (u * r) @ u.T, r, u


def _masses(mol):
    """hessian.py's masses, any unit: they weigh the fit and nothing else."""
    return np.array([elements.MASSES[z] for z in mol.atom_charges()])


def _centred(mol, m):
    x = mol.atom_coords()
    return x - m @ x / m.sum()


def _turn(a, b):
    """The rotation vector (axis times angle) that turns molecule a's atoms
    onto b's with the least mass-weighted squared distance, both centred on
    their mass: Horn's quaternion, the top eigenvector of a 4 × 4 matrix, so
    a proper rotation whatever the shape (a planar molecule fits its mirror
    image as well). Where the top eigenvalue is repeated, as a linear
    molecule's is by the turns about its axis, it is the best fit of the
    smallest angle: the unit quaternion's projection on that eigenspace.
    """
    m = _masses(a)
    h = (_centred(a, m) * m[:, None]).T @ _centred(b, m)
    skew = np.array([h[1, 2] - h[2, 1], h[2, 0] - h[0, 2], h[0, 1] - h[1, 0]])
    n = np.empty((4, 4))
    n[0, 0] = np.trace(h)
    n[0, 1:] = n[1:, 0] = skew
    n[1:, 1:] = h + h.T - np.trace(h) * np.eye(3)
    w, v = np.linalg.eigh(n)
    top = v[:, w >= w[-1] - 1e-10 * np.abs(w).max()]
    q = top @ top[0]
    q = q / np.linalg.norm(q) if np.linalg.norm(q) > 1e-10 else top[:, -1]
    q = -q if q[0] < 0 else q
    sin = np.linalg.norm(q[1:])
    if sin == 0:
        return np.zeros(3)
    return 2 * np.arctan2(sin, q[0]) / sin * q[1:]


def _generators(mol):
    """G_x, G_y, G_z over mol's AOs, each turned about its own atom: under the
    rotation vector w every AO's axes turn by exp(w·G), D with
    S(turned) = D S D^T. G is -(r × ∇) in each shell's 2l + 1 real
    spherical harmonics, antisymmetric, and the same for every radial part.
    """
    of = {}
    for ell in {mol.bas_angular(i) for i in range(mol.nbas)}:
        one = gto.M(atom="H", basis={"H": [[ell, [1.0, 1.0]]]}, spin=1, verbose=0)
        norm = one.intor("int1e_ovlp")[0, 0]
        of[ell] = -one.intor("int1e_cg_irxp", comp=3) / norm
    shells = [
        of[mol.bas_angular(i)] for i in range(mol.nbas) for _ in range(mol.bas_nctr(i))
    ]
    return np.array([block_diag(*(g[k] for g in shells)) for k in range(3)])


def _turn_derivative(mol):
    """∂w_k/∂R_Ax of _turn(mol, mol displaced) at no displacement, [A, x, k]:
    I^-1 Σ_A m_A r_A × δR_A, I the inertia tensor, a linear molecule's turn
    about its own axis left out as _turn leaves it.
    """
    m = _masses(mol)
    r = _centred(mol, m)
    inertia = np.eye(3) * (m @ (r * r).sum(axis=1)) - (r * m[:, None]).T @ r
    moment = np.array([np.cross(x, np.eye(3)) for x in r]) * m[:, None, None]
    return moment @ np.linalg.pinv(inertia, rcond=1e-10, hermitian=True)


def _frame_term(mc, lo, hi):
    """What the followed overlap's derivative has beside PySCF's coupling
    with its translation factors on (experimental/aims/note.md, "Orbitals
    that follow the nuclei"):

        Σ_pq γ_pq (C^T (½ [S^½, ∂S^½] - S^½ (∂w·G) S^½) C)_pq,
        γ_pq = <φ_lo|p†q|φ_hi>, active.

    The second term is the AOs' axes turning with the molecule. In the first,
    with S = u r² u^T, ∂S^½ is ∂S_ab / (r_a + r_b) in S's eigenvectors, so
    the commutator is f_ab ∂S_ab with f_ab = (r_a - r_b)/(r_a + r_b): one
    trace of ∂S with a symmetric matrix, and no division by a gap.
    """
    mol, nc, na = mc.mol, mc.ncore, mc.ncas
    root, r, u = _root_overlap(mol)
    # trans_rdm1(bra, ket)[p, q] = <bra|q†p|ket>.
    gamma = direct_spin1.trans_rdm1(mc.ci[lo], mc.ci[hi], na, mc.nelecas).T
    c = u.T @ mc.mo_coeff[:, nc : nc + na]
    f = np.subtract.outer(r, r) / np.add.outer(r, r)
    w = u @ (0.5 * f * (c @ gamma @ c.T)) @ u.T
    # <∂μ/∂R|ν> = -<∇μ|ν> for R the centre of μ, and ∂S is that and its transpose.
    ds = -mol.intor("int1e_ipovlp", comp=3)
    t = np.einsum("xmn,mn->mx", ds, w + w.T)
    t = np.array([t[p0:p1].sum(axis=0) for _, _, p0, p1 in mol.aoslice_by_atom()])
    c = root @ mc.mo_coeff[:, nc : nc + na]
    turning = np.einsum("mp,kmn,nq,pq->k", c, _generators(mol), c, gamma, optimize=True)
    return t - _turn_derivative(mol) @ turning


def _couplings(mc, pairs, frame):
    """d_IJ = <φ_I|∇φ_J> for each asked (I, J), the derivative of the frame's
    state overlap: in frame "space" the full coupling (CSF term in); in frame
    "follow" the one with the translation factors on (CSF term out), plus
    _frame_term.

    PySCF's kernel(state=(I, J)) returns <φ_I|∇φ_J>, the opposite of its
    docstring (#667); the order was fixed against a central difference of
    the state overlap (README, "Couplings"). One kernel is run per unordered
    pair, for (min, max), and the reverse order is its negative.
    """
    nac = mc.nac_method()
    found = {}
    out = []
    for i, j in pairs:
        lo, hi = min(i, j), max(i, j)
        if (lo, hi) not in found:
            CALLS["coupling"] += 1
            d = nac.kernel(state=(lo, hi), use_etfs=frame == "follow", mult_ediff=False)
            if not nac.converged:
                raise RuntimeError(
                    "the coupling's Lagrange multipliers did not converge"
                )
            if frame == "follow":
                d = d + _frame_term(mc, lo, hi)
            found[(lo, hi)] = np.ascontiguousarray(d)
        d = found[(lo, hi)]
        out.append(d if (i, j) == (lo, hi) else -d)
    return out


def _states(s_mo, nc, na, nelec, bra, ket):
    """O_IJ over two points' CI vectors, from their MO overlap s_mo.

    Every determinant of either point holds the same doubly occupied core, so
    each determinant overlap is det(S_cc) det(T[P, Q]) per spin, P and Q the
    occupied active orbitals, with T = S_aa − S_ac S_cc⁻¹ S_ca the Schur
    complement of the core block: exact, with no core–active block
    neglected. T goes into fci.addons.overlap, and the core enters as the
    factor det(S_cc)², one determinant per spin.
    """
    CALLS["overlap"] += 1
    core, act = slice(0, nc), slice(nc, nc + na)
    s_cc = s_mo[core, core]
    t = s_mo[act, act] - s_mo[act, core] @ np.linalg.solve(s_cc, s_mo[core, act])
    core_active = max(
        np.abs(s_mo[core, act]).max(initial=0.0),
        np.abs(s_mo[act, core]).max(initial=0.0),
    )
    o = np.array([[addons.overlap(b, k, na, nelec, s=t) for k in ket] for b in bra])
    o = np.ascontiguousarray(np.linalg.det(s_cc) ** 2 * o)
    return {
        "states": o,
        "core_active": float(core_active),
        "singular": np.linalg.svd(o, compute_uv=False),
    }


def _mo_overlap(a, c_a, b, c_b, frame):
    """The MO overlap of molecules a and b's orbitals.

    Frame "space": C_aᵀ S(a, b) C_b, the orbitals where they are. "follow":
    C_aᵀ S_a^½ Dᵀ S_b^½ C_b, each point's orbitals in its own
    Löwdin-orthonormal AOs and those taken as one set, D turning their axes by
    the rotation that best fits a's atoms onto b's (_turn), so that an orbital
    moving with its atom and turning with the molecule keeps its overlap.
    """
    if frame == "follow":
        d = expm(np.tensordot(_turn(a, b), _generators(a), 1))
        return c_a.T @ _root_overlap(a)[0] @ d.T @ _root_overlap(b)[0] @ c_b
    return c_a.T @ gto.intor_cross("int1e_ovlp", a, b) @ c_b


def _spins(nelecas, two_s):
    na = (nelecas + two_s) // 2
    return na, nelecas - na


def between(symbols, basis, charge, ncas, nelecas, two_s, frame, a, b):
    """The state overlap of two converged points, O_IJ = <φ_I(a)|φ_J(b)>."""
    at_a, at_b = (_molecule(symbols, p["geometry"], basis, charge) for p in (a, b))
    s_mo = _mo_overlap(at_a, a["mo"], at_b, b["mo"], frame)
    nc = (at_a.nelectron - nelecas) // 2
    return _states(s_mo, nc, ncas, _spins(nelecas, two_s), a["ci"], b["ci"])


def dipoles(symbols, basis, charge, ncas, nelec, geometry, mo, ci, pairs):
    """<S²> of each state, and <φ_I|μ|φ_J> for each (I, J), I = J among them.

    μ = Σ_A Z_A R_A - Σr about the centre of nuclear charge, where the
    nuclei's own term is 0. The electrons' is the spin-summed (transition)
    density of the CI vectors with the active orbitals' position integrals,
    and on the diagonal the doubly occupied core's, which enters an I != J
    only times <φ_I|φ_J> = 0.
    """
    mol = _molecule(symbols, geometry, basis, charge)
    z = mol.atom_charges()
    with mol.with_common_orig(z @ mol.atom_coords() / z.sum()):
        r = mol.intor_symmetric("int1e_r")
    ncore = (mol.nelectron - sum(nelec)) // 2
    core, act = mo[:, :ncore], mo[:, ncore : ncore + ncas]
    held = 2.0 * np.einsum("mi,xmn,ni->x", core, r, core, optimize=True)
    r = act.T @ r @ act
    spins = [spin_op.spin_square(c, ncas, nelec)[0] for c in ci]
    out = []
    for i, j in pairs:
        gamma = direct_spin1.trans_rdm1(ci[i], ci[j], ncas, nelec)
        d = -np.einsum("xpq,pq->x", r, gamma)
        out.append(d - held if i == j else d)
    return np.array(spins), np.array(out).reshape(-1, 3)


def _check_spins(ci, ncas, nelec, two_s):
    """Refuses a CI vector of another spin than two_s's, naming the state."""
    want = 0.25 * two_s * (two_s + 2)
    for i, c in enumerate(ci):
        ss = float(spin_op.spin_square(c, ncas, nelec)[0])
        if abs(ss - want) > SPIN_TOL:
            raise RuntimeError(f"state {i} has <S²> = {ss:.6f}, not {want}")


def pi_share(symbols, basis, charge, ncas, nelecas, geometry, mo, centres):
    """The least and the largest share any orbital of the active space has in the
    π p functions of the atoms centres: per centre and p shell, the one along the
    normal of the plane through its three nearest atoms.

    The eigenvalues of C^T P C, C the active orbitals in the Löwdin-orthonormal
    AOs and P the projector on those functions, so no rotation among the active
    orbitals changes them.
    """
    mol = _molecule(symbols, geometry, basis, charge)
    ncore = (mol.nelectron - nelecas) // 2
    c = _root_overlap(mol)[0] @ mo[:, ncore : ncore + ncas]
    x, at = mol.atom_coords(), mol.ao_loc_nr()
    found = np.zeros((ncas, ncas))
    for a in centres:
        near = x[np.argsort(np.linalg.norm(x - x[a], axis=1))[1:4]]
        n = np.cross(near[1] - near[0], near[2] - near[0])
        n = n / np.linalg.norm(n)
        for i in range(mol.nbas):
            if mol.bas_atom(i) == a and mol.bas_angular(i) == 1:
                # PySCF orders a p shell x, y, z, contraction by contraction.
                v = c[at[i] : at[i + 1]].reshape(mol.bas_nctr(i), 3, ncas)
                v = np.einsum("x,cxp->cp", n, v)
                found += v.T @ v
    w = np.linalg.eigvalsh(found)
    return float(w[0]), float(w[-1])


def evaluate(
    symbols,
    basis,
    ncas,
    nelecas,
    nstates,
    two_s,
    states,
    couplings,
    geometry,
    settings,
    start,
    carried,
):
    lib.num_threads(settings["threads"])
    charge = settings["charge"]
    mol = _molecule(symbols, geometry, basis, charge)
    mf = scf.RHF(mol)
    if start is None:
        mf.conv_tol = settings["scf_conv_tol"]
        mf.kernel()
        if not mf.converged:
            return {
                "converged": False,
                "iterations": 0,
                "energies": np.empty(0),
                "gradients": [],
                "couplings": [],
                "overlap": None,
                "mo": np.empty((0, 0)),
                "ci": [],
            }
        mo0, ci0 = None, None
    else:
        mo0 = _start(mol, symbols, basis, charge, start, settings["carry"])
        ci0 = list(start["ci"])
    nelec = _spins(nelecas, two_s)
    mc = mcscf.CASSCF(mf, ncas, nelec)
    mc = mc.state_average_([1.0 / nstates] * nstates)
    mc.fix_spin_(shift=SPIN_SHIFT, ss=0.25 * two_s * (two_s + 2))
    mc.conv_tol = settings["conv_tol"]
    mc.conv_tol_grad = settings["conv_tol_grad"]
    mc.max_cycle_macro = settings["max_cycle_macro"]
    mc.ah_conv_tol = settings["ah_conv_tol"]
    mc.ah_start_tol = settings["ah_start_tol"]
    mc.ah_max_cycle = settings["ah_max_cycle"]
    mc.fcisolver.conv_tol = settings["ci_conv_tol"]
    _hold_step_cap(mc)
    iterations = [0]

    def count(env):
        iterations[0] = env["imacro"] + 1

    mc.callback = count
    CALLS["casscf"] += 1
    mc.kernel(mo0, ci0)
    converged = bool(mc.converged) and _polish(
        mc, settings["polish_tol"], settings["polish_max_cycle"]
    )
    if converged:
        _check_spins(mc.ci, ncas, nelec, two_s)
    gradients = []
    if converged:
        gradients = _gradients(mc, states)
    nacs, overlap = [], None
    if converged:
        frame = settings["frame"]
        nacs = _couplings(mc, couplings, frame)
        if carried is not None:
            old = _molecule(symbols, carried["geometry"], basis, charge)
            s_mo = _mo_overlap(old, carried["mo"], mol, mc.mo_coeff, frame)
            overlap = _states(s_mo, mc.ncore, ncas, nelec, carried["ci"], mc.ci)
    return {
        "converged": converged,
        "iterations": iterations[0],
        "energies": np.ascontiguousarray(mc.e_states, dtype=float),
        "gradients": gradients,
        "couplings": nacs,
        "overlap": overlap,
        "mo": np.ascontiguousarray(mc.mo_coeff),
        "ci": [np.ascontiguousarray(c) for c in mc.ci],
    }
