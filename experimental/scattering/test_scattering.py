"""Checks of scattering.py, run by hand:

    uv run --group tools pytest -rs experimental/scattering

Each test names, in its docstring, what it catches (the issue's table).
"""

from __future__ import annotations

import driver
import numpy as np
import pytest
import scattering as sc
from pyscf import dft, fci, gto, mcscf, scf
from pyscf.data.nist import BOHR

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water():
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    return mol, mf


@pytest.fixture(scope="module")
def water_cas(water):
    """SA-CASSCF(4,4) over three singlets, and its transition matrices."""
    mol, mf = water
    mc = mcscf.CASSCF(mf, 4, 4).state_average_([1 / 3] * 3)
    mc.fcisolver.spin = 0
    mc.kernel()
    dm1, dm2 = driver.transition_rdms(mc)
    return mol, mc, dm1, dm2


def cas_target(mol, mc, dm1, dm2, u=None):
    u = np.eye(len(dm1)) if u is None else u
    g1, g2 = sc.rotate_densities(dm1, dm2, u)
    c = mc.mo_coeff[:, : mc.ncore + mc.ncas]
    return sc.Target(mol, c, mc.ncore, g1, g2)


def rhf_target(mol, mf):
    nocc = mol.nelectron // 2
    return sc.Target(
        mol, mf.mo_coeff[:, :nocc], nocc, np.zeros((1, 0, 0)), np.zeros((1,) + (0,) * 4)
    )


def test_ft_against_grid_one_shell_pair():
    """The integral's sign and phase: ft_aopair against a grid integral."""
    mol = gto.M(atom="O 0 0 0; C 0.3 0.2 1.3", basis="cc-pvdz", verbose=0)
    grids = dft.gen_grid.Grids(mol)
    grids.level = 8
    grids.build()
    ao = mol.eval_gto("GTOval", grids.coords)
    s = np.array([0.9, -0.5, 1.2])
    # One p shell on O and one d shell on C.
    p = mol.search_ao_label("O 2p")[:3]
    d = mol.search_ao_label("C 3d")
    phase = grids.weights * np.exp(1j * grids.coords @ s)
    num = np.einsum("g,gu,gv->uv", phase, ao[:, p], ao[:, d])
    m = sc.ao_pair_ft(mol, s[None])[0][np.ix_(p, d)]
    assert abs(num).max() > 1e-2
    np.testing.assert_allclose(m, num, atol=1e-8)


def test_m_at_zero_is_overlap(water):
    """M(0) equals the overlap matrix: the integral's convention."""
    mol, _ = water
    m = sc.ao_pair_ft(mol, np.zeros((1, 3)))[0]
    np.testing.assert_allclose(m, mol.intor("int1e_ovlp"), atol=1e-13)


def test_form_and_pair_at_zero(water_cas):
    """F(0) = N_e and P(0) = N_e (N_e - 1): normalisation and index order."""
    mol, mc, dm1, dm2 = water_cas
    t = cas_target(mol, mc, dm1, dm2)
    m = sc.mo_block(t, np.zeros((1, 3)))
    f, p = sc.form_and_pair(m, t.ncore, t.gammas, t.Gammas)
    ne = mol.nelectron
    np.testing.assert_allclose(f[:, 0].real, ne, atol=1e-10)
    np.testing.assert_allclose(p[:, 0], ne * (ne - 1), atol=1e-9)


def test_core_active_formula_against_full_rdms(water_cas):
    """The core, mixed and active terms of P against the full Gamma."""
    mol, mc, dm1, dm2 = water_cas
    t = cas_target(mol, mc, dm1, dm2)
    rng = np.random.default_rng(1)
    m = sc.mo_block(t, rng.normal(size=(5, 3)))
    f, p = sc.form_and_pair(m, t.ncore, t.gammas, t.Gammas)
    for k in range(t.nstate):
        g1, g2 = sc.full_rdms(t.ncore, t.gammas[k], t.Gammas[k])
        f_ref = np.einsum("pq,gpq->g", g1, m)
        p_ref = np.einsum("pqrs,gpq,grs->g", g2, m, m.conj()).real
        np.testing.assert_allclose(f[k], f_ref, atol=1e-12)
        np.testing.assert_allclose(p[k], p_ref, atol=1e-10)


def _low_s_limit(t, key, s=3e-3):
    """lim I(s)/s^2 as s -> 0, Richardson-extrapolated from s and 2s."""
    a = sc.signals_at(t, s, 11)[key] / s**2
    b = sc.signals_at(t, 2 * s, 11)[key] / (2 * s) ** 2
    return (4 * a - b) / 3


def test_inelastic_low_s_is_dipole_variance(water_cas):
    """I_inel -> (s^2/3)(<mu.mu> - <mu>.<mu>) as s -> 0: the pair term."""
    mol, mc, dm1, dm2 = water_cas
    t = cas_target(mol, mc, dm1, dm2)
    c = t.c_occ
    r = np.einsum("kuv,up,vq->kpq", mol.intor("int1e_r"), c, c)
    r2 = np.einsum("uv,up,vq->pq", mol.intor("int1e_r2"), c, c)
    got = _low_s_limit(t, "inel")
    for k in range(t.nstate):
        g1, g2 = sc.full_rdms(t.ncore, t.gammas[k], t.Gammas[k])
        mu = np.einsum("pq,kpq->k", g1, r)
        mumu = np.einsum("pq,pq->", g1, r2) + np.einsum("pqrs,kpq,krs->", g2, r, r)
        np.testing.assert_allclose(got[k], (mumu - mu @ mu) / 3, rtol=1e-6)


def test_elastic_low_s_is_charge_moments(water_cas):
    """Elastic at low s: the charge's dipole (the cross term's sign), and <F>
    against the electrons' second moment."""
    mol, mc, dm1, dm2 = water_cas
    t = cas_target(mol, mc, dm1, dm2)
    c = t.c_occ
    r = np.einsum("kuv,up,vq->kpq", mol.intor("int1e_r"), c, c)
    rr = np.einsum("uv,up,vq->pq", mol.intor("int1e_r2"), c, c)
    zr = mol.atom_charges() @ mol.atom_coords()
    el = _low_s_limit(t, "el")
    s = 1e-3
    got = sc.signals_at(t, s, 11)
    for k in range(t.nstate):
        g1, _ = sc.full_rdms(t.ncore, t.gammas[k], t.Gammas[k])
        dip = zr - np.einsum("pq,kpq->k", g1, r)
        np.testing.assert_allclose(el[k], dip @ dip / 3, rtol=1e-4)
        f_want = mol.nelectron - s * s / 6 * np.einsum("pq,pq->", g1, rr)
        np.testing.assert_allclose(got["F"][k], f_want, rtol=0, atol=1e-11)


def _even_tempered_h():
    exps = 0.02 * 2.2 ** np.arange(18)
    return gto.M(
        atom="H 0 0 0", basis={"H": [[0, [e, 1.0]] for e in exps]}, spin=1, verbose=0
    )


def test_hydrogen_against_analytic():
    """H atom against the analytic 1s factors: the integral, the units of s."""
    mol = _even_tempered_h()
    mf = scf.UHF(mol).run()
    c = mf.mo_coeff[0][:, :1]
    t = sc.Target(mol, c, 0, np.ones((1, 1, 1)), np.zeros((1, 1, 1, 1, 1)))
    s_ang = np.array([0.3, 1.0, 3.0, 6.0, 10.0])
    for sa in s_ang:
        s = sa * BOHR  # bohr^-1
        f_exact = 16.0 / (4.0 + s * s) ** 2
        got = sc.signals_at(t, s, 11)
        assert got["F"][0] == pytest.approx(f_exact, abs=2e-5)
        assert got["inel"][0] == pytest.approx(1 - f_exact**2, abs=4e-5)
        assert got["el"][0] == pytest.approx((1 - f_exact) ** 2, abs=4e-5)
    # The independent-atom route agrees.
    model = sc.iam(mol, s_ang * BOHR)
    f_exact = 16.0 / (4.0 + (s_ang * BOHR) ** 2) ** 2
    np.testing.assert_allclose(model["el"], (1 - f_exact) ** 2, atol=4e-5)
    np.testing.assert_allclose(model["inel"], 1 - f_exact**2, atol=4e-5)


def test_helium_against_references():
    """He against a converged reference: a radial quadrature of the same HF
    density, tightly, and the tabulated HF X-ray factor, loosely."""
    mol = gto.M(atom="He 0 0 0", basis="aug-cc-pvqz", verbose=0)
    mf = scf.RHF(mol).run()
    s_ang = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    fac = sc.atomic_factors(mol, s_ang * BOHR)["He"][0]
    # Radial quadrature of rho(r) j0(s r) 4 pi r^2.
    r = np.linspace(1e-6, 12.0, 24001)
    ao = mol.eval_gto("GTOval", np.column_stack([r, 0 * r, 0 * r]))
    rho = np.einsum("gu,uv,gv->g", ao, mf.make_rdm1(), ao)
    for sa, f in zip(s_ang, fac, strict=True):
        integrand = rho * sc.j0(sa * BOHR * r) * 4 * np.pi * r * r
        assert f == pytest.approx(np.trapezoid(integrand, r), abs=1e-7)
    np.testing.assert_allclose(fac, sc.cromer_mann("He", s_ang), atol=3e-3)


def test_superposition_of_atoms_is_iam_elastic(water):
    """A superposition of atomic densities reproduces the independent-atom
    elastic signal: the whole orientation average."""
    mol, _ = water
    blocks = sc.atomic_densities(mol)
    d = np.zeros((mol.nao, mol.nao))
    for i, (_, _, a0, a1) in enumerate(mol.aoslice_by_atom()):
        d[a0:a1, a0:a1] = blocks[mol.atom_pure_symbol(i)][3]
    # Natural orbitals of the superposition, all "active", Gamma unused.
    sh = mol.intor("int1e_ovlp")
    w, v = np.linalg.eigh(sh)
    x = v @ np.diag(w**-0.5) @ v.T
    occ, u = np.linalg.eigh(np.linalg.inv(x) @ d @ np.linalg.inv(x))
    keep = occ > 1e-10
    c = x @ u[:, keep]
    n = int(keep.sum())
    t = sc.Target(mol, c, 0, np.diag(occ[keep])[None], np.zeros((1,) + (n,) * 4))
    s_ang = np.array([0.3, 1.0, 2.5, 5.0])
    model = sc.iam(mol, s_ang * BOHR)
    got = [sc.signals_at(t, sa * BOHR, 41)["el"][0] for sa in s_ang]
    np.testing.assert_allclose(got, model["el"], rtol=1e-6, atol=1e-8)


def test_rotation_invariance():
    """The signal is unchanged when the molecule is rotated: the quadrature."""
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    coords = mol.atom_coords(unit="angstrom") @ q.T
    rot = gto.M(
        atom=[[mol.atom_symbol(i), coords[i]] for i in range(mol.natm)],
        basis="6-31g",
        verbose=0,
    )
    s = np.array([0.5, 2.0, 5.0]) * BOHR
    sigs = []
    for m in (mol, rot):
        mf = scf.RHF(m).run(conv_tol=1e-12)
        sigs.append(sc.scatter(rhf_target(m, mf), s, tol=1e-8))
    np.testing.assert_allclose(sigs[0].el, sigs[1].el, rtol=1e-6)
    np.testing.assert_allclose(sigs[0].inel, sigs[1].inel, rtol=1e-6)


def test_rhf_as_cas_equals_all_core(water):
    """An RHF determinant as a CAS with frontier orbitals active equals it as
    all core: the core, mixed and active terms against each other."""
    mol, mf = water
    nocc = mol.nelectron // 2
    ncore, ncas, nelecas = nocc - 2, 4, (2, 2)
    ci = np.zeros((fci.cistring.num_strings(ncas, 2),) * 2)
    ci[0, 0] = 1.0  # the lowest string: the two lowest active orbitals filled
    g1, g2 = fci.direct_spin1.make_rdm12(ci, ncas, nelecas)
    cas = sc.Target(mol, mf.mo_coeff[:, : ncore + ncas], ncore, g1[None], g2[None])
    core = rhf_target(mol, mf)
    for s in np.array([0.3, 1.5, 4.0]) * BOHR:
        a, b = sc.signals_at(cas, s, 29), sc.signals_at(core, s, 29)
        for key in ("el", "inel"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-11)


def test_rotation_u(water_cas):
    """U = identity reproduces the per-state result; a 2x2 rotation reproduces
    the rotated CI vectors' density matrices: the transition matrices."""
    mol, mc, dm1, dm2 = water_cas
    n, ne = mc.ncas, mc.nelecas
    s = 1.2 * BOHR
    per = cas_target(mol, mc, dm1, dm2)
    for k, ci in enumerate(mc.ci):
        g1, g2 = fci.direct_spin1.make_rdm12(ci, n, ne)
        direct = sc.Target(per.mol, per.c_occ, per.ncore, g1[None], g2[None])
        want = sc.signals_at(direct, s, 23)
        got = sc.signals_at(per, s, 23)
        assert got["tot"][k] == pytest.approx(want["tot"][0], rel=1e-12)

    th = 0.37
    u = np.eye(3)
    u[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    rot = cas_target(mol, mc, dm1, dm2, u)
    for i in range(2):
        ci = u[0, i] * mc.ci[0] + u[1, i] * mc.ci[1]
        g1, g2 = fci.direct_spin1.make_rdm12(ci, n, ne)
        np.testing.assert_allclose(rot.gammas[i], g1, atol=1e-12)
        np.testing.assert_allclose(rot.Gammas[i], g2, atol=1e-12)
        direct = sc.Target(per.mol, per.c_occ, per.ncore, g1[None], g2[None])
        assert sc.signals_at(rot, s, 23)["tot"][i] == pytest.approx(
            sc.signals_at(direct, s, 23)["tot"][0], rel=1e-12
        )


def test_command_line_round_trip(water_cas, tmp_path):
    """The driver's files and the command line, with a BSE JSON basis."""
    mol, mc, dm1, dm2 = water_cas
    path = driver.write_inputs(
        tmp_path, mol, "6-31g", mc.mo_coeff, mc.ncore, mc.ncas, dm1, dm2
    )
    stem = str(tmp_path / "out")
    rc = sc.main(
        [
            str(path),
            "--s-min",
            "0.3",
            "--s-max",
            "3",
            "--n-s",
            "4",
            "--ab-initio-max-s",
            "2",
            "--fraction",
            "0.005",
            "-o",
            stem,
            "-q",
        ]
    )
    assert rc == 0
    out = np.load(stem + ".npz")
    assert list(out["ab_initio"]) == [1, 1, 0, 0]
    np.testing.assert_allclose(out["state0_dI_over_I"], 0, atol=1e-14)
    assert np.all(out["state1_dI_over_I"][2:] == 0)  # the IAM above the cutoff
    np.testing.assert_allclose(
        out["state1_dI_over_I_scaled"], 0.005 * out["state1_dI_over_I"]
    )
    t = sc.load_target(path)
    assert t.nstate == 3 and t.ncore == mc.ncore and t.nact == 4


def test_degree_starts_from_the_geometry():
    """The rule's start and a loop from a low degree give the same signal, and a
    start too low for the magnitude is raised rather than kept."""
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    t = rhf_target(mol, scf.RHF(mol).run())
    s = np.array([0.5, 2.0, 5.0]) * BOHR
    tol = 1e-6
    rule, low = sc.scatter(t, s, tol), sc.scatter(t, s, tol, min_degree=3)
    for i in range(len(s)):
        level = sc.start_level(mol, s[i], tol)
        assert rule.degree[i] == sc.LEBEDEV_DEGREES[level + 1]
        pair = sc.LEBEDEV_DEGREES[level : level + 2]
        assert rule.vectors[i] == sum(len(sc.lebedev_half(d)[1]) for d in pair)
    assert not rule.raised.any() and low.raised[-1]
    for a, b in ((rule.el, low.el), (rule.inel, low.inel)):
        assert np.all(np.abs(a - b) <= 2 * tol * rule.tot)


def test_bse_basis_matches_pyscf_name(tmp_path):
    """A BSE JSON file read by path spans PySCF's basis of that name.

    BSE and PySCF write cc-pVDZ's general contractions differently, so the
    AOs differ but the space is the same: the RHF energies agree.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    bse = root / "data" / "basis" / "cc-pVDZ.json"
    cfg = {
        "atoms": [
            [a.split()[0], [float(x) for x in a.split()[1:]]] for a in WATER.split(";")
        ],
        "basis": str(bse),
    }
    a = sc.build_mol(cfg, tmp_path)
    b = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    assert a.nao == b.nao
    ea = scf.RHF(a).run(conv_tol=1e-11).e_tot
    eb = scf.RHF(b).run(conv_tol=1e-11).e_tot
    assert ea == pytest.approx(eb, abs=1e-8)


def test_spherical_average_is_the_orientation_average():
    """D_bar's form factor is the orientation average of the open-shell atom's."""
    mol = gto.M(atom="O 0 0 0", basis="cc-pvtz", spin=2, verbose=0)
    atom, da, db, dbar = sc.atomic_densities(mol)["O"]
    np.testing.assert_allclose(np.trace(dbar @ atom.intor("int1e_ovlp")), 8, atol=1e-10)
    dirs, w = sc.lebedev_half(41)
    for s in (0.4, 1.5, 4.0):
        m = sc.ao_pair_ft(atom, s * dirs)
        avg = np.einsum("uv,gvu->g", da + db, m).real @ w
        one = np.einsum("uv,vu->", dbar, m[0]).real
        assert one == pytest.approx(avg, abs=1e-12)
