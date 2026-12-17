"""The uniform theory's properties from RDMs (note, section 3.4, Eqs.
`order` and `weyl`, and section 9), run by hand from the repository root:

    OMP_NUM_THREADS=4 uv run --frozen --group tools pytest -rs -s \\
        experimental/invariant_nevpt2/test_properties.py

Each test prints the numbers it bars:

- **Ordering** (Eq. `order`), on `h8_sto3g_sa3_polished`: for each root
  with every denominator positive, C_NN(conventional) >= C_NN(uniform) >=
  C_NN(uncontracted), the last `brute_force.whole_space` (#4324's space
  taken whole), each to the generator's BRUTE_FORCE, 1e-10. A root
  qualifies when the uniform theory's omega + Delta_t - E_N are all
  positive and H_D - <N|H_D|N> is positive definite on the whole
  determinant space outside the CAS (each external occupation pattern's
  block, which contains whole_space's span), the larger space of each
  inequality's pair; the test prints which roots did.
- **The metric bound** (Eq. `weyl`), on both cases: per class,
  sigma_j(union) >= max_M sigma_j(S_M) for every j (descending), to 1e-12
  of sigma_1(union).
- **Separability**: two non-interacting H4 (STO-3G, 1 inactive /
  CAS(2,2) / 1 virtual each, every integral between them zero), the model
  space {0_A, 1_A} x 0_B: the supersystem's two energies equal fragment
  A's two-root uniform energies plus B's single-state one to 1e-9 Eh. The
  states are built here from the integrals (dense CASCI, the
  state-averaged Fock's diagonal as the orbital energies, which is
  canonical: each fragment has one inactive and one virtual orbital and
  nothing couples the two), in the generator's `State` layout.
"""

from __future__ import annotations

import types

import brute_force as bf
import frame
import numpy
import pytest
import states
import uniform
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import spin_op

ref = states.ref
ORDER = ref.tolerances()["pc_brute_force"]  # BRUTE_FORCE, 1e-10
WEYL = 1e-12
SEPARABLE = 1e-9
ORDERING_CASE = "h8_sto3g_sa3_polished"
FRAGMENT_A = "H 0 0 0; H 0 0 0.9; H 0 0 2.1; H 0 0 3.0"
FRAGMENT_B = "H 0 0 0; H 0 0 0.8; H 0.3 0 2.0; H 0.3 0 2.85"


# ------------------------------------------------------------- the ordering


def uncontracted_floor(space: dict) -> float:
    """The lowest eigenvalue of H_D over the determinants outside the CAS
    that E_pq E_rs can reach (at most two holes and two particles), one
    block per external occupation pattern (H_D keeps the pattern)."""
    key = space["key"].ravel()
    holes, parts = space["holes"].ravel(), space["parts"].ravel()
    outside = ((holes > 0) | (parts > 0)) & (holes <= 2) & (parts <= 2)
    lowest = numpy.inf
    for pattern in numpy.unique(key[outside]):
        rows = numpy.flatnonzero(key == pattern)
        q = numpy.zeros((len(key), len(rows)))
        q[rows, numpy.arange(len(rows))] = 1.0
        block = bf.dyall_on(space, q)[rows]
        lowest = min(lowest, float(numpy.linalg.eigvalsh(0.5 * (block + block.T))[0]))
    return lowest


def test_ordering():
    case = states.load(ORDERING_CASE)
    n = len(case.state.ci)
    uni = frame.effective_hamiltonian(case.state, case.rdms)
    conventional = uniform.effective_hamiltonian(
        case.state, case.rdms, block=True, pairs=uni["pairs"]
    )
    whole = bf.whole_space(case.state, case.space)
    floor = uncontracted_floor(case.space)
    whole_den = floor - numpy.asarray(case.space["e0"])
    diagonals = {
        "conventional": numpy.diag(conventional["c"]),
        "uniform": numpy.diag(uni["c"]),
        "uncontracted": numpy.diag(whole["c"]),
    }
    qualified = [
        j for j in range(n) if uni["denominators"][j] > 0.0 and whole_den[j] > 0.0
    ]
    print(f"\n{ORDERING_CASE}: smallest uniform denominators {uni['denominators']}")
    print(f"  smallest uncontracted H_D - h_NN {whole_den}")
    for label, values in diagonals.items():
        print(f"  C_NN {label:12s} {values}")
    margins = []
    for j in range(n):
        left = diagonals["conventional"][j] - diagonals["uniform"][j]
        right = diagonals["uniform"][j] - diagonals["uncontracted"][j]
        margins.append((left, right))
        print(
            f"  root {j}{' (qualifies)' if j in qualified else ''}: "
            f"conventional - uniform {left:.3e}, uniform - uncontracted {right:.3e}"
        )
    print(f"  qualifying roots {qualified}; refusals {uni['refusals'] or 'none'}")
    assert qualified, "no root has every denominator positive"
    for j in qualified:
        assert margins[j][0] >= -ORDER and margins[j][1] >= -ORDER, j


# --------------------------------------------------------- the metric bound


@pytest.mark.parametrize("name", states.CASES)
def test_metric_bound(name):
    case = states.load(name)
    out = frame.effective_hamiltonian(case.state, case.rdms)
    worst, lines = numpy.inf, []
    for key in frame.KEYS:
        union = out["classes"][key]["union"]
        roots = out["classes"][key]["roots"]
        d = roots[0]["dim"]
        best = numpy.max([r["sigma"][::-1] for r in roots], axis=0)
        margin = float(((union["sigma"][::-1][:d] - best) / union["largest"]).min())
        worst = min(worst, margin)
        ratio = union["largest"] / sum(r["largest"] for r in roots)
        lines.append(f"{key} {margin:.1e} (sigma_1 / sum {ratio:.3f})")
    print(
        f"\n{name}: min_j [sigma_j(union) - max_M sigma_j(S_M)] / sigma_1: "
        + ", ".join(lines)
    )
    assert worst >= -WEYL


# ------------------------------------------------------------ separability


def molecule_integrals(atom: str) -> tuple:
    """RHF MO h1, (pq|rs) and the nuclear repulsion, STO-3G."""
    mol = gto.M(atom=atom, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
    return c.T @ mf.get_hcore() @ c, eri, mol.energy_nuc()


def singlets(h1e, eri_act, ncas, nelecas, ecore) -> tuple:
    """Every singlet of the dense active Hamiltonian: energies (with
    ecore) and CI vectors, ascending."""
    na = fci.cistring.num_strings(ncas, nelecas[0])
    nb = fci.cistring.num_strings(ncas, nelecas[1])
    absorbed = fci.direct_spin1.absorb_h1e(h1e, eri_act, ncas, nelecas, 0.5)
    eye = numpy.eye(na * nb)
    dense = numpy.array(
        [
            fci.direct_spin1.contract_2e(
                absorbed, eye[k].reshape(na, nb), ncas, nelecas
            ).ravel()
            for k in range(na * nb)
        ]
    )
    w, v = numpy.linalg.eigh(0.5 * (dense + dense.T))
    energies, vectors = [], []
    for k in range(len(w)):
        x = numpy.ascontiguousarray(v[:, k].reshape(na, nb))
        if abs(spin_op.spin_square(x, ncas, nelecas)[0]) < 1e-8:
            energies.append(w[k] + ecore)
            vectors.append(x)
    return numpy.array(energies), vectors


def integral_state(name, h1, eri, e0, ncore, ncas, nelecas, pick) -> tuple:
    """A `ref.State` and its transition RDMs from MO integrals: the dense
    CASCI's singlets, `pick(energies)` the roots kept (equal weights), the
    state-averaged Fock's diagonal as the orbital energies (asserted
    canonical), and `integral_blocks`' entries built from the exact
    integrals."""
    nmo = len(h1)
    nocc = ncore + ncas
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, nmo)
    h1eff = (
        h1
        + 2.0 * numpy.einsum("pqii->pq", eri[:, :, c, c])
        - numpy.einsum("piiq->pq", eri[:, c, c, :])
    )
    ecore = e0 + float(numpy.trace(h1[c, c]) + numpy.trace(h1eff[c, c]))
    energies, vectors = singlets(h1eff[a, a], eri[a, a, a, a], ncas, nelecas, ecore)
    roots = pick(energies)
    ci = [vectors[j] for j in roots]
    g = sum(fci.direct_spin1.make_rdm1(x, ncas, nelecas) for x in ci) / len(ci)
    fock = (
        h1eff
        + numpy.einsum("pqtu,tu->pq", eri[:, :, a, a], g)
        - 0.5 * numpy.einsum("ptuq,tu->pq", eri[:, a, a, :], g)
    )
    for s in (c, v):
        off = fock[s, s] - numpy.diag(numpy.diag(fock[s, s]))
        assert numpy.abs(off).max(initial=0.0) < 1e-12, f"{name}: not canonical"
    mo_energy = numpy.diag(fock).copy()
    ppaa, papa = eri[:, :, a, a], eri[:, a, :, a]
    pacv, cvcv = eri[:, a, c, v], eri[c, v, c, v]
    h2e_v_sr = ppaa[v, a].transpose(0, 2, 1, 3)
    blocks = {
        "h1e": h1eff[a, a],
        "h2e": ppaa[a, a].transpose(0, 2, 1, 3),
        "e_core": mo_energy[c],
        "e_virt": mo_energy[v],
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
        "_cvcv": cvcv,
        "_h2e_v_Sr": h2e_v_sr,
        "_h2e_v_Si": ppaa[a, c].transpose(0, 2, 1, 3),
        "_h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
        "_h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
        "_h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
        "_h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
        "_h2e_v1_Sir": ppaa[v, c].transpose(0, 2, 1, 3),
        "_h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
    }
    state = ref.State(
        name=name,
        record={},
        casci=types.SimpleNamespace(ncore=ncore, ncas=ncas, nelecas=nelecas),
        mo=numpy.eye(nmo),
        mo_energy=mo_energy,
        ci=ci,
        energies=energies[roots],
        weights=[1.0 / len(ci)] * len(ci),
        blocks=blocks,
    )
    rdms, _, _ = ref.transition_rdms(state)
    return state, rdms


def test_separability():
    fa, fb = molecule_integrals(FRAGMENT_A), molecule_integrals(FRAGMENT_B)
    a_state, a_rdms = integral_state("A", *fa, 1, 2, (1, 1), lambda e: [0, 1])
    b_state, b_rdms = integral_state("B", *fb, 1, 2, (1, 1), lambda e: [0])
    h1 = numpy.zeros((8, 8))
    eri = numpy.zeros((8,) * 4)
    h1[:4, :4], h1[4:, 4:] = fa[0], fb[0]
    eri[:4, :4, :4, :4], eri[4:, 4:, 4:, 4:] = fa[1], fb[1]
    # Inactive A, B; active A, A, B, B; virtual A, B.
    perm = [0, 4, 1, 2, 5, 6, 3, 7]
    h1 = h1[numpy.ix_(perm, perm)]
    eri = eri[numpy.ix_(perm, perm, perm, perm)]
    targets = a_state.energies + b_state.energies[0]

    def pick(energies):
        roots = []
        for t in targets:
            match = numpy.flatnonzero(numpy.abs(energies - t) < 1e-9)
            assert len(match) == 1, (t, energies)
            roots.append(int(match[0]))
        return roots

    ab_state, ab_rdms = integral_state("AB", h1, eri, fa[2] + fb[2], 2, 4, (2, 2), pick)
    a = frame.effective_hamiltonian(a_state, a_rdms)
    b = frame.effective_hamiltonian(b_state, b_rdms)
    ab = frame.effective_hamiltonian(ab_state, ab_rdms)
    want = a["eigenvalues"] + b["eigenvalues"][0]
    miss = float(numpy.abs(ab["eigenvalues"] - want).max())
    roots = float(numpy.abs(ab_state.energies - targets).max())
    print(
        f"\nseparability: supersystem roots off E_A + E_B by {roots:.1e}; "
        f"uniform energies {ab['eigenvalues']} vs fragments {want}: "
        f"{miss:.1e} (correlation A {a['eigenvalues'] - a_state.energies}, "
        f"B {b['eigenvalues'][0] - b_state.energies[0]:.6e}); refusals "
        f"{(a['refusals'] + b['refusals'] + ab['refusals']) or 'none'}"
    )
    for key in frame.KEYS:
        print(
            f"  {key:5s} kept: A {a['classes'][key]['union']['kept']}, "
            f"B {b['classes'][key]['union']['kept']}, "
            f"AB {ab['classes'][key]['union']['kept']}"
        )
    assert miss < SEPARABLE
