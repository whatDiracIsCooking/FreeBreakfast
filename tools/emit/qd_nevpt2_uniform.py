"""The uniform PC-QD-NEVPT2 from a case's RDMs, and the union brute force
over every determinant it is checked against, in the roots' own frame
(h = diag(E)). `qd_nevpt2_uniform_reference.py` runs them.

**The RDM-level solve** (`effective_hamiltonian`). Per class with an
active index, the ordered pairs' blocks, S^(M,M') and S1^(M,M')
(`qd_nevpt2_reference.pc_metrics` over the pair's transition RDMs, bra M)
and the Dyall block K^(M,M') (`dyall_offroot_reference.pair_k`'s inner
products over the roots), are stacked over the compound index (M mu) into
the n d x n d metric S and

    A = K + S (h x 1_d),   h = diag(E),

cut at `pc_cut(n d)` and solved as one pencil A U = S U omega
(`pc_solve`). Each bra's right-hand side stacks `pc_y`'s inputs over the
span's roots, b^N_{t, M' mu} = (S^(M',N) x_t + S1^(M',N) h1_t)_mu, beta^N
= U^T b^N, and

    C_MN = -c sum_t sum_lambda beta^M_{t lambda} beta^N_{t lambda}
           / (omega_lambda + Delta_t - E_N)

(`pc_pair`, lambda = omega - E_N), H_eff = h + (C + C^T) / 2. Sijrs has no
active index: its coupling is the generator's SC one times 1_n. With
`block` every matrix is restricted to the ket's own block M' = N, one
solve per ket cut at `pc_cut(d)`: the conventional theory, `pc_qd`.

**The union brute force** (`brute_force`). Per class and external tuple t
the class's operators (`pc_operators`) on *every* root span one space,
orthonormalized with the singular values squared at or below
`pc_cut(n d)` of the largest dropped; there the first-order equation is
the Sylvester equation (Q^T H_D Q) X - X h = -Q^T H |roots>, h = <M|H_D|N>,
and C = (Q^T H |roots>)^T X.

**The properties** (`metric_spectra`, `separable_case`). Each class's
metric spectra, the union's and each root's own S^(M,M), for Eq.
`weyl`'s bound sigma_j(union) >= max_M sigma_j(S_M). And two
non-interacting H4 (STO-3G, 1 inactive / CAS(2,2) / 1 virtual each) and
their supersystem, every integral between the fragments exactly zero:
each fragment's (pq|rs) factored exactly, B the supermatrix's
eigenvectors over its eigenvalues above `FACTOR_CUT` of its largest, the
supersystem's B the two stacked over disjoint auxiliary rows, so the
device reads the model from its B blocks as it reads a fitted case.
"""

from __future__ import annotations

import itertools
import pathlib
import sys
import types

import numpy
import scipy.linalg
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import spin_op

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dyall_offroot_reference as offroot  # noqa: E402
import qd_nevpt2_reference as ref  # noqa: E402

#: The classes with an active index, in the generator's order.
KEYS = tuple(k for k in ref.CLASSES if k != "Sijrs")
PAIR_KEYS = ("dm1", "dm2", "dm3", "f3ca", "f3ac")
#: A factor's eigenvalue cut, relative to the supermatrix's largest: the
#: supermatrix is positive semidefinite, so what it drops is round-off.
FACTOR_CUT = 1e-14


# ------------------------------------------------------------- the inputs


def committed_blocks(path: pathlib.Path) -> dict:
    """`integral_blocks`' dictionary from a `qd_nevpt2/` case's committed
    arrays, its external slabs (underscored) contracted from the committed
    B blocks as `integral_blocks` contracts them from B."""
    load = lambda key: numpy.load(path / f"{key}.npy")  # noqa: E731 -- a shorthand local to these lines
    keys = ("B_aa", "B_ca", "B_va", "B_cv", "h1e", "h2e", "e_core", "e_virt")
    blk = {k: load(k) for k in keys + ("h1e_v_Sr", "h1e_v_Si", "h1e_v_Sir")}
    return {k: numpy.ascontiguousarray(v) for k, v in (blk | _external(blk)).items()}


def committed_case(path: pathlib.Path, nelecas: tuple[int, int]) -> tuple:
    """A `qd_nevpt2/` case from its committed arrays alone: a `State`
    carrying the roots, CASCI energies and blocks, and every ordered pair's
    committed transition RDMs (bra I), gated against `transition_rdms`
    over the committed roots at its `RDM_TOL`. With that miss."""
    blk = committed_blocks(path)
    ci = numpy.load(path / "ci.npy")
    ncas = blk["h1e"].shape[0]
    casci = types.SimpleNamespace(ncore=len(blk["e_core"]), ncas=ncas, nelecas=nelecas)
    state = ref.State(
        name=path.name,
        record={},
        casci=casci,
        mo=None,
        mo_energy=None,
        ci=list(ci),
        energies=numpy.load(path / "casci_energies.npy"),
        weights=list(numpy.load(path / "weights.npy")),
        blocks=blk,
    )
    fresh, _, _ = ref.transition_rdms(state)
    rdms, miss = {}, 0.0
    for (i, j), want in fresh.items():
        pair = path / f"pair_{i}_{j}"
        rdms[i, j] = {k: numpy.load(pair / f"{k}.npy") for k in PAIR_KEYS}
        miss = max(miss, *(numpy.abs(rdms[i, j][k] - want[k]).max() for k in PAIR_KEYS))
    assert miss < ref.RDM_TOL, f"{path.name}: committed pair RDMs off by {miss}"
    return state, rdms, float(miss)


def pair_blocks(state: ref.State, rdms: dict) -> dict:
    """Per ordered pair (M, M') and class with an active index, (S, S1, K)
    in `pc_metrics`' layout, S1 None where the class has none; K from
    `dyall_offroot_reference.blocks`, which gates it on a root against
    `pc_dyall`."""
    blk, n = state.blocks, len(state.ci)
    k, _, _ = offroot.blocks(
        blk["h1e"], blk["h2e"], state.ci, state.casci.nelecas, rdms
    )
    out = {}
    for i, j in itertools.product(range(n), repeat=2):
        metrics = ref.pc_metrics(blk, rdms[i, j], 1.0 if i == j else 0.0)
        out[i, j] = {key: (*metrics[key], k[i, j][key]) for key in KEYS}
    return out


# ------------------------------------------------------- the RDM-level solve


def _stack(pairs: dict, key: str, part: int, rows, cols) -> numpy.ndarray:
    return numpy.vstack(
        [numpy.hstack([pairs[m, mp][key][part] for mp in cols]) for m in rows]
    )


def effective_hamiltonian(
    state: ref.State, rdms: dict, pairs: dict, block: bool = False
) -> dict:
    """The uniform (with `block`, the conventional) PC-QD-NEVPT2 at h =
    diag(state.energies), over `pair_blocks`' `pairs`.

    Returns `couplings` (n, n, class), C[M, N, k] = <M|V|Psi_N^(1)>_k, their
    sum `c`, `heff`, its `eigenvalues`, `dropped` (each class's dropped
    count summed over its solves, (class,)) and `refusals` (class, ket and
    reason: no positive metric eigenvalue, or `pc_intruder`'s rule over the
    ket's own beta)."""
    blk, n = state.blocks, len(state.ci)
    e = numpy.asarray(state.energies, dtype=float)
    h = numpy.diag(e)
    tuples = ref.pc_tuples(blk)
    everyone = tuple(range(n))
    groups = [((j,), (j,)) for j in everyone] if block else [(everyone, everyone)]
    couplings = numpy.zeros((n, n, ref.NCLASS))
    dropped = numpy.zeros(ref.NCLASS)
    denominators = numpy.full(n, numpy.inf)
    refusals = []
    for key in KEYS:
        k = ref.CLASSES_INDEX[key]
        x, h1, gap, pairing = tuples[key]
        for span, kets in groups:
            s = _stack(pairs, key, 0, span, span)
            d = len(s) // len(span)
            a = _stack(pairs, key, 2, span, span)
            a += s @ numpy.kron(h[numpy.ix_(span, span)], numpy.eye(d))
            solve = ref.pc_solve(s, a)
            if solve is None:
                refusals += [(key, j, "no positive eigenvalue") for j in kets]
                continue
            dropped[k] += solve["dropped"]
            omega, u = solve["lambda"], solve["u"]
            y = []
            for m in everyone:
                s_col = _stack(pairs, key, 0, span, (m,))
                s1_col = None if h1 is None else _stack(pairs, key, 1, span, (m,))
                y.append(ref.pc_y(x, h1, s_col, s1_col, u))
            for j in kets:
                lam = omega - e[j]
                den = (lam[None, :] + gap[:, None]).min(initial=numpy.inf)
                denominators[j] = min(denominators[j], float(den))
                reason = ref.pc_intruder(y[j], lam, gap, len(s))
                if reason is not None:
                    refusals.append((key, j, reason))
                for i in everyone:
                    couplings[i, j, k] = ref.pc_pair(y[i], y[j], lam, gap, pairing)
    sijrs = ref.CLASSES_INDEX["Sijrs"]
    norms = ref.class_norms(blk, rdms[0, 0], 1.0)["Sijrs"]
    delta = ref.class_hams(blk, rdms[0, 0])["Sijrs"][1]
    sijrs_energy = ref.coupling(norms, None, None, delta, False)
    couplings[:, :, sijrs] = sijrs_energy * numpy.eye(n)
    c = couplings.sum(axis=2)
    heff = h + 0.5 * (c + c.T)
    return {
        "couplings": couplings,
        "c": c,
        "heff": heff,
        "eigenvalues": numpy.linalg.eigvalsh(heff),
        "dropped": dropped,
        "denominators": denominators,
        "refusals": refusals,
    }


def metric_spectra(pairs: dict, n: int) -> dict:
    """Per class with an active index, the symmetrized metric's eigenvalues,
    descending: the union's over every root, (n d,), and each root's own
    S^(M,M), (n, d)."""
    out = {}
    for key in KEYS:
        s = _stack(pairs, key, 0, range(n), range(n))
        own = [pairs[m, m][key][0] for m in range(n)]
        out[key] = (
            numpy.linalg.eigvalsh(0.5 * (s + s.T))[::-1],
            numpy.array([numpy.linalg.eigvalsh(0.5 * (x + x.T))[::-1] for x in own]),
        )
    return out


def kept(sigma: numpy.ndarray) -> int:
    """The modes `pc_solve` keeps of a spectrum: above pc_cut(len) of its
    largest."""
    return int((sigma > ref.pc_cut(len(sigma)) * sigma.max()).sum())


# ----------------------------------------------------------- separability


def factored_integrals(atom: str) -> tuple:
    """A molecule's STO-3G RHF (this tree's basis JSON, angstrom) as MO
    integrals: h1, B (L, nmo, nmo) with (pq|rs) = sum_L B_Lpq B_Lrs to
    rounding, and the nuclear repulsion."""
    mol = gto.M(
        atom=atom,
        unit="Angstrom",
        basis=ref.pyscf_basis(ref.BASES["sto-3g"], {"H"}),
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff
    nmo = c.shape[1]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), nmo).reshape(nmo * nmo, -1)
    w, v = numpy.linalg.eigh(0.5 * (eri + eri.T))
    keep = w > FACTOR_CUT * w[-1]
    b = (v[:, keep] * numpy.sqrt(w[keep])).T.reshape(-1, nmo, nmo)
    return c.T @ mf.get_hcore() @ c, b, mol.energy_nuc()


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


def factored_state(name, h1, b, e0, ncore, ncas, nelecas, pick) -> ref.State:
    """A `State` from MO integrals h1 and the factor B: the dense CASCI's
    singlets, `pick(energies)` the roots kept (equal weights) each signed
    by its largest component, the
    state-averaged Fock's diagonal as the orbital energies (asserted
    canonical), and `committed_blocks`' entries from B."""
    nmo = len(h1)
    nocc = ncore + ncas
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, nmo)
    eri = numpy.einsum("Lpq,Lrs->pqrs", b, b)
    h1eff = (
        h1
        + 2.0 * numpy.einsum("pqii->pq", eri[:, :, c, c])
        - numpy.einsum("piiq->pq", eri[:, c, c, :])
    )
    ecore = e0 + float(numpy.trace(h1[c, c]) + numpy.trace(h1eff[c, c]))
    energies, vectors = singlets(h1eff[a, a], eri[a, a, a, a], ncas, nelecas, ecore)
    roots = pick(energies)
    # Each root signed by its largest component, so a rerun's pair RDMs agree.
    ci = [
        vectors[j] * numpy.sign(vectors[j].flat[numpy.abs(vectors[j]).argmax()])
        for j in roots
    ]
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
    h2e_v_sr = eri[v, a, a, a].transpose(0, 2, 1, 3)
    blocks = {
        "B_aa": b[:, a, a],
        "B_ca": b[:, c, a],
        "B_va": b[:, v, a],
        "B_cv": b[:, c, v],
        "h1e": h1eff[a, a],
        "h2e": eri[a, a, a, a].transpose(0, 2, 1, 3),
        "e_core": mo_energy[c],
        "e_virt": mo_energy[v],
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
    }
    casci = types.SimpleNamespace(ncore=ncore, ncas=ncas, nelecas=nelecas)
    full = {k: numpy.ascontiguousarray(x) for k, x in blocks.items()}
    return ref.State(
        name=name,
        record={},
        casci=casci,
        mo=numpy.eye(nmo),
        mo_energy=mo_energy,
        ci=ci,
        energies=energies[roots],
        weights=[1.0 / len(ci)] * len(ci),
        blocks=full | _external(full),
    )


def _external(blk: dict) -> dict:
    """The external four-index slabs (underscored), contracted from a block
    dictionary's B as `integral_blocks` contracts them."""
    aa, ca, va, cv = blk["B_aa"], blk["B_ca"], blk["B_va"], blk["B_cv"]
    ein = numpy.einsum
    out = {
        "_h2e_v_Sr": ein("Lva,Lbc->vabc", va, aa).transpose(0, 2, 1, 3),
        "_h2e_v_Si": ein("Lca,Lbd->acbd", ca, aa).transpose(0, 2, 1, 3),
        "_cvcv": ein("Liv,Ljw->ivjw", cv, cv),
        "_h2e_v_Sijr": ein("Lia,Ljv->iajv", ca, cv).transpose(3, 1, 2, 0),
        "_h2e_v_Srsi": ein("Lxa,Liy->xaiy", va, cv).transpose(3, 0, 2, 1),
        "_h2e_v_Srs": ein("Lxa,Lyb->xayb", va, va).transpose(0, 2, 1, 3),
        "_h2e_v_Sij": ein("Lia,Ljb->iajb", ca, ca).transpose(1, 3, 0, 2),
        "_h2e_v1_Sir": ein("Liv,Lab->viab", cv, aa).transpose(0, 2, 1, 3),
        "_h2e_v2_Sir": ein("Lva,Lcb->vacb", va, ca).transpose(0, 3, 1, 2),
    }
    return {k: numpy.ascontiguousarray(v) for k, v in out.items()}


def separable_case(fragment_a: str, fragment_b: str) -> tuple:
    """Fragment A's two lowest singlets, B's lowest, and the supersystem's
    two roots E_A,0 + E_B,0 and E_A,1 + E_B,0 (each the one singlet of the
    supersystem within 1e-9 of the sum), its orbitals inactive A, B;
    active A, A, B, B; virtual A, B. Three `State`s."""
    (ha, ba, ea), (hb, bb, eb) = (
        factored_integrals(fragment_a),
        factored_integrals(fragment_b),
    )
    a = factored_state("A", ha, ba, ea, 1, 2, (1, 1), lambda e: [0, 1])
    b = factored_state("B", hb, bb, eb, 1, 2, (1, 1), lambda e: [0])
    h1 = numpy.zeros((8, 8))
    factor = numpy.zeros((len(ba) + len(bb), 8, 8))
    h1[:4, :4], h1[4:, 4:] = ha, hb
    factor[: len(ba), :4, :4], factor[len(ba) :, 4:, 4:] = ba, bb
    perm = [0, 4, 1, 2, 5, 6, 3, 7]
    h1 = h1[numpy.ix_(perm, perm)]
    factor = factor[:, perm][:, :, perm]
    targets = a.energies + b.energies[0]

    def pick(energies):
        roots = []
        for t in targets:
            match = numpy.flatnonzero(numpy.abs(energies - t) < 1e-9)
            assert len(match) == 1, (t, energies)
            roots.append(int(match[0]))
        return roots

    ab = factored_state("separability", h1, factor, ea + eb, 2, 4, (2, 2), pick)
    return a, b, ab


# -------------------------------------------------------- the brute force


def _orthonormal(phi: numpy.ndarray) -> numpy.ndarray | None:
    """An orthonormal basis of phi's columns, the singular values squared
    at or below pc_cut(columns) of the largest dropped; None if phi is 0."""
    u, sigma, _ = numpy.linalg.svd(phi, full_matrices=False)
    if sigma[0] == 0.0:
        return None
    return u[:, (sigma / sigma[0]) ** 2 > ref.pc_cut(phi.shape[1])]


def brute_force(state: ref.State, space: dict) -> dict:
    """Every class's coupling matrix in the explicit union first-order space
    over `full_space`'s determinants: `couplings` (n, n, class), `heff` =
    diag(E) + (C + C^T) / 2 and `tuples`, the tuples solved."""
    n = len(state.ci)
    nmo, nelec, na, nb = space["nmo"], space["nelec"], space["na"], space["nb"]

    def dyall(x: numpy.ndarray) -> numpy.ndarray:
        y = fci.direct_spin1.contract_2e(
            space["h_dyall"], x.reshape(na, nb), nmo, nelec
        )
        return y.ravel()

    vec = numpy.stack([r.ravel() for r in space["roots"]])
    hv = numpy.stack([x.ravel() for x in space["hv"]])
    h = vec @ numpy.stack([dyall(r) for r in vec]).T
    ea, eb = ref.excitation_operators(nmo, nelec)

    def apply(pq, x):
        p, q = pq
        return ea[p, q] @ x + x @ eb[p, q].T

    operators = ref.pc_operators(state.casci.ncore, state.casci.ncas, nmo)
    inner = [{} for _ in range(n)]
    couplings = numpy.zeros((n, n, ref.NCLASS))
    tuples = 0
    for k, key in enumerate(ref.CLASSES):
        for _, ops, _ in operators[key]:
            functions = []
            for m in range(n):
                x = vec[m].reshape(na, nb)
                for _, pq in ops:
                    if pq not in inner[m]:
                        inner[m][pq] = apply(pq, x)
                functions += [apply(outer, inner[m][pq]).ravel() for outer, pq in ops]
            q = _orthonormal(numpy.stack(functions, axis=1))
            if q is None:
                continue
            b = q.T @ hv.T
            a = q.T @ numpy.stack([dyall(col) for col in q.T], axis=1)
            couplings[:, :, k] += b.T @ scipy.linalg.solve_sylvester(a, -h, -b)
            tuples += 1
    c = couplings.sum(axis=2)
    heff = numpy.diag(state.energies) + 0.5 * (c + c.T)
    return {"couplings": couplings, "heff": heff, "tuples": tuples}
