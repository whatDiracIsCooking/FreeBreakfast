#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/qd_nevpt2_uniform/: the uniform PC-QD-NEVPT2
of every `qd_nevpt2/` case, `qd_nevpt2.json`'s closed shells and
`qd_nevpt2_open_shell.json`'s doublets and triplets at their
(N_alpha, N_beta), the reference `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s
`the_uniform_heff_is_the_generators` holds
`fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_uniform` to.

Each case is `qd_nevpt2_uniform.effective_hamiltonian` over the case's
committed arrays alone, the inputs the device test reads: its pair RDMs,
roots and integral blocks, at h = diag(`casci_energies`).

Files, per case:

- `heff.npy`: H_eff, (n, n).
- `couplings.npy`: C[M, N, k], bra M, ket N, class k in `CLASSES`'
  order (the crate's `Class::ALL`).
- `dropped.npy`: each class's dropped count of the one union solve, (8,);
  0 for Sijrs.

And the properties `mrpt/gpu/tests/device/nevpt2_uniform_properties_device.rs`
holds the device to (`PROPERTIES`):

- `separability/`: two non-interacting H4 (`qd_nevpt2_uniform`'s
  `separable_case`), the supersystem's inputs and pair RDMs in a
  `qd_nevpt2/` case's layout and names; the manifest's `separability`
  carries fragment A's two uniform eigenvalues and B's single-state PC
  energy.
- The manifest's `ordering`, on `h8_sto3g_sa3_polished`: each root's
  state-specific and uniform C_NN, the roots whose uniform denominators
  are all positive (Eq. `order`'s premise), and per class the metric
  dimension d, the union's kept count and each root's.

And `qd_nevpt2_uniform.json`: the cases, files, bars, each case's
measured gate misses and the properties.

And `qd_nevpt2_uniform_nac/` (`PT2_DENSITY`), the uniform PT2 transition
density the uniform coupling's d^PT2 reads (`docs/nevpt2_gradient.md`,
"The coupling"), on the hydrogen cases (`DENSITY_CASES`), over the
case's state rebuilt by `qd_nevpt2_reference.build_state` and its full
determinant space:

- `<case>/pt2_density.npy`: [M, N, x, y] = <Psi^(1)_M|E_xy|N>, E_xy spin
  summed, every ordered pair with the diagonal, over all n_mo orbitals,
  (n, n, n_mo, n_mo) '<f8' in Fortran order: `qd_nevpt2_nac/brute_force/`'s
  layout. Psi^(1)_N is the union brute force's (`first_order`), every
  class summed; the roots are `qd_nevpt2/`'s committed ones, signed by
  `qd_nevpt2_nac/`'s phase rule.
- `qd_nevpt2_uniform_nac.json`: the cases, the file, bars and each case's
  measured gate misses.

Gates, before a case is written:

- The committed pair RDMs equal `transition_rdms` over the committed
  roots to `RDM_TOL`, so the K formed from the roots is of the RDMs.
- The block restriction reproduces the committed conventional couplings
  `pc_couplings` and `pc_heff2` to `BLOCK`.
- No class refuses.
- The supersystem's uniform eigenvalues, over its committed arrays,
  equal fragment A's plus B's to `SEPARABLE`.
- On the ordering case, each qualifying root's state-specific C_NN at or
  above its uniform one less `ORDER`; per class sigma_j(union) at or
  above max_M sigma_j(S_M) less `WEYL` of sigma_1(union), the union's
  kept count at least each root's, and the counts the solves' dropped
  ones.
- On the hydrogen and open-shell cases (`BRUTE_FORCE_CASES`, each with
  one or two virtuals), over the case's state
  rebuilt by `qd_nevpt2_reference.build_state`, its own transition RDMs
  and full determinant space: the RDM-level uniform couplings and H_eff
  equal the union brute force to `BRUTE_FORCE`.
- On the density cases: the rebuilt roots equal the committed ones to
  `CI_AGREEMENT`, which signs them alike, and the committed roots keep
  `qd_nevpt2_nac/`'s phase rule; <M|V|Psi^(1)_N> class by class equals
  the committed uniform `couplings` to `BRUTE_FORCE`; and every density
  element outside the (t, i), (a, t) and (a, i) blocks is exactly zero
  (Psi^(1)'s functions are built on their class's external pattern
  alone, so nothing leaks onto another).

Run from the repository root, on the host (about two minutes, the
H6 brute force's state and solve most of it):

    OMP_NUM_THREADS=7 uv run --frozen --group tools python \\
        tools/emit/qd_nevpt2_uniform_reference.py \\
        [--only <case, properties or pt2_density> --out <dir>]

`--only pt2_density` writes `qd_nevpt2_uniform_nac/` alone (about 40 s,
the H6 solve most of it), to `--out` if given.

A rerun agrees to rounding; never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy
import pyscf
import scipy.linalg
from pyscf import fci

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qd_nevpt2_uniform as uniform  # noqa: E402

ref = uniform.ref
QD = ref.DATA
OUT = QD.parent / "qd_nevpt2_uniform"
MANIFEST = "qd_nevpt2_uniform.json"
#: The PT2 transition density's `--only` name, directory and manifest.
PT2_DENSITY = "pt2_density"
NAC_OUT = QD.parent / "qd_nevpt2_uniform_nac"
NAC_MANIFEST = "qd_nevpt2_uniform_nac.json"
#: The cases the density is written on: `qd_nevpt2_nac/brute_force/`'s.
DENSITY_CASES = ("h6_631g_sa2", "h8_sto3g_sa3_polished", "h8_ring_sto3g_sa3_polished")
#: The rebuilt roots against the committed ones: a flipped root misses
#: by about twice its largest coefficient, so any bar far below 1 signs
#: them alike; this one also bounds the rebuild's drift (measured 1.1e-11
#: on the ring, under 1.1e-13 on the others).
CI_AGREEMENT = 1e-10
#: `qd_nevpt2_nac/`'s phase rule: the first coefficient within this of
#: the largest magnitude is positive.
PHASE = 1e-8
COMMAND = (
    "OMP_NUM_THREADS=7 uv run --frozen --group tools python "
    "tools/emit/qd_nevpt2_uniform_reference.py"
)
FILES = ("heff", "couplings", "dropped")
#: The committed conventional answers the block restriction reproduces.
PC_QD = ("pc_couplings", "pc_heff2")
#: The cases whose full determinant space the brute force can take.
BRUTE_FORCE_CASES = (
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
    "h2o_skew_cation_sto3g_sa3",
    "ch2_triplet_sto3g_sa3",
)
#: The block restriction against the committed `pc_qd`: the same
#: arithmetic, K formed as inner products in place of PySCF's einsums;
#: the generator's own PC bar.
BLOCK = ref.BRUTE_FORCE
#: The RDM-level solve against the union brute force: the prototype's
#: misses are 2e-14, the bar the generator's BRUTE_FORCE.
BRUTE_FORCE = ref.BRUTE_FORCE
#: The properties' `--only` name, its directory and its ordering case.
PROPERTIES = "properties"
SEPARABILITY = "separability"
ORDERING = "h8_sto3g_sa3_polished"
#: The non-interacting fragments, angstrom.
FRAGMENT_A = "H 0 0 0; H 0 0 0.9; H 0 0 2.1; H 0 0 3.0"
FRAGMENT_B = "H 0 0 0; H 0 0 0.8; H 0.3 0 2.0; H 0.3 0 2.85"
#: The supersystem against the fragments: the prototype's miss is 4e-15,
#: the bar the relative cut's, sigma_1 of the supersystem's metric
#: scaling where it falls.
SEPARABLE = 1e-10
#: The ordering's slack and the Weyl bound's, of sigma_1(union): rounding.
ORDER = 1e-12
WEYL = 1e-12


def qd_cases() -> dict:
    """`qd_nevpt2.json`'s then `qd_nevpt2_open_shell.json`'s cases by name,
    each with its (n_alpha, n_beta)."""
    out = {}
    for manifest in (ref.MANIFEST_FILE, ref.OPEN_FILE):
        for c in json.loads((QD / manifest).read_text())["cases"]:
            half = c["nelecas"] // 2
            out[c["name"]] = tuple(c.get("nelecas_alpha_beta", (half, half)))
    return out


def brute_force_gate(name: str) -> tuple[float, int]:
    """The RDM-level uniform solve against the union brute force over the
    rebuilt state; the largest miss and the tuples solved."""
    state = ref.build_state(name)
    rdms, _, _ = ref.transition_rdms(state)
    out = uniform.effective_hamiltonian(state, rdms, uniform.pair_blocks(state, rdms))
    brute = uniform.brute_force(state, ref.full_space(state))
    miss = float(
        max(
            numpy.abs(out["couplings"] - brute["couplings"]).max(),
            numpy.abs(out["heff"] - brute["heff"]).max(),
        )
    )
    assert miss < BRUTE_FORCE, f"{name}: uniform off the union brute force by {miss}"
    return miss, brute["tuples"]


def first_order(state: ref.State, space: dict) -> numpy.ndarray:
    """The uniform first-order functions Psi^(1)_N, (n, class, na nb): per
    class and tuple t, `qd_nevpt2_uniform.brute_force`'s span Q of the
    class's operators on every root and Sylvester solve X, Q X; each span
    built on the class's external pattern's determinants alone, where its
    functions lie exactly."""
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
    psi = numpy.zeros((n, ref.NCLASS, na * nb))
    for k, key in enumerate(ref.CLASSES):
        nh, npart = ref.KINDS[key]
        rows = ((space["holes"] == nh) & (space["parts"] == npart)).ravel()
        for _, ops, _ in operators[key]:
            functions = []
            for m in range(n):
                x = vec[m].reshape(na, nb)
                for _, pq in ops:
                    if pq not in inner[m]:
                        inner[m][pq] = apply(pq, x)
                functions += [apply(outer, inner[m][pq]).ravel() for outer, pq in ops]
            phi = numpy.stack(functions, axis=1)
            assert not phi[~rows].any(), f"{state.name} {key}: off its pattern"
            basis = uniform._orthonormal(phi[rows])
            if basis is None:
                continue
            q = numpy.zeros((na * nb, basis.shape[1]))
            q[rows] = basis
            b = q.T @ hv.T
            a = q.T @ numpy.stack([dyall(col) for col in q.T], axis=1)
            psi[:, k] += (q @ scipy.linalg.solve_sylvester(a, -h, -b)).T
    return psi


def phase_kept(ci: numpy.ndarray) -> bool:
    """`qd_nevpt2_nac/`'s phase rule on each root: its first coefficient
    within `PHASE` of its largest magnitude positive."""
    for root in ci.reshape(len(ci), -1):
        big = numpy.abs(root)
        if root[numpy.argmax(big >= big.max() - PHASE)] <= 0.0:
            return False
    return True


def density_case(name: str, out: pathlib.Path) -> dict:
    """One density case's gates and file; its manifest row."""
    start = time.perf_counter()
    state = ref.build_state(name)
    committed = numpy.load(QD / name / "ci.npy")
    ci_miss = float(numpy.abs(numpy.stack(state.ci) - committed).max())
    assert ci_miss < CI_AGREEMENT, f"{name}: rebuilt roots off by {ci_miss}"
    assert phase_kept(committed), f"{name}: committed roots off the phase rule"
    space = ref.full_space(state)
    psi = first_order(state, space)
    hv = numpy.stack([x.ravel() for x in space["hv"]])
    want = numpy.load(OUT / name / "couplings.npy")
    coupling_miss = float(numpy.abs(numpy.einsum("mz,nkz->mnk", hv, psi) - want).max())
    assert coupling_miss < BRUTE_FORCE, f"{name}: <M|V|Psi1_N> off C by {coupling_miss}"
    nmo, nelec = space["nmo"], space["nelec"]
    na, nb = space["na"], space["nb"]
    ea, eb = ref.excitation_operators(nmo, nelec)
    total = psi.sum(axis=1).reshape(-1, na, nb)
    n = len(state.ci)
    density = numpy.zeros((n, n, nmo, nmo))
    for j, ket in enumerate(space["roots"]):
        excited = numpy.einsum("xyac,cb->xyab", ea, ket) + numpy.einsum(
            "xybc,ac->xyab", eb, ket
        )
        density[:, j] = numpy.einsum("mab,xyab->mxy", total, excited)
    ncore, nocc = state.casci.ncore, state.casci.ncore + state.casci.ncas
    inside = numpy.zeros((nmo, nmo), dtype=bool)
    for x, y in ((slice(ncore, nocc), slice(ncore)), (slice(nocc, None), slice(nocc))):
        inside[x, y] = True  # (t, i); (a, t) and (a, i)
    off = float(numpy.abs(density[:, :, ~inside]).max())
    assert off == 0.0, f"{name}: the density off its blocks by {off}"
    to = out / name
    to.mkdir(parents=True, exist_ok=True)
    numpy.save(
        to / f"{PT2_DENSITY}.npy",
        numpy.asfortranarray(density, dtype="<f8"),
        allow_pickle=False,
    )
    largest = float(numpy.abs(density).max())
    seconds = time.perf_counter() - start
    print(
        f"{name}: rebuilt roots {ci_miss:.1e}, <M|V|Psi1_N> vs C {coupling_miss:.1e}, "
        f"largest element {largest:.2e}, off blocks {off}; {seconds:.1f} s",
        flush=True,
    )
    return {
        "name": name,
        "nroots": n,
        "ncore": ncore,
        "ncas": state.casci.ncas,
        "nmo": nmo,
        "largest": largest,
        "checks": {
            "ci_vs_committed": ci_miss,
            "coupling_vs_committed": coupling_miss,
            "off_blocks": off,
        },
    }


def pt2_density(out: pathlib.Path) -> None:
    """`qd_nevpt2_uniform_nac/` written, each case gated."""
    rows = [density_case(name, out) for name in DENSITY_CASES]
    doc = {
        "description": "The uniform PC-QD-NEVPT2's PT2 transition density "
        "<Psi1_M|E_xy|N> (one perturber space for every root), the union "
        "brute force's first-order functions over the full determinant space "
        "of each qd_nevpt2/ case's rebuilt state, its committed roots' phases: "
        "<case>/pt2_density.npy, (n, n, nmo, nmo) [M, N, x, y], Fortran order; "
        "tools/emit/qd_nevpt2_uniform_reference.py's docstring has the layout",
        "provenance": {
            "command": f"{COMMAND} --only {PT2_DENSITY}",
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
        },
        "files": [PT2_DENSITY],
        "tolerances": {
            "ci_vs_committed": CI_AGREEMENT,
            "phase": PHASE,
            "coupling_vs_committed": BRUTE_FORCE,
            "off_blocks": 0.0,
        },
        "cases": rows,
    }
    (out / NAC_MANIFEST).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out}")


def emit(name: str, nelecas: tuple[int, int], out: pathlib.Path) -> dict:
    """One case's gates and files; its manifest row."""
    start = time.perf_counter()
    state, rdms, rdm_miss = uniform.committed_case(QD / name, nelecas)
    pairs = uniform.pair_blocks(state, rdms)
    block = uniform.effective_hamiltonian(state, rdms, pairs, block=True)
    committed = {k: numpy.load(QD / name / f"{k}.npy") for k in PC_QD}
    block_miss = float(
        max(
            numpy.abs(block["couplings"] - committed["pc_couplings"]).max(),
            numpy.abs(block["c"] - committed["pc_heff2"]).max(),
        )
    )
    assert block_miss < BLOCK, f"{name}: block restriction off pc_qd by {block_miss}"
    got = uniform.effective_hamiltonian(state, rdms, pairs)
    assert not got["refusals"], f"{name}: refusals {got['refusals']}"
    brute = tuples = None
    if name in BRUTE_FORCE_CASES:
        brute, tuples = brute_force_gate(name)
    to = out / name
    to.mkdir(parents=True, exist_ok=True)
    for key in FILES:
        numpy.save(to / f"{key}.npy", numpy.ascontiguousarray(got[key], dtype=float))
    seconds = time.perf_counter() - start
    print(
        f"{name}: committed RDMs {rdm_miss:.1e}, block vs pc_qd {block_miss:.1e}, "
        f"union brute force {brute if brute is None else f'{brute:.1e}'}; "
        f"eigenvalues {got['eigenvalues']}; {seconds:.1f} s",
        flush=True,
    )
    return {
        "name": name,
        "nroots": len(state.ci),
        "eigenvalues": got["eigenvalues"].tolist(),
        "dropped": got["dropped"].astype(int).tolist(),
        "checks": {
            "committed_rdms": rdm_miss,
            "block_vs_pc_qd": block_miss,
            "union_brute_force": brute,
            "union_brute_force_tuples": tuples,
        },
    }


def separability(out: pathlib.Path) -> dict:
    """`separability/` written, its gate; the manifest's entry."""
    a, b, ab = uniform.separable_case(FRAGMENT_A, FRAGMENT_B)
    rdms, _, _ = ref.transition_rdms(ab)
    ref.write_case(out, ab, rdms, {}, {})
    state, rdms, rdm_miss = uniform.committed_case(out / SEPARABILITY, (2, 2))
    got = uniform.effective_hamiltonian(state, rdms, uniform.pair_blocks(state, rdms))
    fragments = []
    for s in (a, b):
        r, _, _ = ref.transition_rdms(s)
        fragments.append(uniform.effective_hamiltonian(s, r, uniform.pair_blocks(s, r)))
    refusals = got["refusals"] + fragments[0]["refusals"] + fragments[1]["refusals"]
    assert not refusals, f"separability: refusals {refusals}"
    want = fragments[0]["eigenvalues"] + fragments[1]["eigenvalues"][0]
    miss = float(numpy.abs(got["eigenvalues"] - want).max())
    assert miss < SEPARABLE, f"separability: supersystem off the fragments by {miss}"
    print(f"separability: {got['eigenvalues']} against {want}, {miss:.1e}")
    return {
        "fragment_a": fragments[0]["eigenvalues"].tolist(),
        "fragment_b": float(fragments[1]["eigenvalues"][0]),
        "eigenvalues": got["eigenvalues"].tolist(),
        "checks": {"committed_rdms": rdm_miss, "separability": miss},
    }


def ordering() -> dict:
    """The ordering case's gates; the manifest's entry."""
    state, rdms, _ = uniform.committed_case(QD / ORDERING, qd_cases()[ORDERING])
    n = len(state.ci)
    pairs = uniform.pair_blocks(state, rdms)
    uni = uniform.effective_hamiltonian(state, rdms, pairs)
    own = uniform.effective_hamiltonian(state, rdms, pairs, block=True)
    su, ss = numpy.diag(uni["c"]), numpy.diag(own["c"])
    qualifying = [j for j in range(n) if uni["denominators"][j] > 0.0]
    assert qualifying, f"{ORDERING}: no root has every denominator positive"
    order = float(min(ss[j] - su[j] for j in qualifying))
    assert order >= -ORDER, f"{ORDERING}: C_NN(state-specific) under uniform by {order}"
    classes, weyl = {}, numpy.inf
    for key, (union, roots) in uniform.metric_spectra(pairs, n).items():
        d = roots.shape[1]
        weyl = min(weyl, float(((union[:d] - roots.max(axis=0)) / union[0]).min()))
        k_union, k_roots = uniform.kept(union), [uniform.kept(r) for r in roots]
        k = ref.CLASSES_INDEX[key]
        assert n * d - k_union == uni["dropped"][k], f"{key}: union count"
        assert n * d - sum(k_roots) == own["dropped"][k], f"{key}: roots' counts"
        assert k_union >= max(k_roots), f"{key}: union keeps {k_union} < {k_roots}"
        classes[key] = {"dim": d, "kept_union": k_union, "kept_roots": k_roots}
    assert weyl >= -WEYL, f"{ORDERING}: the Weyl bound missed by {weyl}"
    print(f"{ORDERING}: C_NN state-specific {ss}, uniform {su}; {classes}")
    return {
        "case": ORDERING,
        "state_specific": ss.tolist(),
        "uniform": su.tolist(),
        "qualifying": qualifying,
        "denominators": uni["denominators"].tolist(),
        "classes": classes,
        "checks": {"ordering": order, "weyl": weyl},
    }


def tolerances() -> dict:
    return {
        "committed_rdms": ref.RDM_TOL,
        "block_vs_pc_qd": BLOCK,
        "union_brute_force": BRUTE_FORCE,
        "separability": SEPARABLE,
        "ordering": ORDER,
        "weyl": WEYL,
    }


def main() -> None:
    cases = qd_cases()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, help="directory")
    parser.add_argument("--only", choices=[*cases, PROPERTIES, PT2_DENSITY])
    args = parser.parse_args()
    if args.only == PT2_DENSITY:
        out = args.out or NAC_OUT
        out.mkdir(parents=True, exist_ok=True)
        pt2_density(out)
        return
    if args.only and (args.out is None or args.out.resolve() == OUT.resolve()):
        raise SystemExit("one case alone: pass --out, not the reference")
    nac_out = NAC_OUT if args.out is None else args.out / NAC_OUT.name
    args.out = args.out or OUT
    names = [args.only] if args.only else list(cases)
    rows = [emit(n, cases[n], args.out) for n in names if n != PROPERTIES]
    properties = None
    if args.only in (None, PROPERTIES):
        args.out.mkdir(parents=True, exist_ok=True)
        properties = {"separability": separability(args.out), "ordering": ordering()}
    doc = {
        "description": "The uniform PC-QD-NEVPT2 (one perturber space for every "
        "root) over each qd_nevpt2/ case's committed arrays at "
        "h = diag(casci_energies): <case>/{heff,couplings,dropped}.npy, "
        "tools/emit/qd_nevpt2_uniform_reference.py's docstring has the "
        "layouts; with each case's measured gate misses, and the "
        "separability and ordering properties (separability/ the "
        "supersystem's inputs). Hartree",
        "provenance": {
            "command": COMMAND,
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
        },
        "classes": list(ref.CLASSES),
        "files": list(FILES),
        "tolerances": tolerances(),
        "cases": rows,
        "properties": properties,
    }
    (args.out / MANIFEST).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out}")
    if args.only is None:
        nac_out.mkdir(parents=True, exist_ok=True)
        pt2_density(nac_out)


if __name__ == "__main__":
    main()
