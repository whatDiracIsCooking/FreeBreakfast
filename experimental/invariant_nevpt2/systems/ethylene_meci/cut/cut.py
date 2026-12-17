#!/usr/bin/env python3
"""#4353: root 1's Sir metric near PC's cut on ethylene's CAS(4,4) loop.

At the 0.02 Angstrom loop's points 03, 04, 16 and 17 (`../cas44/geoms/`),
this builds the SA3-CASSCF(4,4)/cc-pVDZ state with cc-pVDZ-JKFIT through
`tools/emit/qd_nevpt2_reference.py`'s own `build_state` (imported by path,
as `../../../states.py` does), and prints, for each root's Sir class:

- the metric's spectrum near the cut, sigma / sigma_1;
- for every mode within `NEAR` decades of the cut: its lambda, beta^2 =
  sum_t y_tk^2, its smallest |lambda + Delta_t|, and its share of the
  root's Sir C_JJ, -sum_t y_tk^2 / (lambda_k + Delta_t);
- the root's CI residual ||(H - E) c|| in the CASCI the generator solves;
- C_JJ (Sir and the whole diagonal) at the generator's PC_TAU of 1e-13,
  1e-12, 1e-11 and 1e-10;
- each kept near mode's step: the root's Sir C_JJ with the cut moved from
  just under the mode to just over it.

Run from the repository root, on the host:

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/systems/ethylene_meci/cut/cut.py [labels...]

Labels default to loop0.02_03 loop0.02_04 loop0.02_16 loop0.02_17; any
`../cas44/geoms/<label>.xyz` works. It writes `cut.json` beside it. With
`--tree RUNS`, the state is instead the tree's own SA-CASSCF at each point,
`RUNS/<label>.energy/casscf_orbitals.npy` from a `free-breakfast` run of
`../cas44/runs/<label>.energy.toml`, and it writes `cut_tree.json`.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import time

import numpy

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
GENERATOR = ROOT / "tools" / "emit" / "qd_nevpt2_reference.py"
GEOMS = HERE.parent / "cas44" / "geoms"
ANGSTROM = 1.0 / 0.52917721092
TAUS = (1e-13, 1e-12, 1e-11, 1e-10)
NEAR = 6  # decades over the cut whose modes are printed


def generator():
    name = "qd_nevpt2_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, GENERATOR)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


ref = generator()


# The twisted, pyramidalized geometries' RHF stalls at |g| ~ 3e-10, over
# the generator's 1e-11 (DIIS and Newton alike). It only seeds the
# SA-CASSCF, which `polished` takes to |g| < 1e-10 itself, so a start at
# |g| < 1e-8 is taken as converged.
class _SeedRHF(ref.scf.hf.RHF):
    def kernel(self, *args, **kwargs):
        energy = super().kernel(*args, **kwargs)
        g = self.get_grad(self.mo_coeff, self.mo_occ)
        if not self.converged and float(numpy.linalg.norm(g)) < 1e-8:
            self.converged = True
        return energy


ref.scf.RHF = _SeedRHF


def atoms(label: str) -> list:
    lines = (GEOMS / f"{label}.xyz").read_text().splitlines()[2:]
    out = []
    for line in lines:
        if line.strip():
            s, *xyz = line.split()
            out.append((s, tuple(float(v) * ANGSTROM for v in xyz)))
    return out


def tree_state(label: str, out: pathlib.Path):
    """The tree's own SA-CASSCF at `label`: its `casscf_orbitals.npy` from
    the run's output directory `out`, carried into PySCF's AO order and
    normalization, then the generator's `sa_canonical` (a DFCASCI over
    them, its roots exact eigenstates) and `integral_blocks`."""
    sys.path.insert(0, str(GENERATOR.parent))
    import dw_qd_nevpt2_derivative_reference as derivative
    from casscf_reference import molecule_reference, tree_rows

    name = f"ethylene_tree_{label}"
    case = {
        "atoms": atoms(label),
        "basis": "cc-pvdz",
        "cas": (4, 4),
        "weights": ref.THIRD,
    }
    ref.CASES[name] = case
    mol = ref.molecule(case)
    symbols = {symbol for symbol, _ in case["atoms"]}
    shells = ref.pyscf_basis(ref.BASES["cc-pvdz"], symbols)
    order = tree_rows(mol, case["atoms"], shells)
    norms_of = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for symbol, _ in case["atoms"] for d in norms_of(shells[symbol])]
    )
    mo = derivative.pyscf_orbitals(
        numpy.load(out / "casscf_orbitals.npy"), order, norms
    )
    energies = json.loads((out / "casscf.json").read_text())["energies"]
    auxbasis, _ = ref.aux_basis(case, mol)
    casci, roots, _ = ref.sa_canonical(
        name, mol, auxbasis, mo, energies, ref.THIRD, (4, 4)
    )
    blocks = ref.integral_blocks(name, casci, casci.mo_coeff, casci.mo_energy)
    record = {
        "casscf_energies": [float(e) for e in energies],
        "casscf_gradient_norm": None,
    }
    return ref.State(
        name=name,
        record=record,
        casci=casci,
        mo=casci.mo_coeff,
        mo_energy=casci.mo_energy,
        ci=list(casci.ci),
        energies=numpy.asarray(roots),
        weights=ref.THIRD,
        blocks=blocks,
    )


def ci_residuals(state) -> list[float]:
    """||(H - E_r) c_r|| of each root in the generator's CASCI."""
    casci = state.casci
    h1, e_core = casci.get_h1eff()
    h2 = casci.get_h2eff()
    out = []
    for c, e in zip(state.ci, state.energies, strict=True):
        hc = casci.fcisolver.contract_2e(
            casci.fcisolver.absorb_h1e(h1, h2, casci.ncas, casci.nelecas, 0.5),
            c,
            casci.ncas,
            casci.nelecas,
        )
        out.append(float(numpy.linalg.norm(hc + (e_core - e) * c)))
    return out


def modes(state, rdms, j: int, key: str = "Sir") -> dict:
    """Root j's class `key`: the spectrum near the cut and each near mode's
    lambda, beta^2, least |lambda + Delta| and share of C_jj."""
    tuples = ref.pc_tuples(state.blocks)
    x, h1, gap, pairing = tuples[key]
    s, s1 = ref.pc_metrics(state.blocks, rdms[j, j], 1.0)[key]
    k = ref.pc_dyall(state.blocks, rdms[j, j])[key]
    s = 0.5 * (s + s.T)
    k = 0.5 * (k + k.T)
    sigma, v = numpy.linalg.eigh(s)
    rel = sigma / sigma[-1]
    cut = ref.pc_cut(len(sigma))
    near = [i for i in range(len(sigma)) if abs(rel[i]) < cut * 10**NEAR]
    # Each near mode kept alone beside every mode over it: its own lambda
    # and y over the kept span that keeps it (the span at a cut just under it).
    out = {"cut": cut, "spectrum_near": [float(r) for r in rel[near]], "modes": []}
    for i in near:
        if rel[i] <= 0.0:
            continue
        xk = v[:, i:] / numpy.sqrt(sigma[i:])
        lam, w = numpy.linalg.eigh(xk.T @ k @ xk)
        u = xk @ w
        y = ref.pc_y(x, h1, s, s1, u)
        den = lam[None, :] + gap[:, None]
        # The mode of the kept span most of the metric mode i: its column.
        weight = numpy.abs(w[0, :]) ** 2  # w's row 0 is metric mode i
        m = int(numpy.argmax(weight))
        share = -float((y[:, m] ** 2 / den[:, m]).sum()) * (
            pairing if isinstance(pairing, float) else 1.0
        )
        out["modes"].append(
            {
                "sigma_rel": float(rel[i]),
                "kept_at_cut": bool(rel[i] > cut),
                "overlap_with_metric_mode": float(weight[m]),
                "lambda": float(lam[m]),
                "beta2": float((y[:, m] ** 2).sum()),
                # y's two parts: b = S x (two-body) + S1 h1 (one-body).
                "beta2_two_body": float(((x @ (s.T @ u))[:, m] ** 2).sum()),
                "beta2_one_body": float(
                    0.0 if s1 is None else ((h1 @ (s1.T @ u))[:, m] ** 2).sum()
                ),
                "least_denominator": float(numpy.abs(den[:, m]).min()),
                "share_of_c": share,
            }
        )
    return out


def point(label: str, tree: pathlib.Path | None = None) -> dict:
    start = time.perf_counter()
    if tree is None:
        name = f"ethylene_{label}"
        ref.CASES[name] = {
            "atoms": atoms(label),
            "basis": "cc-pvdz",
            "cas": (4, 4),
            "weights": ref.THIRD,
        }
        state = ref.build_state(name)
    else:
        state = tree_state(label, tree)
    built = time.perf_counter() - start
    rdms, _, _ = ref.transition_rdms(state)
    sc, _ = ref.sc_qd(state, rdms)
    found = {
        "label": label,
        "seconds_build": built,
        "casscf_energies": [float(e) for e in state.record["casscf_energies"]],
        "casscf_gradient_norm": state.record["casscf_gradient_norm"],
        "ci_residuals": ci_residuals(state),
        "taus": {},
        "modes": {j: modes(state, rdms, j) for j in range(len(state.ci))},
    }
    saved = ref.PC_TAU
    sir = ref.CLASSES_INDEX["Sir"]
    try:
        # Each kept near mode's step: root j's Sir C_jj with the cut just
        # under it, less with the cut just over it (the mode dropped).
        for j, m in found["modes"].items():
            for mode in m["modes"]:
                if not mode["kept_at_cut"]:
                    continue
                c = []
                for at in (0.5 * mode["sigma_rel"], 2.0 * mode["sigma_rel"]):
                    ref.PC_TAU = at
                    pc, _ = ref.pc_qd(state, rdms, sc)
                    c.append(float(pc["pc_couplings"][j, j, sir]))
                mode["step_when_dropped"] = c[1] - c[0]
        for tau in TAUS:
            ref.PC_TAU = tau
            pc, info = ref.pc_qd(state, rdms, sc)
            found["taus"][f"{tau:.0e}"] = {
                "c_diag": [float(pc["pc_couplings"][j, j].sum()) for j in range(3)],
                "c_sir": [float(pc["pc_couplings"][j, j, sir]) for j in range(3)],
                "sir_dropped": [int(pc["pc_dropped"][j, sir]) for j in range(3)],
                "refusals": info["refusals"],
            }
    finally:
        ref.PC_TAU = saved
    return found


def main() -> None:
    args = sys.argv[1:]
    tree = None
    if args and args[0] == "--tree":
        tree, args = pathlib.Path(args[1]), args[2:]
    labels = args or [f"loop0.02_{k:02d}" for k in (3, 4, 16, 17)]
    out = HERE / ("cut.json" if tree is None else "cut_tree.json")
    found = json.loads(out.read_text()) if out.exists() else {}
    for label in labels:
        where = None if tree is None else tree / f"{label}.energy"
        found[label] = point(label, where)
        p = found[label]
        print(label, f"built in {p['seconds_build']:.0f} s", flush=True)
        print("  CI residuals", [f"{r:.1e}" for r in p["ci_residuals"]])
        for tau, t in p["taus"].items():
            print(
                f"  PC_TAU {tau}: Sir dropped {t['sir_dropped']}, C_jj",
                [f"{c:.10f}" for c in t["c_diag"]],
                "Sir",
                [f"{c:.3e}" for c in t["c_sir"]],
            )
        for j, m in p["modes"].items():
            print(
                f"  root {j} Sir cut {m['cut']:.2e}: near spectrum",
                [f"{r:.2e}" for r in m["spectrum_near"]],
            )
            for mode in m["modes"]:
                print(
                    "    ",
                    {
                        k: (f"{v:.3e}" if isinstance(v, float) else v)
                        for k, v in mode.items()
                    },
                )
        out.write_text(json.dumps(found, indent=1) + "\n")


if __name__ == "__main__":
    main()
