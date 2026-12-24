"""The HEXS RASSCF (#5778): which of the 1s's orbital pairs are redundant,
whether the minimization holds a core hole, and the decision between
relaxing the 1s and holding it.

The energy is P H P's weighted lowest roots over `HexsFCI`, its orbital
gradient, CI-relaxed Hessian, route and guard `rasscf_reference`'s own
(`states.Case` hands them the HEXS solver). Two routes, each from the
ground partner's orbitals:

- `relaxed`: every pair of `docs/rasscf.md`'s, the 1s's among them;
- `held`: the 1s's pairs dropped (`states.Case.held`), the 1s staying the
  ground partner's; a route that ends on a saddle goes on with `descent`.

Each runs state-specific on the lowest HEXS root (`ss`) and over the four
at equal weights (`sa4`). A relaxed route asks two more questions of the
energy, so that a driver's failure is not read as a missing minimum:

- `descent`: a trust-region Newton on the CI-relaxed Hessian, every step
  downhill and over negative modes too, from the same start;
- `stationary`: plain Newton over every pair from the held minimum, to the
  nearest stationary point whatever its index.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.rasscf \\
        [--only <molecule>] [--rebuild]

It writes one `results/rasscf/<molecule>_<route>_<weighting>.json` as each
route lands, `<molecule>_pairs.json` for the gradient's check and the
redundant pairs, skips those already there (none with `--rebuild`), and
caches the held minima as `states.py`'s `_ss` and `_sa4`.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy

from hexs import states

rasscf = states.rasscf
RESULTS = states.HERE / "results" / "rasscf"
ROUTES = ("held", "relaxed")
WEIGHTINGS = {"ss": 1, "sa4": 4}
# The seeded points of the gradient's check: the seed of each weighting and
# the rotation's norm.
SEEDS = {"ss": 1, "sa4": 2}
ROTATION = 0.1
# The trust region: its first and largest radius (the norm of kappa over the
# pairs), its steps, and ||g|| to stop at, a decade under the guard's bar.
RADIUS = 0.3
MOST_RADIUS = 0.6
DESCENT_STEPS = 60
CONVERGED = 1e-9
# Energies closer than this do not order two steps.
ENERGY_NOISE = 1e-10
STATIONARY_STEPS = 12


def cell(molecule: str, route: str, weighting: str) -> str:
    return f"{molecule}_{route}_{weighting}"


def seeded(case, mo, seed: int, t: float):
    """The orbitals `mo` rotated by t along a seeded unit direction over
    every pair (`rasscf_reference.perturbed_start`'s, from `mo`)."""
    mc = case.casscf()
    u = numpy.random.default_rng(seed).uniform(-1.0, 1.0, int(case.mask.sum()))
    return rasscf.rotated(mc, mo, t * u / numpy.linalg.norm(u))


def gradient_difference(case, mo) -> tuple[float, numpy.ndarray]:
    """The orbital gradient against the central difference, at
    `check_differences`'s step, of the energy with the CI re-solved at each
    point: the largest miss over the case's pairs, and the gradient."""
    mc = case.casscf()
    g = rasscf.relaxed_gradient(case, mc, mo)
    worst = 0.0
    for i in range(g.size):
        x = numpy.zeros(g.size)
        x[i] = rasscf.STEP
        plus, minus = (
            rasscf.relaxed_rdms(case, rasscf.rotated(mc, mo, s * x))[0] for s in (1, -1)
        )
        worst = max(worst, abs((plus - minus) / (2 * rasscf.STEP) - g[i]))
    return worst, g


def blocks(case, mo) -> dict:
    """|g_pq| at `mo`'s CI roots by the two spaces p and q are in: the
    largest and the smallest of each block. The pairs inside one space are
    the redundant ones; the 1s's are the blocks naming `1s`."""
    mc = case.casscf()
    _, rdm1, rdm2 = rasscf.relaxed_rdms(case, mo)
    g = numpy.abs(rasscf.fock_gradient_matrix(case, mc, mo, rdm1, rdm2))
    nc, nocc, n = case.ncore, case.ncore + case.ncas, mo.shape[1]
    spaces = {
        "core": range(nc),
        "1s": [nc],
        "ras2": range(nc + 1, nocc),
        "virtual": range(nocc, n),
    }
    names, out = list(spaces), {}
    for i, a in enumerate(names):
        for b in names[i:]:
            values = [g[p, q] for q in spaces[a] for p in spaces[b] if p > q]
            if values:
                out[f"{a}-{b}"] = [float(max(values)), float(min(values))]
    return out


def seeded_point(ground, molecule: str, weighting: str) -> dict:
    """`gradient_difference` and `blocks` at a seeded rotation of the
    ground partner's orbitals, over every pair."""
    seed = SEEDS[weighting]
    case = ground.at(1, 1, WEIGHTINGS[weighting])
    mo = seeded(case, states.load(f"{molecule}_ground")["mo"], seed, ROTATION)
    miss, g = gradient_difference(case, mo)
    return {
        "seed": seed,
        "rotation": ROTATION,
        "pairs": int(g.size),
        "gradient_norm": float(numpy.linalg.norm(g)),
        "gradient_miss": float(miss),
        "blocks": blocks(case, mo),
    }


def where_is_the_1s(case, mo, one_s) -> dict:
    """The weight of the ground partner's 1s in each space of `mo`."""
    s = case.mf.get_ovlp()
    w = (mo.T @ s @ one_s) ** 2
    nc, nocc = case.ncore, case.ncore + case.ncas
    parts = {"core": w[:nc], "ras1": w[nc : nc + 1], "ras2": w[nc + 1 : nocc]}
    return {k: float(v.sum()) for k, v in (parts | {"virtual": w[nocc:]}).items()}


def point(case, mo, one_s, g=None, relaxed=None) -> dict:
    """The numbers of one point over the case's own pairs."""
    mc = case.casscf()
    if g is None:
        g = rasscf.relaxed_gradient(case, mc, mo)
        relaxed = rasscf.relaxed_hessian(case, mc, mo)
    w, v = numpy.linalg.eigh(0.5 * (relaxed + relaxed.T))
    pairs = numpy.argwhere(case.mask)
    lead = [
        [int(pairs[i][0]), int(pairs[i][1]), float(v[i, 0])]
        for i in numpy.argsort(-numpy.abs(v[:, 0]))[:3]
    ]
    n = len(case.weights)
    energies, _ = rasscf.roots_at(case, mo, n + 1)
    norm, least = float(numpy.linalg.norm(g)), float(w[0])
    character = states.one_s(case, mo)
    stationary = bool(norm < rasscf.MINIMUM_GRAD)
    intact = character["one_s_is_first_s"] and character["one_s_coefficient"] > 0.99
    return {
        "energy": float(numpy.dot(case.weights, energies[:n])),
        "roots": energies[:n],
        "gap_to_next_root": energies[n] - energies[n - 1],
        "gradient_norm": norm,
        "stationary": stationary,
        "least_eigenvalue": least,
        "negative_eigenvalues": int((w < -rasscf.LEAST_EIGENVALUE).sum()),
        "minimum": bool(stationary and least > rasscf.LEAST_EIGENVALUE),
        "least_mode_pairs": lead,
        **character,
        "one_s_intact": bool(intact),
        "ground_1s_weight": where_is_the_1s(case, mo, one_s),
    }


def run_route(case, start) -> tuple:
    """`rasscf_reference.route` from `start`: the orbitals, g, the relaxed
    Hessian, and what the drivers did (PySCF's macro iterations, its own
    verdict and the energy at each; the Newton steps after it)."""
    energies, verdict, plain = {}, [False], case.casscf

    def watch(env):
        energies[env["imacro"]] = float(env["e_tot"])
        verdict[0] = bool(env["conv"])

    def casscf():
        mc = plain()
        mc.callback = watch
        return mc

    case.casscf = casscf
    try:
        mo, g, relaxed, steps = rasscf.route(case, start)
    finally:
        del case.casscf
    return (
        mo,
        g,
        relaxed,
        {
            "macro_iterations": len(energies),
            "mc1step_converged": verdict[0],
            "newton_steps": steps,
            "macro_energies": list(energies.values()),
        },
    )


def trust_step(w, slope, radius: float) -> numpy.ndarray:
    """The minimizer of slope.x + x.w.x / 2 within `radius`, in the
    Hessian's eigenbasis. Where the slope along the least mode is lost to
    symmetry it is given a small one, so a symmetric saddle is left."""
    slope = slope.copy()
    if w[0] < 0 and abs(slope[0]) < 1e-6:
        slope[0] = 1e-6
    if w[0] > 0:
        x = -slope / w
        if numpy.linalg.norm(x) <= radius:
            return x
    low = max(0.0, -w[0])
    high = low + numpy.linalg.norm(slope) / radius + 1.0
    for _ in range(200):
        shift = 0.5 * (low + high)
        if numpy.linalg.norm(slope / (w + shift)) > radius:
            low = shift
        else:
            high = shift
    return -slope / (w + high)


def descend(case, mo) -> tuple:
    """Trust-region Newton on the CI-relaxed Hessian: every accepted step
    lowers the energy. The orbitals, g, the Hessian and the energies."""
    mc, radius = case.casscf(), RADIUS
    energy = rasscf.relaxed_rdms(case, mo)[0]
    history = [energy]
    for step in range(DESCENT_STEPS + 1):
        g = rasscf.relaxed_gradient(case, mc, mo)
        relaxed = rasscf.relaxed_hessian(case, mc, mo)
        w, v = numpy.linalg.eigh(0.5 * (relaxed + relaxed.T))
        done = numpy.linalg.norm(g) < CONVERGED and w[0] > 0
        print(
            f"    descent {step}: E {energy:.8f}, ||g|| {numpy.linalg.norm(g):.1e}, "
            f"least {w[0]:.3g}, |C(1s)| "
            f"{states.one_s(case, mo)['one_s_coefficient']:.3f}",
            flush=True,
        )
        if done or step == DESCENT_STEPS:
            break
        slope = v.T @ g
        for _ in range(12):
            x = trust_step(w, slope, radius)
            tried = rasscf.rotated(mc, mo, v @ x)
            got = rasscf.relaxed_rdms(case, tried)[0]
            model = slope @ x + 0.5 * x @ (w * x)
            ratio = (got - energy) / model if model < 0 else -1.0
            if got <= energy + ENERGY_NOISE:
                break
            radius = 0.25 * numpy.linalg.norm(x)
        else:
            break
        if ratio > 0.75 and numpy.linalg.norm(x) > 0.9 * radius:
            radius = min(2 * radius, MOST_RADIUS)
        elif ratio < 0.25 and abs(model) > ENERGY_NOISE:
            radius = 0.5 * numpy.linalg.norm(x)
        mo, energy = tried, got
        history.append(energy)
    return mo, g, relaxed, history


def minimize(case, start) -> tuple:
    """`run_route`, then `descend` from its end where that is a saddle: a
    molecule with a symmetry keeps it through `mc1step`, whose gradient
    never leaves the symmetric orbitals. The orbitals, g, the Hessian, what
    the drivers did, and the saddle's (mo, g, Hessian) or None."""
    mo, g, relaxed, did = run_route(case, start)
    least = numpy.linalg.eigvalsh(0.5 * (relaxed + relaxed.T))[0]
    did["descent_steps"] = 0
    if least > rasscf.LEAST_EIGENVALUE:
        return mo, g, relaxed, did, None
    saddle = mo, g, relaxed
    mo, g, relaxed, history = descend(case, mo)
    did["descent_steps"] = len(history) - 1
    return mo, g, relaxed, did, saddle


def to_stationary(case, mo) -> tuple:
    """Newton over every pair from `mo`, whatever the Hessian's signs."""
    mc = case.casscf()
    for step in range(STATIONARY_STEPS + 1):
        g = rasscf.relaxed_gradient(case, mc, mo)
        relaxed = rasscf.relaxed_hessian(case, mc, mo)
        if numpy.linalg.norm(g) < CONVERGED or step == STATIONARY_STEPS:
            break
        mo = rasscf.rotated(mc, mo, -numpy.linalg.solve(0.5 * (relaxed + relaxed.T), g))
    return mo, g, relaxed, step


def record(name: str, row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(row, indent=1) + "\n")


def brief(name: str, row: dict) -> str:
    return (
        f"{name}: E {row['energy']:.8f}, ||g|| {row['gradient_norm']:.1e}, least "
        f"eigenvalue {row['least_eigenvalue']:.4g} ({row['negative_eigenvalues']} "
        f"negative), |C(1s)| {row['one_s_coefficient']:.5f}, the 1s in "
        + ", ".join(f"{k} {v:.4f}" for k, v in row["ground_1s_weight"].items())
    )


def run(ground, molecule: str, route: str, weighting: str) -> dict:
    """One route's row; a held one also caches its state."""
    name = cell(molecule, route, weighting)
    partner = states.load(f"{molecule}_ground")
    start, one_s = partner["mo"], partner["mo"][:, ground.ncore]
    case = ground.at(1, 1, WEIGHTINGS[weighting])
    if route == "held":
        case = case.held()
    began = time.perf_counter()
    saddle = None
    if route == "held":
        mo, g, relaxed, did, saddle = minimize(case, start)
    else:
        mo, g, relaxed, did = run_route(case, start)
    row = {
        "case": name,
        "route": route,
        "weights": case.weights,
        "pairs": int(case.mask.sum()),
        "ground_energy": partner["energies"][0],
        "macro_cap": rasscf.ROUTE_CYCLES,
        **{k: v for k, v in did.items() if k != "macro_energies"},
        **point(case, mo, one_s, g, relaxed),
        "macro_energies": did["macro_energies"],
        "seconds": time.perf_counter() - began,
    }
    if saddle:
        row["route_end"] = point(case, saddle[0], one_s, *saddle[1:])
    record(name, row)
    print(brief(name, row), f"{did['macro_iterations']} macros", flush=True)
    if route == "held":
        if row["minimum"]:
            suffix = f"_{weighting}"
            state = states.excited_minimum(ground, case, mo, g, relaxed, did)
            states.save(f"{molecule}{suffix}", state)
    return row


def ask(ground, molecule: str, weighting: str, row: dict) -> None:
    """`descent` and `stationary` of a relaxed route, whichever its row
    does not have."""
    name = cell(molecule, "relaxed", weighting)
    start = states.load(f"{molecule}_ground")["mo"]
    one_s = start[:, ground.ncore]
    case = ground.at(1, 1, WEIGHTINGS[weighting])
    if "descent" not in row:
        began = time.perf_counter()
        mo, g, relaxed, history = descend(case, start)
        row["descent"] = point(case, mo, one_s, g, relaxed) | {
            "steps": len(history) - 1,
            "energies": history,
            "seconds": time.perf_counter() - began,
        }
        record(name, row)
    print(brief(f"{name} descent", row["descent"]), flush=True)
    if "stationary_point" not in row:
        held = states.load(f"{molecule}_{weighting}")["mo"]
        began = time.perf_counter()
        mo, g, relaxed, steps = to_stationary(case, held)
        row["stationary_point"] = point(case, mo, one_s, g, relaxed) | {
            "newton_steps": steps,
            "seconds": time.perf_counter() - began,
        }
        record(name, row)
    print(brief(f"{name} stationary", row["stationary_point"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.MOLECULES)
    parser.add_argument("--rebuild", action="store_true", help="run every route")
    args = parser.parse_args()
    for molecule in [args.only] if args.only else states.MOLECULES:
        ground = states.case_of(molecule)
        file = RESULTS / f"{molecule}_pairs.json"
        if args.rebuild or not file.exists():
            points = {w: seeded_point(ground, molecule, w) for w in WEIGHTINGS}
            record(f"{molecule}_pairs", points)
        for route in ROUTES:
            for weighting in WEIGHTINGS:
                name = cell(molecule, route, weighting)
                file = RESULTS / f"{name}.json"
                if args.rebuild or not file.exists():
                    row = run(ground, molecule, route, weighting)
                else:
                    row = json.loads(file.read_text())
                    print(brief(name, row), flush=True)
                if route == "relaxed":
                    ask(ground, molecule, weighting, row)


if __name__ == "__main__":
    main()
