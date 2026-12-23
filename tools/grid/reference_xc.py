#!/usr/bin/env python3
"""Write fb-grid's pointwise XC goldens (experimental/grid/tests/data/xc*).

Every file is libxc's unpolarised evaluation, through PySCF's
`pyscf.dft.libxc.eval_xc` at `deriv=1`, of one of the functionals the
hand-written Rust ones are held to: Slater exchange (`LDA_X`), VWN5
(`LDA_C_VWN`), PW92 (`LDA_C_PW`), PBE exchange (`GGA_X_PBE`), PBE correlation
(`GGA_C_PBE`), Becke 88 exchange (`GGA_X_B88`), Lee-Yang-Parr correlation
(`GGA_C_LYP`) and VWN's RPA fit (`LDA_C_VWN_RPA`), each evaluated alone and
passed by its libxc name, never a PySCF alias; and of B3LYP's semilocal part,
spelled as the sum of its components and checked here to be
`HYB_GGA_XC_B3LYP`'s. Each is on a fixed ladder of densities rho, log-spaced
from 1e-8 to 1e3, and, for the GGAs, at each rho a ladder of reduced
gradients s from 0 to 10, where

    s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3)),   sigma = |grad rho|^2,

and stored as `e = rho eps_xc`, `vrho = de/drho` and, for the GGAs,
`vsigma = de/dsigma`: libxc's unpolarised conventions.

libxc skips a point whose rho is below the functional's density threshold,
writing zeros (an exchange functional compares rho / 2, a spin channel's
density, so its zeros reach twice the threshold), and clamps sigma from
below at the square of its sigma threshold. Both thresholds are read from
the initialised functional (`thresholds`) and recorded in the header; a
ladder row not past twice the density threshold is left out, never written
as zeros. experimental/grid/tests/data/README.md
documents every file's layout.

    uv run --group tools python tools/grid/reference_xc.py          # write
    uv run --group tools python tools/grid/reference_xc.py --check  # compare

`--check` writes into a temporary directory and compares every `xc*` file
with the committed one at 1e-12 relative; it exits 1 on a difference or a
missing or extra `xc*` file. The files are never hand-edited.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys
import tempfile

import numpy as np
import pyscf
from pyscf.dft import libxc

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "experimental" / "grid" / "tests" / "data"
PREFIX = "xc"

# The functionals, by libxc name, and each one's family.
FUNCTIONALS = [
    ("LDA_X", "lda"),
    ("LDA_C_VWN", "lda"),
    ("LDA_C_PW", "lda"),
    ("GGA_X_PBE", "gga"),
    ("GGA_C_PBE", "gga"),
    ("GGA_X_B88", "gga"),
    ("GGA_C_LYP", "gga"),
    ("LDA_C_VWN_RPA", "lda"),
]

# B3LYP's semilocal part, and libxc's own functional for it: the 0.2 of exact
# exchange is no pointwise value, and `eval_xc` leaves it out of the latter.
B3LYP = [
    (0.08, "LDA_X"),
    (0.72, "GGA_X_B88"),
    (0.19, "LDA_C_VWN_RPA"),
    (0.81, "GGA_C_LYP"),
]
B3LYP_LIBXC = "HYB_GGA_XC_B3LYP"

# rho from 1e-8 to 1e3, four points a decade; s from 0 to 10 by 0.5.
RHO_LADDER = np.logspace(-8.0, 3.0, 45)
S_LADDER = np.linspace(0.0, 10.0, 21)

# A ladder row is kept when rho > CUT_FACTOR x the density threshold: past
# both libxc's cut on rho (correlation) and on rho / 2 (exchange).
CUT_FACTOR = 2.0

# The comparison bar of --check (relative), and the JSON keys it skips.
CHECK_RTOL = 1e-12
UNCOMPARED = {"pyscf_version", "libxc_version"}

# Distinct sentinels the threshold probe sets, to find each field.
DENS_SENTINEL = 0.1234567890123
SIGMA_SENTINEL = 0.9876543210987

_itrf = libxc._itrf
_itrf.xc_func_alloc.restype = ctypes.c_void_p
_itrf.xc_func_init.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
_itrf.xc_func_init.restype = ctypes.c_int
_itrf.xc_func_end.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_free.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_set_dens_threshold.argtypes = (ctypes.c_void_p, ctypes.c_double)
_itrf.xc_func_set_sigma_threshold.argtypes = (ctypes.c_void_p, ctypes.c_double)
_itrf.xc_func_get_info.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_get_info.restype = ctypes.c_void_p
_itrf.xc_func_info_get_name.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_info_get_name.restype = ctypes.c_char_p

# ---- libxc's own view of a functional -----------------------------------------


def _doubles(func: int) -> np.ndarray:
    n = int(libxc._XC_FUNC_TYPE_SIZE) // 8
    return np.ctypeslib.as_array((ctypes.c_double * n).from_address(func)).copy()


def _initialised(xc_id: int) -> int:
    func = _itrf.xc_func_alloc()
    if _itrf.xc_func_init(func, xc_id, 1) != 0:
        raise RuntimeError(f"libxc cannot initialise functional {xc_id}")
    return func


def _release(func: int) -> None:
    _itrf.xc_func_end(func)
    _itrf.xc_func_free(func)


def _field(xc_id: int, setter, sentinel: float) -> int:
    """The double offset of the field `setter` writes, found by a sentinel."""
    func = _initialised(xc_id)
    setter(func, sentinel)
    hits = np.flatnonzero(_doubles(func) == sentinel)
    _release(func)
    if len(hits) != 1:
        raise RuntimeError(f"functional {xc_id}: {len(hits)} sentinel fields")
    return int(hits[0])


def thresholds(xc_id: int) -> tuple[float, float, str]:
    """libxc's default density and sigma thresholds, and its name for it.

    libxc has no getter for either: each field of the initialised
    `xc_func_type` is found by setting a sentinel through its setter, then
    read on a fresh functional at its defaults.
    """
    dens_at = _field(xc_id, _itrf.xc_func_set_dens_threshold, DENS_SENTINEL)
    sigma_at = _field(xc_id, _itrf.xc_func_set_sigma_threshold, SIGMA_SENTINEL)
    func = _initialised(xc_id)
    fields = _doubles(func)
    name = _itrf.xc_func_info_get_name(_itrf.xc_func_get_info(func)).decode()
    _release(func)
    return float(fields[dens_at]), float(fields[sigma_at]), name


def evaluate(code: str, family: str, rho: np.ndarray, sigma: np.ndarray):
    """(e, vrho, vsigma or None) at each point, unpolarised, deriv=1."""
    if family == "lda":
        inp = rho
    else:
        grad = np.sqrt(sigma)
        inp = np.stack([rho, grad, np.zeros_like(rho), np.zeros_like(rho)])
    exc, vxc = libxc.eval_xc(code, inp, spin=0, deriv=1)[:2]
    vsigma = None if family == "lda" else np.asarray(vxc[1])
    return rho * exc, np.asarray(vxc[0]), vsigma


def sigma_of(rho: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (2.0 * (3.0 * np.pi**2) ** (1.0 / 3.0) * rho ** (4.0 / 3.0) * s) ** 2


def check_threshold(code: str, family: str, dens: float) -> None:
    """libxc writes zeros below the density threshold, and not past twice it.

    A correlation functional cuts at rho < threshold; an exchange one cuts
    each spin channel, rho / 2 <= threshold, so its zeros reach 2 threshold.
    """
    rho = np.array([0.5 * dens, CUT_FACTOR * dens * (1.0 + 1e-6)])
    e, vrho, _ = evaluate(code, family, rho, np.zeros_like(rho))
    if not (e[0] == 0.0 and vrho[0] == 0.0 and vrho[1] != 0.0):
        raise RuntimeError(f"{code}: threshold {dens} is not where libxc cuts")


# ---- The goldens -------------------------------------------------------------


def write_json(path: pathlib.Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=1) + "\n")


def write_case(out: pathlib.Path, code: str, family: str, spec: str, header: dict):
    """Write `code`'s array, `spec` evaluated over the ladder; its header."""
    kept = RHO_LADDER[RHO_LADDER > CUT_FACTOR * header["dens_threshold"]]
    if family == "lda":
        rho, s = kept, np.zeros_like(kept)
        columns = ["rho", "e", "vrho"]
    else:
        rho = np.repeat(kept, len(S_LADDER))
        s = np.tile(S_LADDER, len(kept))
        columns = ["rho", "sigma", "e", "vrho", "vsigma"]
    sigma = sigma_of(rho, s)
    e, vrho, vsigma = evaluate(spec, family, rho, sigma)
    if family == "lda":
        data = np.stack([rho, e, vrho], axis=1)
    else:
        data = np.stack([rho, sigma, e, vrho, vsigma], axis=1)
    file = f"{PREFIX}_{code.lower()}.npy"
    np.save(out / file, data)
    return {
        "code": code,
        **header,
        "n_rho": len(kept),
        "n_s": 1 if family == "lda" else len(S_LADDER),
        "file": file,
        "shape": list(data.shape),
        "columns": columns,
    }


def check_b3lyp(spec: str) -> None:
    """The components' sum is libxc's own B3LYP, 0.2 of exact exchange."""
    if libxc.hybrid_coeff(B3LYP_LIBXC) != 0.2:
        raise RuntimeError(f"{B3LYP_LIBXC}: not 0.2 of exact exchange")
    rho = np.repeat(RHO_LADDER, len(S_LADDER))
    sigma = sigma_of(rho, np.tile(S_LADDER, len(RHO_LADDER)))
    ours = evaluate(spec, "gga", rho, sigma)
    theirs = evaluate(B3LYP_LIBXC, "gga", rho, sigma)
    for a, b in zip(ours, theirs, strict=True):
        if (np.abs(a - b) > CHECK_RTOL * np.abs(b)).any():
            raise RuntimeError(f"{spec} is not {B3LYP_LIBXC}")


def write_all(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for code, family in FUNCTIONALS:
        xc_id = int(libxc.XC_CODES[code])
        dens, sigma_threshold, name = thresholds(xc_id)
        check_threshold(code, family, dens)
        header = {
            "libxc_id": xc_id,
            "libxc_name": name,
            "family": family,
            "dens_threshold": dens,
            "sigma_threshold": sigma_threshold,
        }
        cases.append(write_case(out, code, family, code, header))
    # Each component cuts at its own thresholds; the sum's are the largest.
    spec = " + ".join(f"{c}*{code}" for c, code in B3LYP) + ","
    check_b3lyp(spec)
    parts = [thresholds(int(libxc.XC_CODES[code])) for _, code in B3LYP]
    header = {
        "components": [[c, code] for c, code in B3LYP],
        "family": "gga",
        "dens_threshold": max(dens for dens, _, _ in parts),
        "sigma_threshold": max(sigma for _, sigma, _ in parts),
    }
    cases.append(write_case(out, "B3LYP", "gga", spec, header))
    write_json(
        out / f"{PREFIX}.json",
        {
            "pyscf_version": pyscf.__version__,
            "libxc_version": libxc.libxc_version(),
            "spin": 0,
            "deriv": 1,
            "rho_ladder": RHO_LADDER.tolist(),
            "s_ladder": S_LADDER.tolist(),
            "functionals": cases,
        },
    )


# ---- --check -----------------------------------------------------------------


def close(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= CHECK_RTOL * max(abs(a), abs(b), scale)


def same_json(a, b, where: str, scale: float = 1.0) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{where}: keys {sorted(a)} != {sorted(b)}"]
        return [
            d
            for k in a
            if k not in UNCOMPARED
            for d in same_json(a[k], b[k], f"{where}.{k}", scale)
        ]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} != {len(b)}"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in same_json(x, y, f"{where}[{i}]", scale)
        ]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool | str) or isinstance(b, bool | str):
            return [f"{where}: {a!r} != {b!r}"]
        # A threshold or a ladder value is small: relative to itself alone.
        return [] if close(a, b, 0.0) else [f"{where}: {a!r} != {b!r}"]
    return [] if a == b else [f"{where}: {a!r} != {b!r}"]


def same_npy(a: np.ndarray, b: np.ndarray, where: str) -> list[str]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return [f"{where}: {a.shape} {a.dtype} != {b.shape} {b.dtype}"]
    # Relative to each element alone: the ladder spans 11 decades of rho, so
    # a bar scaled by an array's largest would swamp its small rows.
    bar = CHECK_RTOL * np.maximum(np.abs(a), np.abs(b))
    worst = np.abs(a - b) - bar
    if (worst > 0).any():
        i = int(np.argmax(worst))
        return [f"{where}: element {i} {a.flat[i]!r} != {b.flat[i]!r}"]
    return []


def check() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh)
        wanted = {p.name for p in fresh.iterdir()}
        have = {p.name for p in OUT.iterdir() if p.name.startswith(PREFIX)}
        diffs = [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a = json.loads((fresh / name).read_text())
                b = json.loads((OUT / name).read_text())
                diffs += same_json(a, b, name)
            else:
                diffs += same_npy(np.load(fresh / name), np.load(OUT / name), name)
    for d in diffs:
        print(d)
    print(f"{len(wanted)} files, {len(diffs)} difference(s)")
    return 1 if diffs else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare",
    )
    args = parser.parse_args()
    if args.check:
        return check()
    write_all(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
