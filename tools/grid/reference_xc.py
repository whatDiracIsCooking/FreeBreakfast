#!/usr/bin/env python3
"""Write fb-grid's pointwise XC goldens (experimental/grid/tests/data/xc*).

Every file is libxc's unpolarised evaluation, through PySCF's
`pyscf.dft.libxc.eval_xc`, of one of the functionals the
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
`vsigma = de/dsigma`: libxc's unpolarised conventions (`xc.json`,
`xc_<code>.npy`, `deriv=1`). `xc2.json` and `xc2_<code>.npy` are the second
partials at the same points, `deriv=2`: `v2rho2`, and for the GGAs
`v2rhosigma` and `v2sigma2`, and `xc3.json` and `xc3_<code>.npy` the third,
`deriv=3`: `v3rho3`, and for the GGAs `v3rho2sigma`, `v3rhosigma2` and
`v3sigma3`. Each is checked here against central differences of libxc's own
partials one order down (`check_partials`).

`xc.json` has two more sections, value and first partials alone
("The meta-GGAs and the range-separated hybrids" below): `mgga`, TPSS's and
r2SCAN's exchange and correlation (`xc_mgga_*.npy`), over a (rho, s, alpha)
ladder and with `vtau = de/dtau`; and `rsh`, the semilocal parts of CAM-B3LYP
and wB97X and the attenuated B88 of the first (`xc_rsh_*.npy`), over the GGAs'
ladder.

`xc_spin.json` and `xc_spin_<code>.npy` are the polarised evaluation, value,
first and second partials in one array, each in libxc's order (`FIRST`,
`SECOND`), over total density, spin polarisation, reduced gradient and the
angle between the two spins' gradients ("The spin-polarised goldens" below).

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
PREFIX2 = "xc2"
PREFIX3 = "xc3"
PREFIX_SPIN = "xc_spin"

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

# The central differences of `check_partials`: the relative step of the five-point
# stencil, and its error relative to the point's energy scale E.
# Truncation is h^4 |f^(5)| / 30 for f a first partial of e. As a function of
# rho or sigma each part of e is a combination of powers, the steepest rho^p
# with p = -4/3 (PBE exchange's x ~ rho^(-8/3) under rho^(4/3)), whose sixth
# derivative is |p (p - 1) ... (p - 5)| = 1541 times e / rho^6: 1541/30 = 51.4
# FD_ETA^4 = 5.1e-11. Rounding is 1.5 (the stencil's weights, 18/12) times the
# first partials' own over the step: PW92's log(1 + 1/D) loses D ulps, D = 3.1e3
# at rho = 1e-8, the most of any term, so 1.5 x 3.1e3 x 2.2e-16 / FD_ETA = 1.0e-9.
FD_ETA = 1e-3
FD_BAR = 1541.0 / 30.0 * FD_ETA**4 + 1.5 * 3.1e3 * np.finfo(float).eps / FD_ETA
# For the third partials f is a second one, so the truncation is by the seventh
# derivative of rho^p, 1541 |p - 6| = 11301; the rounding is the same, E carrying
# the second partials' scale.
FD_BAR3 = 11301.0 / 30.0 * FD_ETA**4 + 1.5 * 3.1e3 * np.finfo(float).eps / FD_ETA

# B88's v2sigma2 tends to 4 gamma beta^2 / rho^4 as sigma -> 0
# (gga_x_b88.c's beta and gamma), which libxc cannot evaluate: its closed form
# there is a difference of terms in 1/x^2, x the reduced gradient, so at the
# s = 0 rows' sigma_threshold^2 it is up to 0.375 of the value off. Those rows of
# B88, and of B3LYP at its 0.72, hold the limit (`b88_v2sigma2_at_zero`); so do
# those of the two third partials with two or three sigma (`b88_third_at_zero`).
B88_BETA = 0.0042
B88_GAMMA = 6.0

# The spin-polarised rows: at each density, spin polarisation
# zeta = (rho_a - rho_b) / rho, and for the GGAs each spin's own reduced
# gradient at s, s = |grad rho_x| / (2 (6 pi^2)^(1/3) rho_x^(4/3)), the two
# gradients at each cosine. At zeta = 1 the beta channel is empty, its gradient
# 0, so there is no angle. The GGAs take every other density: 210 rows a
# density, about 1 MB a functional.
ZETAS = [0.0, 0.3, 0.9, 1.0]
COSINES = [1, 0, -1]
GGA_RHO_STRIDE = 2

# libxc clamps rho_b from below at its density threshold and 1 - zeta at its
# zeta threshold. At the defaults the clamped rho_b of a zeta = 1 row is up to
# 1e-4 rho, and 1 - zeta, a difference from 1, is noise: LYP's
# v2rhosigma_b_bb at rho = 1e3 is -3e9 and not -2e-10. An empty channel's rows
# are evaluated at these instead: rho_b is nothing beside rho_a and
# (1 - zeta)^p, p > 0, is below the rounding (at 1e-40 LYP's rho_b^(-14/3)
# would raise it above). zeta must then be 1 to the bit, and libxc's
# rho_a (1 / rho_a) is not at every rho_a: one ulp short, 1 - zeta passes the
# clamp and its derivatives are noise. `libxc_spin` takes the next rho_a where
# it is.
EMPTY_DENS_THRESHOLD = 1e-30
EMPTY_ZETA_THRESHOLD = 1e-60

# The bar of `check_second_spin`: `FD_BAR`'s two terms, the truncation of the
# row's scale E and the rounding of the larger of E and that of the same
# densities at sigma = 0: at large s E falls far below it, e being what PBE
# correlation's H leaves of eps, each rounded. Truncation grows by the cube of
# the largest sigma_aa / sigma, sigma = |grad rho|^2. One step in sigma_aa
# is that many in PBE correlation's variable sigma, its fifth power is in the
# fifth derivative and its square already in the scale E (v2sigma2_aaaa). The
# largest is at zeta = 0.3 antiparallel, |grad rho_a| / |grad rho_b| = q.
_Q = (1.3 / 0.7) ** (4.0 / 3.0)
FD_TRUNCATION_SPIN = 1541.0 / 30.0 * FD_ETA**4 * (_Q / (_Q - 1.0)) ** 6
FD_ROUNDING = 1.5 * 3.1e3 * np.finfo(float).eps / FD_ETA

# LYP's constants (gga_c_lyp.c).
LYP_A, LYP_B, LYP_C, LYP_D = 0.04918, 0.132, 0.2533, 0.349

# The unpolarised partials' columns, by the number of their sigma; an LDA has the
# first alone.
SECOND_COLUMNS = ["v2rho2", "v2rhosigma", "v2sigma2"]
THIRD_COLUMNS = ["v3rho3", "v3rho2sigma", "v3rhosigma2", "v3sigma3"]

# The meta-GGAs, and their ladder: every other density, s, and
#
#     alpha = (tau - tau_W) / tau_unif,  tau_W = sigma / (8 rho),
#     tau_unif = (3/10) (3 pi^2)^(2/3) rho^(5/3),
#
# from a one-orbital density's 0 through a uniform one's 1. s = 0 at alpha = 0
# is left out: there tau = 0 and tau_W / tau is 0 / 0. s stops at 5: at 10
# correlation is what H leaves of eps, and libxc's own rounding of TPSS's is
# past 1e-12 of it.
MGGAS = ["MGGA_X_TPSS", "MGGA_C_TPSS", "MGGA_X_R2SCAN", "MGGA_C_R2SCAN"]
MGGA_S = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
MGGA_ALPHA = [0.0, 0.25, 0.5, 1.0, 1.5, 2.25, 3.0, 5.0]
MGGA_RHO_STRIDE = 2
# At alpha = 0 tau is tau_W (1 + this), 8 ulps: on libxc's side of tau_W / tau = 1
# whatever the rounding of the two. At or past 1 it clamps, and TPSS's
# derivatives are then either branch's.
TAU_ABOVE = 2.0**-49

# The range-separated hybrids, by libxc name; and CAM-B3LYP's components,
# with its attenuated B88 (`GGA_X_ITYH`) at this omega and not libxc's
# default, 0.2, for it alone.
RSHS = ["HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X"]
CAM_OMEGA = 0.33
CAM_B3LYP = [
    (0.35, "GGA_X_B88"),
    (0.46, "GGA_X_ITYH"),
    (0.19, "LDA_C_VWN"),
    (0.81, "GGA_C_LYP"),
]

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
_itrf.xc_func_set_zeta_threshold.argtypes = (ctypes.c_void_p, ctypes.c_double)
_itrf.xc_func_get_info.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_get_info.restype = ctypes.c_void_p
_itrf.xc_func_info_get_name.argtypes = (ctypes.c_void_p,)
_itrf.xc_func_info_get_name.restype = ctypes.c_char_p
_itrf.xc_num_aux_funcs.argtypes = (ctypes.c_void_p,)
_itrf.xc_aux_func_ids.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
_itrf.xc_aux_func_weights.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
_itrf.xc_func_set_ext_params.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
_itrf.xc_func_info_get_n_ext_params.argtypes = (ctypes.c_void_p,)
for _what, _type in (("name", ctypes.c_char_p), ("default_value", ctypes.c_double)):
    _get = getattr(_itrf, f"xc_func_info_get_ext_params_{_what}")
    _get.argtypes, _get.restype = (ctypes.c_void_p, ctypes.c_int), _type

# ---- libxc's own view of a functional -----------------------------------------


def _doubles(func: int) -> np.ndarray:
    n = int(libxc._XC_FUNC_TYPE_SIZE) // 8
    return np.ctypeslib.as_array((ctypes.c_double * n).from_address(func)).copy()


def _initialised(xc_id: int, nspin: int = 1) -> int:
    func = _itrf.xc_func_alloc()
    if _itrf.xc_func_init(func, xc_id, nspin) != 0:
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


def evaluate_order(code: str, family: str, rho, sigma, order: int):
    """The partials of e of `order` 1, 2 or 3 at each point, unpolarised, by the
    number of their sigma, from 0 (which an LDA's stop at) to `order`."""
    if family == "lda":
        return (np.asarray(libxc.eval_xc(code, rho, spin=0, deriv=order)[order][0]),)
    grad = np.sqrt(sigma)
    inp = np.stack([rho, grad, np.zeros_like(rho), np.zeros_like(rho)])
    partials = libxc.eval_xc(code, inp, spin=0, deriv=order)[order]
    return tuple(np.asarray(v) for v in partials[: order + 1])


def evaluate_second(code: str, family: str, rho: np.ndarray, sigma: np.ndarray):
    """(v2rho2, v2rhosigma, v2sigma2) at each point (the first alone for an
    LDA), unpolarised, deriv=2."""
    return evaluate_order(code, family, rho, sigma, 2)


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


def check_partials(code: str, family: str, spec: str, kept, order: int) -> float:
    """Each partial of `order` (2 or 3) is a central difference of one an order
    lower, along each variable it has.

    At the interior ladder points (neither end of either ladder), by the
    five-point stencil. Every error is taken as an energy density (times rho
    and sigma to the powers of its differentiations) and measured against the
    point's scale E, the sum over every partial up to `order`, e among them,
    of its magnitude so scaled, which no cancellation within e removes.
    Returns the worst error / E.
    """
    bar = {2: FD_BAR, 3: FD_BAR3}[order]
    names = {2: SECOND_COLUMNS, 3: THIRD_COLUMNS}[order]
    rho = kept[1:-1]
    sigma = np.zeros_like(rho)
    if family == "gga":
        s = S_LADDER[1:-1]
        rho = np.repeat(rho, len(s))
        sigma = sigma_of(rho, np.tile(s, len(kept) - 2))

    def scaled(k_rho, k_sigma, n):
        """Order n's partials at relative steps, in units of the point's."""
        at = (rho * (1.0 + k_rho * FD_ETA), sigma * (1.0 + k_sigma * FD_ETA))
        partials = evaluate_order(spec, family, *at, n)
        return [v * rho ** (n - m) * sigma**m for m, v in enumerate(partials)]

    def difference(along_rho, along_sigma):
        m2, m1, p1, p2 = (
            scaled(k * along_rho, k * along_sigma, order - 1) for k in (-2, -1, 1, 2)
        )
        return [
            (a - 8.0 * b + 8.0 * c - d) / (12.0 * FD_ETA)
            for a, b, c, d in zip(m2, m1, p1, p2, strict=True)
        ]

    values = scaled(0, 0, order)
    scale = np.abs(evaluate(spec, family, rho, sigma)[0])
    for n in range(1, order + 1):
        scale += sum(np.abs(v) for v in scaled(0, 0, n))
    pairs = [(m, "rho", d) for m, d in enumerate(difference(1, 0))]
    if family == "gga":
        pairs += [(m + 1, "sigma", d) for m, d in enumerate(difference(0, 1))]
    worst = 0.0
    for m, by, fd in pairs:
        error = np.abs(values[m] - fd) / scale
        i = int(np.argmax(error))
        if not error[i] <= bar:
            raise RuntimeError(
                f"{code}: {names[m]}, by {by}, off by {error[i]:.1e} at rho "
                f"{rho[i]}, sigma {sigma[i]}: {values[m][i]!r} vs {fd[i]!r}, as "
                f"energies (bar {bar:.1e})"
            )
        worst = max(worst, float(error[i]))
    return worst


def b88_v2sigma2_at_zero(rho: np.ndarray) -> np.ndarray:
    """B88's v2sigma2 at sigma = 0, checked against libxc's at s = 1e-4.

    There x = 7.8e-4, where the limit's correction is of relative order x^2
    (6e-7) and libxc's cancellation of order the rounding over x^2 (4e-10).
    """
    limit = 4.0 * B88_GAMMA * B88_BETA**2 / rho**4
    sigma = sigma_of(rho, np.full_like(rho, 1e-4))
    x2 = 2.0 ** (2.0 / 3.0) * sigma / rho ** (8.0 / 3.0)
    near = evaluate_second("GGA_X_B88", "gga", rho, sigma)[2]
    if (np.abs(near - limit) > x2 * limit).any():
        raise RuntimeError("B88's v2sigma2 does not tend to 4 gamma beta^2 / rho^4")
    return limit


def b88_third_at_zero(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B88's v3rhosigma2 and v3sigma3 at sigma = 0, checked against libxc's at
    s = 1e-2.

    In z = x^2, e's gradient term is -beta 2^(1/3) (sigma / rho^(4/3)) times
    1 - G z + G (1/6 + G) z^2 - ..., G = gamma beta: the limits are its z and
    z^2 terms' partials. The next term's are 0.97 z and 1.8 z of them at most;
    z = 6e-3 at s = 1e-2, where libxc's cancellation, the rounding over z^2, is
    6e-12.
    """
    g = B88_GAMMA * B88_BETA
    limits = (
        -16.0 * B88_BETA * g / rho**5,
        -(2.0 ** (5.0 / 3.0)) * B88_BETA * g * (1.0 + 6.0 * g) / rho ** (20.0 / 3.0),
    )
    sigma = sigma_of(rho, np.full_like(rho, 1e-2))
    z = 2.0 ** (2.0 / 3.0) * sigma / rho ** (8.0 / 3.0)
    near = evaluate_order("GGA_X_B88", "gga", rho, sigma, 3)[2:]
    for name, a, limit in zip(THIRD_COLUMNS[2:], near, limits, strict=True):
        if (np.abs(a - limit) > 2.0 * z * np.abs(limit)).any():
            raise RuntimeError(f"B88's {name} does not tend to its limit at sigma = 0")
    return limits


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


def write_partials(
    out: pathlib.Path, spec: str, case: dict, b88: float, order: int
) -> dict:
    """Write the partials of `order` (2 or 3) at `case`'s rows (`write_case`'s
    header).

    `b88` is the coefficient of B88 in `spec`, whose partials with two sigma or
    more at s = 0 libxc cannot evaluate; every other part's is a finite,
    accurate value there.
    """
    code, family = case["code"], case["family"]
    points = np.load(out / case["file"])
    rho = points[:, 0]
    kept = rho[:: case["n_s"]]
    sigma = points[:, 1] if family == "gga" else np.zeros_like(rho)
    partials = [v.copy() for v in evaluate_order(spec, family, rho, sigma, order)]
    worst = check_partials(code, family, spec, kept, order)
    print(f"{code}: order {order} partials off differences by {worst:.1e} of E")
    prefix, names, at_zero = {
        2: (PREFIX2, SECOND_COLUMNS, lambda r: (b88_v2sigma2_at_zero(r),)),
        3: (PREFIX3, THIRD_COLUMNS, b88_third_at_zero),
    }[order]
    if b88 != 0.0:
        # The rest of B3LYP's sum, Slater, VWN_RPA and LYP, is linear in sigma.
        for m, limit in enumerate(at_zero(kept), start=2):
            partials[m][:: case["n_s"]] = b88 * limit
    if family == "lda":
        columns, data = ["rho", names[0]], np.stack([rho, *partials], axis=1)
    else:
        columns = ["rho", "sigma", *names]
        data = np.stack([rho, sigma, *partials], axis=1)
    file = f"{prefix}_{code.lower()}.npy"
    np.save(out / file, data)
    return {
        **case,
        "file": file,
        "shape": list(data.shape),
        "columns": columns,
        "limit_columns_at_s0": names[2:] if b88 != 0.0 else [],
    }


def check_b3lyp(spec: str) -> None:
    """The components' sum is libxc's own B3LYP, 0.2 of exact exchange."""
    if libxc.hybrid_coeff(B3LYP_LIBXC) != 0.2:
        raise RuntimeError(f"{B3LYP_LIBXC}: not 0.2 of exact exchange")
    rho = np.repeat(RHO_LADDER, len(S_LADDER))
    sigma = sigma_of(rho, np.tile(S_LADDER, len(RHO_LADDER)))
    ours, theirs = (
        (
            *evaluate(xc, "gga", rho, sigma),
            *evaluate_second(xc, "gga", rho, sigma),
            *evaluate_order(xc, "gga", rho, sigma, 3),
        )
        for xc in (spec, B3LYP_LIBXC)
    )
    for a, b in zip(ours, theirs, strict=True):
        if (np.abs(a - b) > CHECK_RTOL * np.abs(b)).any():
            raise RuntimeError(f"{spec} is not {B3LYP_LIBXC}")


# ---- The meta-GGAs and the range-separated hybrids ---------------------------


def aux_components(xc_id: int) -> list[tuple[float, int]]:
    """A mixed functional's (weight, libxc id) pairs; none for one of its own."""
    func = _initialised(xc_id)
    n = max(_itrf.xc_num_aux_funcs(func), 0)
    ids, weights = np.zeros(n, dtype=np.int32), np.zeros(n)
    if n > 0:
        _itrf.xc_aux_func_ids(func, ids.ctypes.data)
        _itrf.xc_aux_func_weights(func, weights.ctypes.data)
    _release(func)
    return [(float(w), int(i)) for w, i in zip(weights, ids, strict=True)]


def parameters(xc_id: int) -> dict[str, float]:
    """libxc's external parameters of a functional, at their defaults."""
    func = _initialised(xc_id)
    info = _itrf.xc_func_get_info(func)
    values = {
        _itrf.xc_func_info_get_ext_params_name(info, i)
        .decode()
        .lstrip("_"): _itrf.xc_func_info_get_ext_params_default_value(info, i)
        for i in range(_itrf.xc_func_info_get_n_ext_params(info))
    }
    _release(func)
    return values


def attenuated_b88(rho: np.ndarray, sigma: np.ndarray, omega: float):
    """(e, vrho, vsigma) of `GGA_X_ITYH`, B88 by erfc(omega r) / r alone."""
    n = len(rho)
    arrays = [rho.copy(), sigma.copy(), *(np.zeros(n) for _ in range(3))]
    func = _initialised(int(libxc.XC_CODES["GGA_X_ITYH"]))
    _itrf.xc_func_set_ext_params(func, np.array([omega]).ctypes.data)
    _itrf.xc_gga_exc_vxc(
        ctypes.c_void_p(func),
        ctypes.c_size_t(n),
        *(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for x in arrays),
    )
    _release(func)
    return rho * arrays[2], arrays[3], arrays[4]


def meta_gga(code: str, rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray):
    """(e, vrho, vsigma, vtau) of a meta-GGA, at `EMPTY_ZETA_THRESHOLD`.

    TPSS correlation takes PBE's of one spin alone, zeta = 1, where phi has
    libxc's zeta threshold to the 2/3 for 0: at the default, 2^-52, that is
    3.7e-11 of phi and up to 7e-11 of the value.
    """
    n = len(rho)
    arrays = [rho, sigma, np.zeros(n), tau, *(np.zeros(n) for _ in range(5))]
    arrays = [np.ascontiguousarray(x) for x in arrays]
    func = _initialised(int(libxc.XC_CODES[code]))
    _itrf.xc_func_set_zeta_threshold(func, EMPTY_ZETA_THRESHOLD)
    _itrf.xc_mgga_exc_vxc(
        ctypes.c_void_p(func),
        ctypes.c_size_t(n),
        *(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for x in arrays),
    )
    _release(func)
    exc, vrho, vsigma, _, vtau = arrays[4:]
    return rho * exc, vrho, vsigma, vtau


def ladder_header(code: str, family: str) -> dict:
    """The case's names and thresholds; every ladder density must be past them."""
    xc_id = int(libxc.XC_CODES[code])
    dens, sigma_threshold, name = thresholds(xc_id)
    if not RHO_LADDER[0] > CUT_FACTOR * dens:
        raise RuntimeError(f"{code}: cuts the ladder at {dens}")
    return {
        "code": code,
        "libxc_id": xc_id,
        "libxc_name": name,
        "family": family,
        "dens_threshold": dens,
        "sigma_threshold": sigma_threshold,
    }


def write_table(out: pathlib.Path, header: dict, columns: dict) -> dict:
    data = np.stack(list(columns.values()), axis=1)
    if not np.isfinite(data).all():
        raise RuntimeError(f"{header['code']}: a value is not finite")
    np.save(out / header["file"], data)
    return {**header, "shape": list(data.shape), "columns": list(columns)}


def write_mggas(out: pathlib.Path) -> dict:
    """The meta-GGAs' arrays, density-major, then s, then alpha; the section."""
    kept = RHO_LADDER[::MGGA_RHO_STRIDE]
    rows = [
        (r, s, a)
        for r in kept
        for s in MGGA_S
        for a in MGGA_ALPHA
        if s > 0.0 or a > 0.0
    ]
    rho, s, alpha = np.array(rows).T
    sigma = sigma_of(rho, s)
    tau = sigma / (8.0 * rho) * (1.0 + TAU_ABOVE)
    unif = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0) * rho ** (5.0 / 3.0)
    tau = np.where(alpha == 0.0, tau, sigma / (8.0 * rho) + alpha * unif)
    if not (sigma / (8.0 * rho * tau) < 1.0).all():
        raise RuntimeError("tau is at or below the von Weizsaecker bound")
    cases = []
    for code in MGGAS:
        e, vrho, vsigma, vtau = meta_gga(code, rho, sigma, tau)
        header = ladder_header(code, "mgga")
        header |= {"parameters": parameters(header["libxc_id"])}
        header |= {"file": f"{PREFIX}_{code.lower()}.npy"}
        columns = {"rho": rho, "sigma": sigma, "tau": tau, "e": e}
        columns |= {"vrho": vrho, "vsigma": vsigma, "vtau": vtau}
        cases.append(write_table(out, header, columns))
    return {
        "rho": kept.tolist(),
        "s": MGGA_S,
        "alpha": MGGA_ALPHA,
        "functionals": cases,
    }


def check_cam_b3lyp(components, omega: float, points, values, ityh) -> None:
    """libxc's `components` of CAM-B3LYP are `CAM_B3LYP`, and `values` at
    `points` (rho, sigma) their sum, `ityh` B88's attenuated at its omega."""
    ours = np.array([(w, libxc.XC_CODES[c]) for w, c in CAM_B3LYP])
    if omega != CAM_OMEGA or not np.allclose(components, ours, rtol=1e-15, atol=0.0):
        raise RuntimeError(f"CAM-B3LYP is not {CAM_B3LYP} at omega {CAM_OMEGA}")
    parts = [
        (w, ityh if c == "GGA_X_ITYH" else evaluate(c, c[:3].lower(), *points))
        for w, c in CAM_B3LYP
    ]
    for i, value in enumerate(values):
        terms = [w * v[i] for w, v in parts if v[i] is not None]
        scale = sum(np.abs(x) for x in terms)
        if (np.abs(sum(terms) - value) > CHECK_RTOL * scale).any():
            raise RuntimeError(f"CAM-B3LYP is not the sum of {CAM_B3LYP}")


def write_rshs(out: pathlib.Path) -> dict:
    """The range-separated hybrids' semilocal parts, and CAM-B3LYP's attenuated
    B88, at the GGAs' rows; the section."""
    rho = np.repeat(RHO_LADDER, len(S_LADDER))
    sigma = sigma_of(rho, np.tile(S_LADDER, len(RHO_LADDER)))

    def table(header, values):
        names = ("rho", "sigma", "e", "vrho", "vsigma")
        columns = dict(zip(names, (rho, sigma, *values), strict=True))
        return write_table(out, header, columns)

    ityh = attenuated_b88(rho, sigma, CAM_OMEGA)
    cases = []
    for code in RSHS:
        header = ladder_header(code, "gga")
        # libxc's: alpha of exact exchange at every range and beta more of its
        # erfc(omega r) / r part.
        omega, alpha, beta = libxc.rsh_coeff(code)
        components = aux_components(header["libxc_id"])
        header |= {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "components": [],
            "parameters": parameters(header["libxc_id"]),
            "file": f"{PREFIX}_rsh_{code.removeprefix('HYB_GGA_XC_').lower()}.npy",
        }
        values = evaluate(code, "gga", rho, sigma)
        if components:
            check_cam_b3lyp(components, omega, (rho, sigma), values, ityh)
            header["components"] = [[w, c] for w, c in CAM_B3LYP]
        cases.append(table(header, values))
    header = ladder_header("GGA_X_ITYH", "gga")
    header |= {"omega": CAM_OMEGA, "file": f"{PREFIX}_rsh_gga_x_ityh.npy"}
    cases.append(table(header, ityh))
    return {"functionals": cases}


# ---- The spin-polarised goldens ----------------------------------------------

RHO = ["a", "b"]
SIGMA = ["aa", "ab", "bb"]
FIRST = [f"vrho_{i}" for i in RHO] + [f"vsigma_{k}" for k in SIGMA]
# Each second partial, in libxc's order, by the two first ones it derives from.
PAIRS = (
    [(0, 0), (0, 1), (1, 1)]
    + [(i, 2 + k) for i in range(2) for k in range(3)]
    + [(2 + k, 2 + m) for k in range(3) for m in range(k, 3)]
)
SECOND = [
    f"v2rho2_{RHO[i]}{RHO[j]}"
    if j < 2
    else f"v2rhosigma_{RHO[i]}_{SIGMA[j - 2]}"
    if i < 2
    else f"v2sigma2_{SIGMA[i - 2]}_{SIGMA[j - 2]}"
    for i, j in PAIRS
]
VALUES = ["e", *FIRST, *SECOND]
AT = {name: i for i, name in enumerate(VALUES)}

# Each column's own with the two channels exchanged.
MIRROR = [0, 2, 1, 5, 4, 3]
MIRROR += [
    6 + PAIRS.index(tuple(sorted(MIRROR[1 + v] - 1 for v in pair))) for pair in PAIRS
]

# The columns that are 0 by a functional's form: exchange's across the two
# channels, and those of an empty channel (LYP: of a full one beside it, for
# it is a pair density's). libxc leaves rounding there; the goldens hold 0.
CROSS = [n for n in VALUES if "a" in n.partition("_")[2] and "b" in n.partition("_")[2]]
EMPTY = [n for n in VALUES[1:] if "a" not in n.partition("_")[2]]
LYP_FULL = ["e", "vrho_a", "vsigma_aa", "v2rho2_aa", "v2rhosigma_a_aa"]

# At zeta = 1, by functional: the partials that diverge as rho_b -> 0, where
# libxc drops the diverging term, and those whose limit its clamp misses and
# the goldens hold in closed form (`lyp_at_empty_beta`).
EXCHANGE_DROPS = ["vsigma_bb", "v2rho2_bb", "v2rhosigma_b_bb", "v2sigma2_bb_bb"]
DROPPED = {
    "LDA_X": ["v2rho2_bb"],
    "LDA_C_VWN": ["v2rho2_bb"],
    "LDA_C_VWN_RPA": ["v2rho2_bb"],
    "LDA_C_PW": ["v2rho2_bb"],
    "GGA_X_PBE": EXCHANGE_DROPS,
    "GGA_X_B88": EXCHANGE_DROPS,
    "GGA_C_PBE": ["vrho_b", "v2rho2_ab", "v2rho2_bb"]
    + [f"v2rhosigma_b_{k}" for k in SIGMA],
    "GGA_C_LYP": [],
    "B3LYP": EXCHANGE_DROPS,
}
B88_LIMITS = ["v2sigma2_aa_aa", "v2sigma2_bb_bb"]
LYP_LIMITS = ["vsigma_bb", "v2rho2_bb", "v2rhosigma_a_bb", "v2rhosigma_b_bb"]


def libxc_spin(code: str, rho: np.ndarray, sigma: np.ndarray, empty: float | None):
    """`VALUES` at each point of rho (n, 2) and sigma (n, 3), by libxc alone.

    Called directly, not through `eval_xc`: sigma is then the argument and not
    three gradients' products, so one component can step alone, and `empty`,
    if not None, can set the density threshold, and the zeta one with it, for
    points with no beta channel. `check_eval_xc` holds it to `eval_xc`.
    """
    n = len(rho)
    parts = [np.zeros((n, k)) for k in (1, 2, 3)]
    inputs = [rho]
    call = _itrf.xc_lda_exc_vxc_fxc
    if code.startswith("GGA"):
        parts = [np.zeros((n, k)) for k in (1, 2, 3, 3, 6, 6)]
        inputs = [rho, sigma]
        call = _itrf.xc_gga_exc_vxc_fxc
    arrays = [np.array(x, order="C") for x in inputs] + parts
    func = _initialised(int(libxc.XC_CODES[code]), 2)
    if empty is not None:
        _itrf.xc_func_set_dens_threshold(func, empty)
        _itrf.xc_func_set_zeta_threshold(func, EMPTY_ZETA_THRESHOLD)
        alpha = arrays[0][:, 0]
        while (short := alpha * (1.0 / alpha) != 1.0).any():
            alpha[short] = np.nextafter(alpha[short], np.inf)
    call(
        ctypes.c_void_p(func),
        ctypes.c_size_t(n),
        *(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for x in arrays),
    )
    _release(func)
    out = np.zeros((n, len(VALUES)))
    if len(parts) == 3:
        out[:, :3], out[:, 6:9] = np.hstack(parts[:2]), parts[2]
    else:
        out[:] = np.hstack(parts)
    out[:, 0] *= rho.sum(axis=1)
    return out


def lyp_at_empty_beta(out: np.ndarray, rho: np.ndarray, sigma_aa: np.ndarray) -> None:
    """LYP's `LYP_LIMITS` at rho_b = 0, sigma_ab = sigma_bb = 0, into `out`.

    In Miehlich's form e holds c_bb sigma_bb + c_aa sigma_aa, with

        c_bb = -a b w (rho_a rho_b ((1 - 3 delta) / 9
                       - (delta - 11) rho_b / (9 rho)) - rho_a^2),

    and c_aa the same with a and b exchanged; w' = w (delta - 11) / (3 rho).
    The first three limits are c_bb and its two density derivatives.
    libxc carries -rho_b^2 of c_aa in powers of 1 - zeta, 0 at its clamp, so
    its v2rho2_bb lacks that term's 2 a b w sigma_aa.
    """
    t = rho ** (-1.0 / 3.0)
    delta = LYP_C * t + LYP_D * t / (1.0 + LYP_D * t)
    w = np.exp(-LYP_C * t) / (1.0 + LYP_D * t) * rho ** (-11.0 / 3.0)
    abw = LYP_A * LYP_B * w
    slope = (delta - 11.0) / 3.0
    out[:, AT["vsigma_bb"]] = abw * rho**2
    out[:, AT["v2rhosigma_a_bb"]] = abw * rho * (slope + 2.0)
    out[:, AT["v2rhosigma_b_bb"]] = abw * rho * (slope - (1.0 - 3.0 * delta) / 9.0)
    out[:, AT["v2rho2_bb"]] += 2.0 * abw * sigma_aa


def units(rho: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """What makes each of `VALUES` an energy density: products of rho_a,
    rho_b, sigma_aa, sqrt(sigma_aa sigma_bb) and sigma_bb, an empty beta
    channel's those of the alpha."""
    empty = rho[:, 1:] == 0.0
    rho = np.where(empty, rho[:, :1], rho)
    sigma = np.where(empty, sigma[:, :1], sigma)
    step = np.stack(
        [*rho.T, sigma[:, 0], np.sqrt(sigma[:, 0] * sigma[:, 2]), sigma[:, 2]]
    )
    second = [step[i] * step[j] for i, j in PAIRS]
    return np.stack([np.ones(len(rho)), *step, *second], axis=1)


def evaluate_spin(
    parts: list,
    rho: np.ndarray,
    sigma: np.ndarray,
    empty_dens: float = EMPTY_DENS_THRESHOLD,
) -> np.ndarray:
    """`VALUES` of the sum of `parts`, (coefficient, code), at each point.

    A point with rho_b = 0 is an empty channel's: its thresholds, and LYP's
    limits. B88's v2sigma2 at sigma = 0 is its limit. A column that is 0 by
    form is set to 0, once libxc's is checked to be rounding against the
    point's energy scale.
    """
    total = np.zeros((len(rho), len(VALUES)))
    for empty in (False, True):
        at = (rho[:, 1] == 0.0) == empty
        r, g = rho[at], sigma[at]
        unit = units(r, g)
        for c, code in parts:
            out = libxc_spin(code, r, g, empty_dens if empty else None)
            zero = []
            if "_X" in code:
                zero = CROSS + (EMPTY if empty else [])
            elif code == "GGA_C_LYP" and empty:
                lyp_at_empty_beta(out, r[:, 0], g[:, 0])
                zero = LYP_FULL
            for x in range(2 if code == "GGA_X_B88" else 0):
                # Half the unpolarised e at 2 rho_x and 4 sigma_xx.
                flat = (g[:, 2 * x] == 0.0) & (r[:, x] > 0.0)
                limit = 8.0 * b88_v2sigma2_at_zero(2.0 * r[flat, x])
                out[flat, AT[B88_LIMITS[x]]] = limit
            columns = [AT[n] for n in zero]
            sized = np.abs(out * unit)
            if (sized[:, columns] > CHECK_RTOL * sized.sum(axis=1)[:, None]).any():
                raise RuntimeError(f"{code}: one of {zero} is not 0")
            out[:, columns] = 0.0
            total[at] += c * out
    return total


def spin_rows(family: str, dens: float):
    """The rows' (rho_kept, rho (n, 2), sigma (n, 3), angle's cosine, s).

    Density-major, then zeta in `ZETAS`' order, then s, then the cosine; one
    cosine at zeta = 1. An LDA's rows are at sigma = 0. A density is kept when
    every channel of its rows that is not empty is past CUT_FACTOR times the
    density threshold, which is what libxc compares.
    """
    least = min(1.0 - z for z in ZETAS if z < 1.0) / 2.0
    ladder = RHO_LADDER[:: GGA_RHO_STRIDE if family == "gga" else 1]
    kept = ladder[least * ladder > CUT_FACTOR * dens]
    s_ladder = S_LADDER if family == "gga" else S_LADDER[:1]
    rows = [
        (r * (1.0 + z) / 2.0, r * (1.0 - z) / 2.0, s, c)
        for r in kept
        for z in ZETAS
        for s in s_ladder
        for c in (COSINES if family == "gga" and z < 1.0 else COSINES[:1])
    ]
    rows = np.array(rows)
    rho, s, cosine = rows[:, :2], rows[:, 2], rows[:, 3]
    grad = 2.0 * (6.0 * np.pi**2) ** (1.0 / 3.0) * rho ** (4.0 / 3.0) * s[:, None]
    a, b = grad.T
    return kept, rho, np.stack([a * a, cosine * a * b, b * b], axis=1), cosine, s


def check_eval_xc(code: str, family: str, ours, rho, sigma, cosine) -> None:
    """At both channels full, the values are `eval_xc`'s at spin=1, deriv=2.

    B3LYP's are libxc's own functional's, not the sum's. Each value is
    compared as an energy density, over the row's sum of them.
    """
    full = rho[:, 1] > 0.0
    rho, sigma, cosine = rho[full], sigma[full], cosine[full]
    if family == "lda":
        inp = rho.T[:, None, :]
    else:
        z = np.zeros(len(rho))
        a, b = np.sqrt(sigma[:, 0]), np.sqrt(sigma[:, 2])
        # The unit vectors at cosine 1, 0 and -1 are x, y and -x, exactly.
        other = np.where(cosine == 0.0, b, 0.0)
        inp = np.array([[rho[:, 0], a, z, z], [rho[:, 1], cosine * b, other, z]])
    spec = B3LYP_LIBXC if code == "B3LYP" else code
    exc, vxc, fxc = libxc.eval_xc(spec, inp, spin=1, deriv=2)[:3]
    theirs = np.zeros((len(rho), len(VALUES)))
    theirs[:, 0] = exc * rho.sum(axis=1)
    theirs[:, 1:3], theirs[:, 6:9] = vxc[0], fxc[0]
    if family == "gga":
        theirs[:, 3:6], theirs[:, 9:15], theirs[:, 15:] = vxc[1], fxc[1], fxc[2]
    unit = units(rho, sigma)
    scale = np.abs(theirs * unit).sum(axis=1)
    error = np.abs((ours[full] - theirs) * unit).max(axis=1) / scale
    if not (error <= CHECK_RTOL).all():
        raise RuntimeError(f"{code}: off eval_xc by {error.max():.1e}")


def check_closed_shell(
    out: pathlib.Path, spec: str, case: dict, second: dict, spin
) -> float:
    """The zeta = 0, parallel rows are the unpolarised goldens' (`case`,
    `second`), by the chain rule through rho_a = rho_b = rho / 2 and
    sigma_aa = sigma_ab = sigma_bb = sigma / 4:

        e         = e
        vrho_a    = vrho_b = vrho
        vsigma    = (vsigma_aa + vsigma_ab + vsigma_bb) / 4
        v2rho2    = (v2rho2_aa + 2 v2rho2_ab + v2rho2_bb) / 4
        v2rhosigma = the sum of the six v2rhosigma / 8
        v2sigma2  = (aa_aa + 2 aa_ab + 2 aa_bb + ab_ab + 2 ab_bb + bb_bb) / 16

    Each to CHECK_RTOL of the largest of the terms summed; at s >= 8, as an
    energy density, to CHECK_RTOL of the density's s = 0 scale E
    (`check_partials`'): PBE correlation there is what its H leaves of eps, and
    libxc rounds each of the two (up to 2.3e-12 of a value). libxc clamps the
    s = 0 rows' sigma_aa and sigma_bb each at sigma_threshold^2, so their
    sigma is twice the unpolarised row's: the golden is moved by libxc's own
    unpolarised change between the two (2e-11 of PBE correlation's v2sigma2
    at rho = 1e-8, nothing elsewhere).
    """
    family, n_s = case["family"], case["n_s"]
    values, rho, cosine, s = spin
    kept = np.unique(rho.sum(axis=1)[rho[:, 1] == 0.0])
    at = (rho[:, 0] == rho[:, 1]) & (cosine == 1.0)
    first = np.load(out / case["file"])
    of = np.isin(first[:, 0], kept)
    if family == "lda":
        theirs = [first[of, 1], first[of, 2], np.load(out / second["file"])[of, 1]]
    else:
        theirs = [*first[of, 2:].T, *np.load(out / second["file"])[of, 2:].T]
        zero = slice(0, None, n_s)
        clamp = np.full(len(kept), case["sigma_threshold"] ** 2)
        once, twice = (
            [
                *evaluate(spec, family, kept, clamp * k),
                *evaluate_second(spec, family, kept, clamp * k),
            ]
            for k in (1.0, 2.0)
        )
        # v2sigma2's limit, where the golden holds one, is at sigma = 0.
        for i in range(6 if not second["limit_columns_at_s0"] else 5):
            theirs[i] = theirs[i].copy()
            theirs[i][zero] += twice[i] - once[i]

    def terms(names, weights, over):
        cols = [AT[n] for n in names]
        return values[at][:, cols] * np.array(weights) / over

    double = [1 if i == j else 2 for i, j in PAIRS]
    ours = [terms(["e"], [1], 1), terms(["vrho_a"], [1], 1)]
    if family == "gga":
        ours.append(terms(FIRST[2:], [1, 1, 1], 4))
    ours.append(terms(SECOND[:3], double[:3], 4))
    if family == "gga":
        ours += [terms(SECOND[3:9], [1] * 6, 8), terms(SECOND[9:], double[9:], 16)]
    ours.append(terms(["vrho_b"], [1], 1))
    r, g = first[of, 0], first[of, 1] if family == "gga" else 0.0 * first[of, 0]
    unit = [1.0 + 0.0 * r, r, r * r]
    if family == "gga":
        unit = [1.0 + 0.0 * r, r, g, r * r, r * g, g * g]
    energy = sum(np.abs(u * x) for u, x in zip(unit, theirs, strict=True))
    energy = np.repeat(energy[::n_s], n_s)
    energy[s[at] < 8.0] = 0.0
    worst = 0.0
    for a, b, u in zip(ours, [*theirs, theirs[1]], [*unit, r], strict=True):
        error = np.abs(a.sum(axis=1) - b)
        scale = np.maximum(np.abs(a).max(axis=1), np.abs(b))
        scale = np.maximum(scale, energy / np.where(u > 0.0, u, np.inf))
        if (error > CHECK_RTOL * scale).any():
            i = int(np.argmax(error - CHECK_RTOL * scale))
            raise RuntimeError(f"{case['code']}: zeta = 0 is {a[i]!r}, not {b[i]!r}")
        worst = max(worst, float((error / np.where(scale > 0, scale, 1)).max()))
    return worst


def check_second_spin(code: str, parts: list, kept, rho, sigma, cosine, s) -> float:
    """Each second partial is a central difference of both its first ones.

    `check_partials` over the spin variables, at the interior rows: neither end
    of either ladder, nor zeta = 0 at an angle of 0 or 180 degrees, where
    |sigma_ab| is at libxc's clamp (sigma_aa + sigma_bb) / 2 and no step past
    it is seen. The steps are FD_ETA of `units`', the scale E the sum of the
    row's values in those units and the bar FD_TRUNCATION_SPIN's and
    FD_ROUNDING's of it. At zeta = 1 the steps in the alpha channel alone are
    taken. Returns the worst error over its bar.
    """
    total = rho.sum(axis=1)
    inner = (total > kept[0] * 1.1) & (total < kept[-1] / 1.1)
    if s.any():
        inner &= (s > S_LADDER[0]) & (s < S_LADDER[-1])
        inner &= (rho[:, 0] != rho[:, 1]) | (cosine == 0.0)
    rho, sigma = rho[inner], sigma[inner]
    full = rho[:, 1] > 0.0
    values, unit = evaluate_spin(parts, rho, sigma), units(rho, sigma)
    scale = np.abs(values * unit).sum(axis=1)
    flat = np.abs(evaluate_spin(parts, rho, 0.0 * sigma) * units(rho, 0.0 * sigma))
    bar = FD_TRUNCATION_SPIN * scale
    bar += FD_ROUNDING * np.maximum(scale, flat.sum(axis=1))
    differences = []
    for v in range(5 if s.any() else 2):
        step = np.zeros((len(rho), 5))
        moves = full | (v in (0, 2))
        step[:, v] = np.where(moves, FD_ETA * unit[:, 1 + v], 0.0)
        m2, m1, p1, p2 = (
            evaluate_spin(parts, rho + k * step[:, :2], sigma + k * step[:, 2:])
            for k in (-2, -1, 1, 2)
        )
        d = (m2 - 8.0 * m1 + 8.0 * p1 - p2) / (12.0 * FD_ETA)
        differences.append(d[:, 1:6])
    worst = 0.0
    for column, (i, j) in enumerate(PAIRS, start=6):
        if j >= len(differences):
            continue
        for of, by in {(i, j), (j, i)}:
            # d is by the step in units: only the first partial's own is left.
            fd = differences[by][:, of] * unit[:, 1 + of]
            error = np.abs(values[:, column] * unit[:, column] - fd) / bar
            error = np.where(full | (by in (0, 2)), error, 0.0)
            row = int(np.argmax(error))
            if not error[row] <= 1.0:
                raise RuntimeError(
                    f"{code}: {VALUES[column]} of {FIRST[of]} off by {error[row]:.1e}"
                    f" of the bar at rho {rho[row]}, sigma {sigma[row]}"
                )
            worst = max(worst, float(error[row]))
    return worst


def check_empty(code: str, parts: list, values, rho, sigma, s) -> None:
    """The zeta = 1 rows are the limit of a small beta density, but in DROPPED.

    libxc at its default thresholds and rho_b = x rho (rho >= 1, so past
    them), against the row, over the larger of the column's and its mirror's
    (the channels exchanged) largest at that density. The slowest power of x
    is (2 x)^(1/3), of 1 - zeta under a derivative: five of them at x = 1e-6 is
    0.06. LYP's is x itself, with factors up to (delta - 11)^2 / 9 = 13: 1e-3
    at x = 1e-5, below which libxc's own cancellation grows. Every dropped
    column is off by more: it has no limit.

    And the empty channel is empty: a density threshold 1e5 times the rows',
    or 1e-5, gives the same values, to CHECK_RTOL of the point's energy scale.
    """
    at = rho[:, 1] == 0.0
    unit = units(rho[at], sigma[at])
    scale = np.abs(values[at] * unit).sum(axis=1)
    for factor in (1e5, 1e-5):
        other = evaluate_spin(parts, rho[at], sigma[at], factor * EMPTY_DENS_THRESHOLD)
        if (np.abs((other - values[at]) * unit).max(axis=1) > CHECK_RTOL * scale).any():
            raise RuntimeError(f"{code}: the zeta = 1 rows move with libxc's threshold")
    at = (rho[:, 1] == 0.0) & (rho[:, 0] >= 1.0)
    x, bar = (1e-5, 1e-3) if code == "GGA_C_LYP" else (1e-6, 5.0 * 2e-6 ** (1 / 3))
    near = evaluate_spin(parts, rho[at] * [1.0, 0.0] + x * rho[at][:, :1], sigma[at])
    n_s = len(np.unique(s))
    here = values[at].reshape(-1, n_s, len(VALUES))
    off = np.abs(near.reshape(here.shape) - here).max(axis=1)
    scale = np.abs(here).max(axis=1)
    scale = np.maximum(scale, scale[:, MIRROR])
    scale[:, 0] = np.maximum(scale[:, 0], rho[at][::n_s, 0] * scale[:, 1])
    limit = off <= bar * scale
    for i, n in enumerate(VALUES):
        dropped = n in DROPPED[code]
        zero = not here[..., i].any() and not near[:, i].any()
        if not zero and limit[:, i].all() == dropped:
            raise RuntimeError(f"{code}: {n} at zeta = 1, dropped is {dropped}")


def write_spin(out: pathlib.Path, spec: str, parts: list, case: dict, second: dict):
    """Write the polarised values of `parts`; its header. `case` and `second`
    are the unpolarised goldens' headers, `spec` their functional."""
    code, family = case["code"], case["family"]
    kept, rho, sigma, cosine, s = spin_rows(family, case["dens_threshold"])
    values = evaluate_spin(parts, rho, sigma)
    check_eval_xc(code, family, values, rho, sigma, cosine)
    closed = check_closed_shell(out, spec, case, second, (values, rho, cosine, s))
    fd = check_second_spin(code, parts, kept, rho, sigma, cosine, s)
    check_empty(code, parts, values, rho, sigma, s)
    print(
        f"{code}: polarised, off the closed shell by {closed:.1e} (bar "
        f"{CHECK_RTOL:.0e}), second partials off differences by {fd:.1e} "
        f"of the bar"
    )
    names = ["rho_a", "rho_b", *(f"sigma_{k}" for k in SIGMA), *VALUES]
    data = np.hstack([rho, sigma, values])
    if family == "lda":
        used = [i for i, n in enumerate(names) if "sigma" not in n]
        names, data = [names[i] for i in used], data[:, used]
    file = f"{PREFIX_SPIN}_{code.lower()}.npy"
    np.save(out / file, data)
    return {
        **{k: v for k, v in case.items() if k not in ("n_rho", "n_s")},
        "rho": kept.tolist(),
        "n_s": case["n_s"],
        "file": file,
        "shape": list(data.shape),
        "columns": names,
        "limit_columns_at_s0": B88_LIMITS if code in ("GGA_X_B88", "B3LYP") else [],
        "limit_columns_at_zeta1": LYP_LIMITS if code in ("GGA_C_LYP", "B3LYP") else [],
        "dropped_columns_at_zeta1": DROPPED[code],
    }


def write_all(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cases, seconds, thirds, spins = [], [], [], []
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
        b88 = 1.0 if code == "GGA_X_B88" else 0.0
        seconds.append(write_partials(out, code, cases[-1], b88, 2))
        thirds.append(write_partials(out, code, cases[-1], b88, 3))
        parts = [(1.0, code)]
        spins.append(write_spin(out, code, parts, cases[-1], seconds[-1]))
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
    b88 = next(c for c, code in B3LYP if code == "GGA_X_B88")
    seconds.append(write_partials(out, spec, cases[-1], b88, 2))
    thirds.append(write_partials(out, spec, cases[-1], b88, 3))
    spins.append(write_spin(out, spec, B3LYP, cases[-1], seconds[-1]))
    write_json(
        out / f"{PREFIX_SPIN}.json",
        {
            "pyscf_version": pyscf.__version__,
            "libxc_version": libxc.libxc_version(),
            "spin": 1,
            "deriv": 2,
            "zetas": ZETAS,
            "cosines": COSINES,
            "s_ladder": S_LADDER.tolist(),
            "empty_dens_threshold": EMPTY_DENS_THRESHOLD,
            "empty_zeta_threshold": EMPTY_ZETA_THRESHOLD,
            "functionals": spins,
        },
    )
    more = {"mgga": write_mggas(out), "rsh": write_rshs(out)}
    for prefix, deriv, functionals, sections in (
        (PREFIX, 1, cases, more),
        (PREFIX2, 2, seconds, {}),
        (PREFIX3, 3, thirds, {}),
    ):
        write_json(
            out / f"{prefix}.json",
            {
                "pyscf_version": pyscf.__version__,
                "libxc_version": libxc.libxc_version(),
                "spin": 0,
                "deriv": deriv,
                "rho_ladder": RHO_LADDER.tolist(),
                "s_ladder": S_LADDER.tolist(),
                "functionals": functionals,
                **sections,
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
