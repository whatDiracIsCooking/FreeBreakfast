"""Carbon's F_A(s) from the tool against the tabulated X-ray form factor.

    uv run --group tools python experimental/scattering/form_factor.py

Writes form_factor_C.svg beside this file (a hand-drawn SVG: the tools group
has no matplotlib) and prints the largest difference per basis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scattering as sc
from pyscf import gto
from pyscf.data.nist import BOHR

HERE = Path(__file__).resolve().parent
BASES = ("cc-pvdz", "aug-cc-pvdz", "aug-cc-pvqz")
COLOURS = ("#d62728", "#2ca02c", "#1f77b4")


def factors(s_ang: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for basis in BASES:
        mol = gto.M(atom="C 0 0 0", basis=basis, spin=2, verbose=0)
        out[basis] = sc.atomic_factors(mol, s_ang * BOHR)["C"][0]
    return out


def svg(s_ang, curves, table, path: Path) -> None:
    w, h, left, right, top, bottom = 640, 400, 60, 20, 20, 50
    xmax, ymax = s_ang.max(), 6.0

    def xy(x, y):
        return (
            left + (w - left - right) * x / xmax,
            top + (h - top - bottom) * (1 - y / ymax),
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
    ]
    for gx in range(0, int(xmax) + 1, 2):
        x0, y0 = xy(gx, 0)
        parts.append(f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{y0}" stroke="#ddd"/>')
        parts.append(f'<text x="{x0}" y="{y0 + 16}" text-anchor="middle">{gx}</text>')
    for gy in range(0, 7):
        x0, y0 = xy(0, gy)
        parts.append(
            f'<line x1="{left}" y1="{y0}" x2="{w - right}" y2="{y0}" stroke="#ddd"/>'
        )
        parts.append(f'<text x="{left - 6}" y="{y0 + 4}" text-anchor="end">{gy}</text>')
    parts.append(
        f'<text x="{w / 2}" y="{h - 10}" text-anchor="middle">s (1/Å)</text>'
        f'<text x="16" y="{h / 2}" transform="rotate(-90 16 {h / 2})" '
        'text-anchor="middle">F_C(s)</text>'
    )
    legend = [("International Tables (Cromer-Mann)", "black", table, "4 3")]
    legend += [(b, c, curves[b], None) for b, c in zip(BASES, COLOURS, strict=True)]
    for i, (label, colour, ys, dash) in enumerate(legend):
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in map(xy, s_ang, ys))
        style = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-width="1.5"{style}/>'
        )
        ly = top + 16 * (i + 1)
        parts.append(
            f'<line x1="{w - 260}" y1="{ly - 4}" x2="{w - 230}" y2="{ly - 4}" '
            f'stroke="{colour}" stroke-width="1.5"{style}/>'
            f'<text x="{w - 224}" y="{ly}">{label}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    s_ang = np.linspace(0.0, 12.0, 121)
    curves = factors(s_ang)
    table = sc.cromer_mann("C", s_ang)
    for b in BASES:
        d = np.abs(curves[b] - table)
        print(f"{b:12s} max |F - table| = {d.max():.4f} at s = {s_ang[d.argmax()]:.1f}")
    svg(s_ang, curves, table, HERE / "form_factor_C.svg")


if __name__ == "__main__":
    main()
