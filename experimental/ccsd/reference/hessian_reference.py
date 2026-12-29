"""The DF-CCSD Hessian's reference: a Richardson central difference of the
analytic gradient.

    python -I hessian_reference.py CASE.toml OUT.json [--step H]

For each nuclear coordinate of CASE.toml's molecule and each step
+-h, +-2h (bohr, h = 1e-3 by default), the molecule is displaced along it
and written as an xyz file, `free-breakfast` runs CASE.toml's DF-RHF at
it (as a gradient, the SCF converged tighter than the case's), and
`ccsd --gradient --tight` takes the analytic DF-CCSD gradient there, its
amplitudes to 1e-10 and Lambda to 1e-11. Row x of the Hessian is

    H_x = [8 (g(h) - g(-h)) - (g(2h) - g(-2h))] / (12 h),

which leaves O(h^4). It goes into OUT.json as `hessian` (3 n_atom x
3 n_atom, row x, flattened), symmetrized, with `hessian_tolerance` the bar
`ccsd --check` holds the analytic one to, and `hessian_asymmetry`, the
largest |H - H^T| before symmetrizing, which measures the difference's own
error. Other keys of OUT.json, if it exists, are kept, so it can be the
file `ccsd_reference.py` wrote.

It is the reference because PySCF has no DF-CCSD gradient or Hessian
(`ccsd_reference.py`), and the analytic gradient it differences is held to
the Richardson difference of PySCF's own DF-CCSD energy at 1e-7
hartree/bohr (run.sh's `check gradient`, 1.5e-10 measured). 36 gradient
runs; FB_BINARY and CCSD_BINARY name the two binaries (defaults: the
repository's target/release/free-breakfast and this crate's
target/release/ccsd, built with `cargo build --release`).

Only the standard library: no PySCF here.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
BOHR = 0.529177210903  # Angstrom, CODATA 2018, fb_core's BOHR_PER_ANGSTROM
# The bar, hartree/bohr^2: each gradient converged to about 1e-11
# (amplitudes 1e-10, Lambda 1e-11, the Z-vector 1e-10, the SCF's
# commutator 1e-11) over Richardson's 1.5/h at h = 1e-3 gives ~1e-8; the
# O(h^4) truncation is under 1e-9 here. The DF-MP2 Hessian's bar
# (docs/mp2_hessian.md, "The bars").
HESSIAN_TOLERANCE = 1e-7


def read_xyz(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    atoms = []
    for line in lines[2 : 2 + n]:
        sym, x, y, z = line.split()[:4]
        atoms.append((sym, [float(x), float(y), float(z)]))
    return atoms


def write_xyz(path, atoms):
    body = [str(len(atoms)), "displaced"]
    body += [f"{s} {c[0]:.15f} {c[1]:.15f} {c[2]:.15f}" for s, c in atoms]
    path.write_text("\n".join(body) + "\n")


def case_config(text, xyz, output):
    """CASE.toml's text as a gradient at `xyz` into `output`, the SCF tighter."""
    text = re.sub(r"(?m)^calculation\s*=.*$", 'calculation = "gradient"', text)
    text = re.sub(r"(?m)^output\s*=.*$", f'output = "{output}"', text)
    text = re.sub(r"(?m)^xyz\s*=.*$", f'xyz = "{xyz}"', text)
    text = re.sub(
        r"(?m)^commutator_tolerance\s*=.*$", "commutator_tolerance = 1e-11", text
    )
    # The Hessian's table has no place in a gradient.
    text = re.sub(r"(?ms)^\[hessian\].*?(?=^\[|\Z)", "", text)
    return text


def gradient_at(work, case_text, atoms, tag, binaries):
    fb, ccsd = binaries
    xyz = work / f"{tag}.xyz"
    write_xyz(xyz, atoms)
    run = work / tag
    toml = work / f"{tag}.toml"
    toml.write_text(case_config(case_text, xyz.name, run.name))
    subprocess.run([fb, str(toml)], check=True, capture_output=True)
    done = subprocess.run(
        [ccsd, str(run), "--gradient", str(xyz), "--tight"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        sys.exit(f"ccsd at {tag}:\n{done.stdout}\n{done.stderr}")
    g = json.loads((run / "ccsd_gradient.json").read_text())["gradient"]
    shutil.rmtree(run)
    return g


def main():
    args = sys.argv[1:]
    step = 1e-3
    if "--step" in args:
        at = args.index("--step")
        step = float(args[at + 1])
        del args[at : at + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    case, out = Path(args[0]).resolve(), Path(args[1]).resolve()
    case_text = case.read_text()
    xyz = case.parent / re.search(r'(?m)^xyz\s*=\s*"([^"]+)"', case_text).group(1)
    atoms = read_xyz(xyz)
    binaries = (
        os.environ.get("FB_BINARY", str(ROOT / "target/release/free-breakfast")),
        os.environ.get("CCSD_BINARY", str(HERE / "target/release/ccsd")),
    )
    n3 = 3 * len(atoms)
    rows = []
    with tempfile.TemporaryDirectory(prefix="ccsd-hessian-fd-") as tmp:
        work = Path(tmp)
        for x in range(n3):
            a, k = divmod(x, 3)
            g = {}
            for m in (-2, -1, 1, 2):
                moved = [(s, list(c)) for s, c in atoms]
                moved[a][1][k] += m * step * BOHR
                g[m] = gradient_at(work, case_text, moved, f"x{x}_{m:+d}", binaries)
            row = [
                (8 * (g[1][i] - g[-1][i]) - (g[2][i] - g[-2][i])) / (12 * step)
                for i in range(n3)
            ]
            rows.append(row)
            print(f"coordinate {x}: " + " ".join(f"{v:+.8f}" for v in row), flush=True)
    asym = max(abs(rows[i][j] - rows[j][i]) for i in range(n3) for j in range(n3))
    sym = [0.5 * (rows[i][j] + rows[j][i]) for i in range(n3) for j in range(n3)]
    record = json.loads(out.read_text()) if out.exists() else {}
    record.update(
        {
            "hessian": sym,
            "hessian_tolerance": HESSIAN_TOLERANCE,
            "hessian_asymmetry": asym,
            "hessian_step": step,
        }
    )
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"asymmetry {asym:.2e}; written to {out}")


if __name__ == "__main__":
    main()
