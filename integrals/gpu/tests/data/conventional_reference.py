"""The conventional ERI's reference data, for fb-integrals' triangle pass
and product tests (`integrals/gpu/src/conventional/pass_tests.rs`,
`build_tests.rs`): water in cc-pVDZ as
`steps/tests/data/molecule.py`'s `named` reads it, so the molecule, the BSE
document, the CODATA 2018 bohr and the contraction norms D are the ones
free_breakfast reads (the aux set it also asks for is unused).

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    D=integrals/gpu/tests/data
    OMP_NUM_THREADS=16 uv run --group tools python $D/conventional_reference.py \\
        tests/data/h2o.xyz cc-pvdz $D

The slab itself, `A[(mn),(ls)] = (mn|ls)` in packed rows, is
`integrals/sys/tests/data/h2o_cc-pvdz_eri.npy`, written by that directory's
`conventional_reference.py`. This script writes three float64 .npy files:

- `dm_h2o_cc-pvdz.npy`: three symmetric random densities, entries uniform
  in [-1, 1) from a fixed seed, shape `(n_ao, n_ao, 3)`, Fortran order.
- `j_h2o_cc-pvdz.npy`: each density's J from PySCF's exact
  `scf.hf.get_jk` (no fitting), in the same normalization, the same shape.
- `k_h2o_cc-pvdz.npy`: each density's K from the same call, the same
  shape.

In free_breakfast's normalization `(mn|ls)_fb = D_m D_n D_l D_s
(mn|ls)_pyscf`, so `J_fb(D) = D_m D_n J_pyscf(D_l D_s D)` and `K_fb(D) =
D_m D_l K_pyscf(D_n D_s D)`: the density is scaled in, the result out. It
prints the shapes and max |J| and |K|.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyscf import scf

MOLECULE = (
    Path(__file__).resolve().parents[4] / "steps" / "tests" / "data" / "molecule.py"
)
SEED = 2326


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location("molecule_reference", MOLECULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    xyz, basis, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    ref = molecule_reference()
    mol, _, d, _ = ref.named(xyz, basis, basis + "-jkfit")
    n = mol.nao
    rng = np.random.default_rng(SEED)
    dms = rng.uniform(-1.0, 1.0, size=(3, n, n))
    dms = 0.5 * (dms + dms.transpose(0, 2, 1))
    scale = np.outer(d, d)
    jks = [scf.hf.get_jk(mol, dm * scale) for dm in dms]
    js = np.stack([j * scale for j, _ in jks], axis=-1)
    ks = np.stack([k * scale for _, k in jks], axis=-1)
    dms = np.moveaxis(dms, 0, -1)

    name = f"{xyz.stem}_{basis}"
    np.save(out / f"dm_{name}.npy", np.asfortranarray(dms))
    np.save(out / f"j_{name}.npy", np.asfortranarray(js))
    np.save(out / f"k_{name}.npy", np.asfortranarray(ks))
    print(
        f"D, J and K {js.shape}, max |J| = {np.abs(js).max():.6f}, "
        f"max |K| = {np.abs(ks).max():.6f}"
    )


if __name__ == "__main__":
    main()
