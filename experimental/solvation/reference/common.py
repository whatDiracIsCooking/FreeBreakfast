"""What every reference generator of `experimental/solvation` shares.

The molecules, their bases and the map to the tree's AO order and
normalization are `experimental/host_scf/reference/common.py`'s, loaded
here as `host` (the two files share a name, so it is loaded by path); this
module adds the package's own `data/`, the solvents, the methods and PySCF's
`PCM` object built as the README's "The scheme" states.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
HOST = HERE.parents[1] / "host_scf" / "reference" / "common.py"

_spec = importlib.util.spec_from_file_location("host_scf_common", HOST)
host = importlib.util.module_from_spec(_spec)
# Registered before it runs: its dataclass looks its own module up.
sys.modules[_spec.name] = host
# Pins BLAS and OpenMP to two threads before numpy loads.
_spec.loader.exec_module(host)

import numpy as np  # noqa: E402

mole = host.mole
aux_mole = host.aux_mole
molecule_names = host.molecule_names

# (name, static dielectric constant), written to solvents.json by harness.py.
SOLVENTS = [("water", 78.3553), ("toluene", 2.3741)]
# (file key, PySCF's name) of the methods the milestone checks.
METHODS = [("cpcm", "C-PCM"), ("iefpcm", "IEF-PCM"), ("ssvpe", "SS(V)PE")]
# PySCF's default Lebedev order, 29, as its point count.
SPHERE_POINTS = 302


def write_json(name: str, value: dict) -> None:
    """`value` to `data/<name>`, sorted, so a rerun writes the same bytes."""
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def save(name: str, array) -> None:
    """`array` as column-major float64 to `data/<name>.npy`."""
    path = DATA / f"{name}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asfortranarray(np.asarray(array, dtype=np.float64)))


def pcm(mol, method: str = "C-PCM", epsilon: float = 78.3553, points=SPHERE_POINTS):
    """PySCF's `PCM` of `mol`, built with `points` per sphere and every
    other option its default."""
    from pyscf.solvent.pcm import PCM

    model = PCM(mol)
    model.method = method
    model.eps = epsilon
    model.verbose = 0
    model.build(ng=points)
    return model
