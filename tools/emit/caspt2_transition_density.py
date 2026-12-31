"""The CASPT2 transition density <Psi1_M|E_xy|N> of the rotated states, from
the first-order functions of `caspt2_reference.py`'s determinant-space
oracle. No generator of its own: `caspt2_nac_reference.py --pt2-density`
writes its data, `mrpt/gpu/tests/data/caspt2_nac/pt2_transition_density/`.
"""

from __future__ import annotations

import itertools
import pathlib
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from caspt2_reference import CLASSES, embed, flat, nc_of, nelec_of


def pt2_transition_density(ref: dict, result: dict) -> numpy.ndarray:
    """<Psi1_M|E_xy|N> of `multistate`'s `result`, one form's, unshifted:
    (class, n, n, nmo, nmo), the class of the first-order functions in
    CLASSES' order, bra M, ket N, both the rotated states, E_xy spin summed,
    x and y over every one of ref's orbitals (a frozen one's rows and
    columns zero). Psi1_M = Phi t is taken in determinants against E_xy|N>
    there, no RDM, over the canonical core and virtuals M was solved in, and
    rotated back to ref's."""
    n, nmo, nf = len(result["rotated"]), ref["h"].shape[0], ref["nfrozen"]
    assert len(result["passes"]) == n, "one form's passes"
    out = numpy.zeros((len(CLASSES), n, n, nmo, nmo))
    for m, (ref_m, state) in enumerate(result["passes"]):
        # Phi, a function a column over the determinants `rows` (`flat`'s).
        space, functions, rows = state["determinants"]
        raw = state["solutions"]["none"]["raw"]
        psi = numpy.stack([functions[:, x] @ raw[x] for x in state["slices"].values()])
        kets = [
            embed(space, c, nc_of(ref), ref["nact"], nelec_of(ref))
            for c in result["rotated"]
        ]
        for j, x, y in itertools.product(range(n), range(space.m), range(space.m)):
            idx, val = flat(space.apply(x, y, kets[j]), space.n)
            pos = numpy.minimum(numpy.searchsorted(rows, idx), rows.size - 1)
            on = rows[pos] == idx
            out[:, m, j, nf + x, nf + y] = psi[:, pos[on]] @ val[on]
        frame = numpy.linalg.solve(ref["mo"], ref_m["mo"])
        out[:, m] = frame @ out[:, m] @ frame.T
    return out
