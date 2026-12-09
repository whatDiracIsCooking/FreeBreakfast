#!/usr/bin/env python3
"""Write the reference data `fb_ci`'s string and transition-RDM tests read.

For a few small shapes, n orbitals and N electrons of one spin, PySCF's

- `cistring.make_strings(range(n), N)`, every occupation string as an
  integer bit pattern (bit k set for orbital k occupied), in `cistring`'s
  order, which is the address order, and
- `cistring.gen_linkstr_index(range(n), N)`, each string's single-replacement
  list, one `[p, q, target, sign]` per nonzero `a†_p a_q |I> = sign |J>`,
  `target` the address of J, in PySCF's list order,

flattened: `strings` by address, `links` by address then list order, four
integers a link. The shapes cover the vacuum (N = 0), the full string
(N = n), one electron, and a few in between up to n = 8. The test compares
them with `fb_ci::strings::StringSet` exactly, integers against integers.

And for every ordered pair of the CI vectors `direct_spin1.json` stores (a
case's roots that its state averages carry, the pair of a root with itself
among them), PySCF's

- `direct_spin1.trans_rdm1(bra, ket)` as PySCF returns it, spin summed and
  not symmetric, whose [p, q] is <bra| q+ p |ket>: the transpose of
  `fb_ci::rdm::trans_rdm1`'s <bra| E_pq |ket>;
- `rdm1` and `rdm2`, the symmetrized transition RDMs
  (trans_rdm12(bra, ket) + trans_rdm12(ket, bra)) / 2, the 2-RDM in
  `make_rdm12`'s convention dm2[p, q, r, s] = <p+ r+ s q>, n^4 row-major,

each pair named by its two roots, whose vectors the test reads from
`direct_spin1.json`. The tool asserts that trans_rdm12's 1-RDM is
trans_rdm1's, and that a root with itself gives `make_rdm12`'s pair as
`direct_spin1.json` stores it.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference

from the repo root writes ci/gpu/tests/data/cistring.json and
ci/gpu/tests/data/trans_rdm.json. Re-run it to regenerate; neither file is
hand-edited.
"""

from __future__ import annotations

import itertools
import json
import pathlib

import numpy
import pyscf
from pyscf.fci import cistring, direct_spin1

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "ci" / "gpu" / "tests" / "data"
OUT = DATA / "cistring.json"
TRANS_OUT = DATA / "trans_rdm.json"
# (n, N): the vacuum, the full string, one electron, and the shapes between.
SHAPES = [(5, 0), (5, 5), (6, 1), (4, 2), (6, 3), (7, 4), (8, 3)]


def case(n: int, electrons: int) -> dict:
    strings = cistring.make_strings(range(n), electrons)
    links = cistring.gen_linkstr_index(range(n), electrons)
    return {
        "n_orbitals": n,
        "n_electrons": electrons,
        "strings": [int(s) for s in strings],
        "links": [int(v) for v in links.reshape(-1)],
    }


def array(a: numpy.ndarray) -> dict:
    return {"shape": list(a.shape), "values": [float(x) for x in a.reshape(-1)]}


def stored_vectors(case: dict) -> dict[int, numpy.ndarray]:
    """Each root a state average of `case` carries, its stored CI vector."""
    out = {}
    for average in case["rdm12"]:
        stored = average["vectors"]
        values = numpy.array(stored["values"]).reshape(stored["shape"])
        for root, vector in zip(average["roots"], values, strict=True):
            out[root] = vector
    return out


def trans_case(case: dict) -> dict:
    n = case["n_orbitals"]
    nelec = (case["n_alpha"], case["n_beta"])
    vectors = stored_vectors(case)
    pairs = []
    for bra, ket in itertools.product(sorted(vectors), repeat=2):
        cb = vectors[bra].reshape(-1)
        ck = vectors[ket].reshape(-1)
        dm1 = direct_spin1.trans_rdm1(cb, ck, n, nelec)
        bk1, bk2 = direct_spin1.trans_rdm12(cb, ck, n, nelec)
        kb1, kb2 = direct_spin1.trans_rdm12(ck, cb, n, nelec)
        assert numpy.abs(bk1 - dm1).max() < 1e-14
        rdm1 = 0.5 * (bk1 + kb1)
        rdm2 = 0.5 * (bk2 + kb2)
        if bra == ket:
            m1, m2 = direct_spin1.make_rdm12(cb, n, nelec)
            assert numpy.abs(rdm1 - m1).max() < 1e-13
            assert numpy.abs(rdm2 - m2).max() < 1e-13
        pairs.append(
            {
                "bra": bra,
                "ket": ket,
                "trans_rdm1": array(dm1),
                "rdm1": array(rdm1),
                "rdm2": array(rdm2),
            }
        )
    return {
        "name": case["name"],
        "n_orbitals": n,
        "n_alpha": nelec[0],
        "n_beta": nelec[1],
        "pairs": pairs,
    }


def main() -> None:
    document = {
        "pyscf": pyscf.__version__,
        "cases": [case(n, electrons) for n, electrons in SHAPES],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    stored = json.loads((DATA / "direct_spin1.json").read_text())
    trans = {
        "pyscf": pyscf.__version__,
        "cases": [trans_case(case) for case in stored["cases"]],
    }
    TRANS_OUT.write_text(json.dumps(trans, separators=(",", ":")) + "\n")
    print(f"wrote {TRANS_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
