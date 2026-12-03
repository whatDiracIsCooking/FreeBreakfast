"""The PySCF side of the acCD sets' checks (``README.md`` here).

The acCD generator itself is Rust: ``fb_stamps::accd`` computes one
element's set and ``tools/stamps``' ``free-breakfast-accd`` writes a whole
one. The Python generator that was here was retired by #2141; its method is
kept as a reference in ``tools/emit/accd_method.py``.

Modules:

- ``eri_quartet`` -- a PySCF Mole over a basis, one element's shells out of
                     a Basis Set Exchange document, and a packed symmetric
                     matrix.
- ``df_check``    -- how well an auxiliary basis fits: one-centre ERI error
                     and DF-RHF energy error for small molecules.

Needs PySCF and numpy, which live in the opt-in ``tools`` dependency group of
``pyproject.toml`` (not ``dev``). From the repo root (inside the
devcontainer, prefix ``UV_PROJECT_ENVIRONMENT=$PWD/.venv``;
``tools/README.md``)::

    uv run --group tools pytest -rs tests/pytest/test_atomic_cd.py
"""

from __future__ import annotations
