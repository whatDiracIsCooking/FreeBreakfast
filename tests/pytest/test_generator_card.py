"""A reference generator names the card its run used by the run's own
record, never by a vendor's tool (`docs/testing.md`, "Finite-difference
references are generated, not recomputed"; #4350).

The Python generators that run the `free-breakfast` binary
(`*/tests/data/*.py`, `tools/emit/*.py`) read the card from the run's
`timing.json` (`cards[0]`, `fb_core_gpu::device::name`'s); a generator
naming `nvidia-smi` or `rocm-smi` fails, since on a host with both
vendors' cards the vendor tool names a card the run did not use. Nor does
one write its `backend` as a literal: it is the one whose runtime names
the run's card (#4363).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ("nvidia-smi", "rocm-smi")
# A provenance's backend written as a literal, whatever build ran.
FIXED_BACKENDS = ('"backend": "CUDA"', '"backend": "HIP"')


def generators(root: Path) -> list[Path]:
    """Every `*/tests/data/*.py` and `tools/emit/*.py` under `root`, the
    nested worktrees, the dependencies and `experimental/` left out."""
    found = list((root / "tools" / "emit").glob("*.py"))
    for data in root.glob("*/**/tests/data"):
        parts = data.relative_to(root).parts
        if parts[0] in {"deps", "experimental", "target", ".claude", ".venv"}:
            continue
        if any(p.startswith(("build-", ".")) for p in parts):
            continue
        found.extend(data.glob("*.py"))
    return sorted(found)


def vendor_tool_names(root: Path) -> list[str]:
    """Each generator under `root` naming a vendor tool, with the tool."""
    return [
        f"{path.relative_to(root)}: {tool}"
        for path in generators(root)
        for tool in TOOLS
        if tool in path.read_text()
    ]


def fixed_backends(root: Path) -> list[str]:
    """Each generator under `root` writing its backend as a literal."""
    return [
        f"{path.relative_to(root)}: {fixed}"
        for path in generators(root)
        for fixed in FIXED_BACKENDS
        if fixed in path.read_text()
    ]


def test_no_generator_names_the_card_by_a_vendor_tool():
    found = generators(ROOT)
    assert any(p.parent.name == "emit" for p in found), "tools/emit/ is scanned"
    assert any(p.parent.name == "data" for p in found), "a tests/data/ is scanned"
    named = vendor_tool_names(ROOT)
    assert not named, (
        "a generator names its card by a vendor tool, not the run's "
        "timing.json cards[0]:\n" + "\n".join(named)
    )


def test_a_generator_naming_a_vendor_tool_fails(tmp_path: Path):
    emit = tmp_path / "tools" / "emit"
    data = tmp_path / "mcscf" / "gpu" / "tests" / "data"
    emit.mkdir(parents=True)
    data.mkdir(parents=True)
    (emit / "clean_reference.py").write_text('card = timing["cards"][0]\n')
    (emit / "smi_reference.py").write_text('run(["nvidia-smi", "-L"])\n')
    (data / "rocm_reference.py").write_text('run(["rocm-smi"])\n')
    assert vendor_tool_names(tmp_path) == [
        "mcscf/gpu/tests/data/rocm_reference.py: rocm-smi",
        "tools/emit/smi_reference.py: nvidia-smi",
    ]


def test_no_generator_writes_its_backend_as_a_literal():
    fixed = fixed_backends(ROOT)
    assert not fixed, (
        "a generator writes its backend as a literal, not the one whose "
        "runtime names the run's card:\n" + "\n".join(fixed)
    )


def test_a_generator_writing_a_literal_backend_fails(tmp_path: Path):
    emit = tmp_path / "tools" / "emit"
    data = tmp_path / "scf" / "gpu" / "tests" / "data"
    emit.mkdir(parents=True)
    data.mkdir(parents=True)
    (emit / "clean_reference.py").write_text('{"backend": backend()}\n')
    (data / "fixed_reference.py").write_text('{"backend": "CUDA",}\n')
    assert fixed_backends(tmp_path) == [
        'scf/gpu/tests/data/fixed_reference.py: "backend": "CUDA"'
    ]
