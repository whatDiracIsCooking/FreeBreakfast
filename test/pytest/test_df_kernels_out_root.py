"""tools/emit/df_kernels.py: `--out-root` is required, the tree it writes is
laid out as the C++ tree's cpp-final:src/integrals/, and the limits are read from the
bridge headers under that root, which it refuses to write without or against.
The workspace carries neither family (the square eri3 left it in #1725, the metric
in #2027), so there is no default to compare with the workspace's copy.

Slow: the emit is ~12 s of FelizJueves on one core. It needs only the
FelizJueves submodule, which imports with the standard library alone.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TOOL = _ROOT / "tools" / "emit" / "df_kernels.py"
_DF = Path("eri/density_fitting")
# The limits the tool writes its ladders through: i for the aux basis, f for
# the orbital one.
_LIMITS = {
    "metric/metric_bridge.h": {"kMetricMaxMomentum": 6},
    "three_center/three_center_bridge.h": {
        "kThreeCenterMaxMomentum": 3,
        "kThreeCenterAuxMaxMomentum": 6,
    },
}

pytestmark = [
    pytest.mark.skipif(
        not (_ROOT / "deps/FelizJueves/src/felizjueves").is_dir(),
        reason="needs the deps/FelizJueves submodule checked out",
    ),
    # The tool imports FelizJueves before it parses its arguments, and
    # FelizJueves's generics (PEP 695) do not parse below 3.12.
    pytest.mark.skipif(
        sys.version_info < (3, 12), reason="FelizJueves needs Python 3.12"
    ),
]


def _bridges(root: Path, **override: int) -> None:
    """The bridge headers' limit lines under `root`, as the C++ tree's carry
    them, each limit replaced by `override`'s value when it names one."""
    for rel, limits in _LIMITS.items():
        path = root / _DF / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                f"inline constexpr int32_t {name} = {override.get(name, value)};\n"
                for name, value in limits.items()
            )
        )


def _emit(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_TOOL), *args],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _emitted(root: Path) -> list[Path]:
    return sorted(
        p
        for p in (root / _DF).rglob("*")
        if p.is_file() and "kernels" in p.relative_to(root).parts
    )


@pytest.mark.slow
def test_out_root_writes_both_families(tmp_path: Path) -> None:
    _bridges(tmp_path)
    proc = _emit("--out-root", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    emitted = _emitted(tmp_path)
    # metric's 28 classes and eri3's 70, each with its family header.
    assert len(emitted) == 28 + 1 + 70 + 1
    assert {p.relative_to(tmp_path).parts[:4] for p in emitted} == {
        ("eri", "density_fitting", "metric", "kernels"),
        ("eri", "density_fitting", "three_center", "kernels"),
    }
    # the workspace carries neither, so a bare run has nothing to regenerate.
    rust = _ROOT / "integrals/kernels" / _DF
    for family in ("metric", "three_center"):
        assert not (rust / family / "kernels").exists()


@pytest.mark.slow
def test_family_writes_that_family_alone(tmp_path: Path) -> None:
    _bridges(tmp_path)
    proc = _emit("--out-root", str(tmp_path), "--family", "metric")
    assert proc.returncode == 0, proc.stderr
    emitted = _emitted(tmp_path)
    assert len(emitted) == 28 + 1
    assert {p.relative_to(tmp_path).parts[:4] for p in emitted} == {
        ("eri", "density_fitting", "metric", "kernels"),
    }


def test_refuses_without_a_root_a_bridge_or_its_limit(tmp_path: Path) -> None:
    bare = _emit()
    assert bare.returncode != 0
    assert "--out-root" in bare.stderr
    missing = _emit("--out-root", str(tmp_path))
    assert missing.returncode != 0
    assert "no bridge header" in missing.stderr
    _bridges(tmp_path, kThreeCenterAuxMaxMomentum=5)
    disagrees = _emit("--out-root", str(tmp_path))
    assert disagrees.returncode != 0
    assert "kThreeCenterAuxMaxMomentum = 5" in disagrees.stderr
    # Refused before anything is written.
    assert _emitted(tmp_path) == []
