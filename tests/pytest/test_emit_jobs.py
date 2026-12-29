"""`--jobs N` of the slow tools/emit kernel generators writes what `--jobs 1`
writes, byte for byte (tools/emit/jobs.py).

Each of the four that takes it runs twice with `--workspace-root` on a
scratch directory of its own, once in one process and once over four
workers, and the two trees are compared file by file: the same paths, the
same bytes, and the same lines printed in the same order. That is the claim
the worker pool rests on, that FelizJueves builds and emits a class from its
angular momenta alone; tests/pytest/test_emit_defaults.py holds the other
half, that the default run's bytes are the tracked units'.

Slow: a generator's pair is its one-core emit and about a third of it again,
193 s for packed_three_center_kernels.py on a Neoverse-V2 core, 96 s for
df_hessian_kernels.py, 75 s for df_gradient_kernels.py and 45 s for
df_cubic_kernels.py; a case each, so `-n 2` runs them two at a time, in
270 s on at most eight cores. The case prints both runs' seconds. It needs only
the FelizJueves submodule, which imports with the standard library alone.
The fast case beside it holds the argument itself, emitting nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_FJ = _ROOT / "deps/FelizJueves"
_EMIT = _ROOT / "tools/emit"
# The generators that take `--jobs`: the four a cold emit is bounded by.
_TOOLS = (
    "packed_three_center_kernels.py",
    "df_gradient_kernels.py",
    "df_hessian_kernels.py",
    "df_cubic_kernels.py",
)
# The workers of the parallel run.
_JOBS = 4

pytestmark = [
    pytest.mark.skipif(
        not (_FJ / "src/felizjueves").is_dir(),
        reason="needs the deps/FelizJueves submodule checked out",
    ),
    # FelizJueves's generics (PEP 695) do not parse below 3.12.
    pytest.mark.skipif(
        sys.version_info < (3, 12), reason="FelizJueves needs Python 3.12"
    ),
]

# Each generator's `--jobs` parsed in one interpreter, nothing emitted: the
# count given, the default, and whether a count below one is refused.
_PARSE = """
import contextlib, importlib, io, json, sys
emit, *tools = sys.argv[1:]
sys.path.insert(0, emit)
out = {}
for tool in tools:
    module = importlib.import_module(tool.removesuffix(".py"))
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            module.parse_args(["--jobs", "0"])
        refused = False
    except SystemExit:
        refused = True
    out[tool] = {
        "given": module.parse_args(["--jobs", "3"]).jobs,
        "bare": module.parse_args([]).jobs,
        "zero_refused": refused,
    }
print(json.dumps(out))
"""


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    # Without the caller's GIT_*: a pre-push hook exports GIT_DIR (#694).
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_jobs_defaults_to_the_cpus_the_process_may_run_on(tmp_path: Path) -> None:
    proc = _run([sys.executable, "-c", _PARSE, str(_EMIT), *_TOOLS], tmp_path)
    assert proc.returncode == 0, proc.stderr
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    assert json.loads(proc.stdout) == dict.fromkeys(
        _TOOLS, {"given": 3, "bare": cpus, "zero_refused": True}
    )


@pytest.mark.slow
@pytest.mark.parametrize("tool", _TOOLS)
def test_jobs_writes_the_bytes_one_process_writes(tool: str, tmp_path: Path) -> None:
    trees = {}
    printed = {}
    for jobs in (1, _JOBS):
        root = tmp_path / f"jobs{jobs}"
        root.mkdir()
        start = time.monotonic()
        proc = _run(
            [
                sys.executable,
                str(_EMIT / tool),
                "--jobs",
                str(jobs),
                "--workspace-root",
                str(root),
            ],
            tmp_path,
        )
        print(f"{tool} --jobs {jobs}: {time.monotonic() - start:.1f} s")
        assert proc.returncode == 0, f"{tool} --jobs {jobs}: {proc.stderr}"
        trees[jobs] = _tree(root)
        # Each line is the unit's path, under its own run's root.
        printed[jobs] = [
            str(Path(line).relative_to(root)) for line in proc.stdout.splitlines()
        ]
    one, many = trees[1], trees[_JOBS]
    assert one, f"{tool} wrote nothing"
    assert sorted(many) == sorted(one), (
        f"--jobs {_JOBS} alone: {sorted(set(many) - set(one))}; "
        f"--jobs 1 alone: {sorted(set(one) - set(many))}"
    )
    differ = sorted(str(rel) for rel in one if one[rel] != many[rel])
    assert not differ, f"--jobs {_JOBS} differs from --jobs 1: {differ}"
    assert printed[_JOBS] == printed[1], "the units are printed in another order"
