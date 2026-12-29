"""`.pre-commit-config.yaml`'s hooks: check-only, one version of each tool,
one list of kernel-source extensions (#7283).

Which hook mirrors which CI check is `test_test_py.py`'s; this module holds
what a hook may do and run.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
# The tools uv.lock pins and a hook repo of their own would pin again.
_LOCKED_TOOLS = ("ruff", "clang-format")
# pre-commit's own file-shape fixers, the two hooks that write.
_WRITERS = {"trailing-whitespace", "end-of-file-fixer"}


def _repos() -> list[dict]:
    return yaml.safe_load((_ROOT / ".pre-commit-config.yaml").read_text())["repos"]


def _hooks() -> dict[str, dict]:
    return {h["id"]: h for repo in _repos() for h in repo["hooks"]}


def _kernel_exts() -> list[str]:
    """devtools/format.sh's KERNEL_EXTS, the list's one shell spelling."""
    text = (_ROOT / "devtools" / "format.sh").read_text()
    return re.search(r"^KERNEL_EXTS='([^']+)'$", text, re.M).group(1).split("|")


def test_no_hook_fixes_and_no_hook_repo_pins_a_locked_tool() -> None:
    """No hook passes `--fix` or formats in place, and ruff and
    clang-format come from uv.lock alone: no hook repo is theirs and no
    hook installs one as an additional dependency."""
    for hook_id, hook in _hooks().items():
        words = shlex.split(hook.get("entry", "")) + list(hook.get("args", []))
        # The entry of a `bash -c` hook is one word: split it again.
        words = [w for word in words for w in word.split()]
        assert not any(w.startswith("--fix") for w in words), hook_id
        assert not {"-i", "--in-place"} & set(words), hook_id
    for repo in _repos():
        for tool in _LOCKED_TOOLS:
            assert tool not in repo["repo"], repo["repo"]
            for hook in repo["hooks"]:
                deps = hook.get("additional_dependencies", [])
                assert not any(tool in d for d in deps), hook["id"]
    lock = (_ROOT / "uv.lock").read_text()
    for tool in _LOCKED_TOOLS:
        assert f'\nname = "{tool}"\n' in lock, tool
    # The header names the two hooks that do write, and both are there.
    header = (_ROOT / ".pre-commit-config.yaml").read_text().split("\nrepos:\n")[0]
    for writer in _WRITERS:
        assert f"`{writer}`" in header and writer in _hooks(), writer


def test_the_ruff_hook_reports_a_finding_and_rewrites_nothing(tmp_path: Path) -> None:
    """The hook's entry, run as pre-commit runs it (from the root, the file
    names after it), fails on a fixable finding and leaves the file as it
    was, by the ruff find_tool resolves."""
    hook = _hooks()["ruff-check"]
    assert hook["language"] == "system"
    assert "find_tool ruff" in hook["entry"]
    bad = tmp_path / "bad.py"
    bad.write_text("import os\n")
    run = subprocess.run(
        [*shlex.split(hook["entry"]), "--isolated", str(bad)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert "F401" in run.stdout
    assert bad.read_text() == "import os\n"


def test_the_kernel_source_extensions_are_one_list() -> None:
    """devtools/format.sh's KERNEL_EXTS is the list; .editorconfig, the
    hooks' `files:` and CI's `lint` globs name the same extensions, with
    `.cpp` (experimental/'s host programs) beside it where a check reads
    those too, and nothing of the retired module tree's."""
    exts = _kernel_exts()
    assert exts == ["cu", "cuh", "h"]
    editorconfig = (_ROOT / ".editorconfig").read_text()
    assert f"[*.{{{','.join(exts)}}}]\n" in editorconfig
    hooks = _hooks()
    kernel, with_cpp = "|".join(exts), "|".join(["cpp", *exts])
    assert hooks["shared-mem"]["files"] == rf"\.({kernel})$"
    assert hooks["int-types"]["files"] == rf"\.({with_cpp})$"
    assert hooks["ceil-div"]["files"] == rf"\.({with_cpp})$"
    assert hooks["kernel-style"]["files"] == rf"\.({kernel})$"
    assert hooks["kernel-style"]["exclude"] == "^experimental/"
    assert hooks["format"]["files"] == rf"\.({with_cpp}|py)$"
    lint = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    lint = lint.split("\n  lint:\n", 1)[1].split("\n  link-free:\n", 1)[0]
    globs = {
        name: re.findall(
            r"'\*\.(\w+)'",
            lint.split(f"name: {name}\n", 1)[1].split("\n      - ", 1)[0],
        )
        for name in ("int-types", "shared-mem", "ceil-div", "kernel-style")
    }
    assert globs == {
        "int-types": ["cpp", *exts],
        "shared-mem": exts,
        "ceil-div": ["cpp", *exts],
        "kernel-style": exts,
    }
    for path in (".editorconfig", ".pre-commit-config.yaml", "devtools/format.sh"):
        text = (_ROOT / path).read_text()
        assert not re.search(r"\b(cppm|hpp)\b", text), path
