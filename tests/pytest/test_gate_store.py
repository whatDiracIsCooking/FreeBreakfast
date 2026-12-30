"""The push gate's store of passes (docs/testing.md "Gates"): each
crate's key over a scratch repository, which moves with its closure, the
lockfile and a kernel source and holds for an unrelated crate; tier 4 over
test_test_py's stand-in cargo, which stores a pass and nothing else, and
answers the next run from it; and the gate's line and status for a crate
the store answered. Nothing here builds or needs a GPU."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# test_test_py's stand-in cargo and card, and the test.py they drive.
harness = _load("test_test_py_for_gate_store", _ROOT / "tests/pytest/test_test_py.py")
gates = harness.gates

# Without the caller's GIT_*: the pre-push hook exports GIT_DIR.
_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))}
_CONTEXT = {"backend": "cuda", "card": "NVIDIA GeForce RTX 3080", "driver": "580"}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        env=_ENV,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit(root: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _git(root, "add", "-A")
    _git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "--allow-empty",
        "-qm",
        "x",
    )
    return _git(root, "rev-parse", "HEAD")


# The scratch workspace's lock: `leaf` is under fb-mp2 alone.
_LOCK = """version = 4

[[package]]
name = "fb-doc-check"
version = "0.1.0"

[[package]]
name = "fb-mp2"
version = "0.1.0"
dependencies = ["leaf"]

[[package]]
name = "fb-recipes"
version = "0.1.0"

[[package]]
name = "fb-scf"
version = "0.1.0"
dependencies = ["fb-recipes"]

[[package]]
name = "leaf"
version = "1.0.0"
checksum = "aa"
"""


def _meta(root: Path) -> dict:
    """fb-scf depends on fb-recipes, whose kernels are recipes/kernels/,
    and its tests read the shared tests/data/; fb-mp2 depends on neither,
    and on the registry's `leaf`; fb-doc-check reads docs/."""
    members = {
        "fb-recipes": ("recipes/gpu", []),
        "fb-scf": ("scf/gpu", ["fb-recipes"]),
        "fb-mp2": ("mp2/gpu", ["leaf"]),
        "fb-doc-check": ("doc_check", []),
    }
    packages = members | {"leaf": ("vendor/leaf", [])}
    return {
        "packages": [
            {
                "name": n,
                "id": n,
                "version": "1.0.0" if n == "leaf" else "0.1.0",
                "manifest_path": f"{root}/{d}/Cargo.toml",
            }
            for n, (d, _) in packages.items()
        ],
        "workspace_members": list(members),
        "workspace_root": str(root),
        "resolve": {
            "nodes": [
                {"id": n, "deps": [{"pkg": p} for p in deps]}
                for n, (_, deps) in packages.items()
            ]
        },
    }


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _commit(
        root,
        {
            "Cargo.toml": "[workspace]\n",
            "Cargo.lock": _LOCK,
            "clippy.toml": "too-many-lines-threshold = 100\n",
            "tests/data/h2o.xyz": "3\n",
            "recipes/gpu/src/lib.rs": "// recipes\n",
            "recipes/kernels/k.cu": "// kernel\n",
            "scf/gpu/src/lib.rs": "// scf\n",
            "scf/gpu/tests/t.rs": 'let d = m.join("../../tests/data");\n',
            "mp2/gpu/src/lib.rs": "// mp2\n",
            "doc_check/src/lib.rs": "// docs\n",
            "docs/testing.md": "# Testing\n",
            "tests/pytest/test_x.py": "# python\n",
        },
    )
    monkeypatch.setattr(gates, "cargo_query", lambda *_a: json.dumps(_meta(root)))
    return root


def _keys(root: Path, commit: str, context: dict = _CONTEXT) -> dict[str, str]:
    return gates.gate_keys(["fb-scf", "fb-mp2"], commit, context, root)


@pytest.mark.parametrize(
    "edit, moves",
    [
        ("recipes/gpu/src/lib.rs", {"fb-scf"}),  # in fb-scf's closure
        ("recipes/kernels/k.cu", {"fb-scf"}),  # the kernels fb-recipes links
        ("scf/gpu/src/lib.rs", {"fb-scf"}),
        ("mp2/gpu/src/lib.rs", {"fb-mp2"}),  # unrelated to fb-scf
        ("Cargo.lock", {"fb-scf", "fb-mp2"}),  # no lock: the whole file's
        ("Cargo.toml", {"fb-scf", "fb-mp2"}),
        ("clippy.toml", set()),  # no test binary's; cargo-lint's
        ("tests/data/h2o.xyz", {"fb-scf"}),  # fb-scf's tests read it
        ("docs/testing.md", set()),  # fb-doc-check's alone
        ("tests/pytest/test_x.py", set()),  # no workspace path
    ],
)
def test_the_key_moves_with_the_closure_and_holds_for_an_unrelated_crate(
    scratch: Path, edit: str, moves: set[str]
) -> None:
    before = _keys(scratch, _commit(scratch, {}))
    after = _keys(scratch, _commit(scratch, {edit: "// edited\n"}))
    assert {c for c in before if before[c] != after[c]} == moves


@pytest.mark.parametrize(
    "old, new, moves",
    [
        # A package of fb-mp2's tree alone: another checksum, another version.
        ('checksum = "aa"', 'checksum = "bb"', {"fb-mp2"}),
        # A member's entry: its own key, and its dependent's.
        (
            'name = "fb-recipes"\nversion = "0.1.0"',
            'name = "fb-recipes"\nversion = "0.1.0"\ndependencies = ["fb-scf"]',
            {"fb-scf"},
        ),
        # Outside the packages: every member's.
        ("version = 4", "version = 5", {"fb-scf", "fb-mp2"}),
        # A package the checkout's graph does not hold: the whole file's.
        ('name = "leaf"', 'name = "twig"', {"fb-scf", "fb-mp2"}),
    ],
)
def test_a_lock_change_moves_the_keys_of_the_crates_it_reaches(
    scratch: Path, old: str, new: str, moves: set[str]
) -> None:
    assert old in _LOCK
    before = _keys(scratch, _commit(scratch, {}))
    after = _keys(scratch, _commit(scratch, {"Cargo.lock": _LOCK.replace(old, new)}))
    assert {c for c in before if before[c] != after[c]} == moves


def test_the_key_moves_with_the_card_and_holds_for_a_message_only_amend(
    scratch: Path,
) -> None:
    head = _git(scratch, "rev-parse", "HEAD")
    before = _keys(scratch, head)
    _git(
        scratch,
        *("-c", "user.name=t", "-c", "user.email=t@t"),
        *("commit", "--amend", "-qm", "another message"),
    )
    amended = _git(scratch, "rev-parse", "HEAD")
    assert amended != head
    assert _keys(scratch, amended) == before
    other = dict(_CONTEXT, card="AMD Radeon RX 9070")
    assert all(
        a != b
        for a, b in zip(
            _keys(scratch, amended, other).values(), before.values(), strict=True
        )
    )


def test_a_submodules_checked_out_commit_is_in_every_key(
    scratch: Path,
) -> None:
    sub = scratch.parent / "sub"
    sub.mkdir()
    _git(sub, "init", "-q")
    first = _commit(sub, {"a": "1\n"})
    _git(
        scratch,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "deps/Sub",
    )
    head = _commit(scratch, {})
    before = _keys(scratch, head)
    _commit(scratch / "deps" / "Sub", {"a": "2\n"})
    after = _keys(scratch, head)
    assert first != _git(scratch / "deps" / "Sub", "rev-parse", "HEAD")
    assert all(before[c] != after[c] for c in before)


# --- tier 4 with the store ---------------------------------------------------


@pytest.fixture
def fake_cargo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """test_test_py's stand-in cargo first on PATH, and a store in
    tmp_path keyed by crate name alone."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{harness._FAKE_CARGO}")
    cargo.chmod(0o755)
    cmake = bindir / "cmake"
    cmake.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n")
    cmake.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "Card", harness._HeldCard)
    monkeypatch.setattr(gates, "gate_store", lambda: tmp_path / "store")
    monkeypatch.setattr(gates, "gate_context", lambda *_a, **_k: _CONTEXT)
    monkeypatch.setattr(
        gates, "gate_keys", lambda crates, *_a: {c: f"key-{c}" for c in crates}
    )
    return calls


_SHA = "0123456789abcdef0123456789abcdef01234567"


def _gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, devices: int = 1
) -> tuple[int, list[str], dict]:
    """cargo_tier4 with the store at _SHA: (status, its test runs, stats)."""
    seen = f"{devices} device(s) visible" if devices else "no device visible: why"
    monkeypatch.setattr(gates, "device_probe", lambda _build: (devices, seen))
    calls = Path(os.environ["FAKE_CARGO_LOG"])
    calls.write_text("")
    result = gates.cargo_tier4(
        "push",
        {"GPU_HIP_PRESETS": "hip"},
        "hip",
        ["core/wwr/src/lib.rs"],
        "4",
        tmp_path / "t4.log",
        gates.Tier4Options(stats=True, store_commit=_SHA),
    )
    rc, stats = result.rc, result.stats
    runs = [c for c in calls.read_text().splitlines() if c.startswith("test")]
    return rc, runs, stats


def test_a_pass_is_stored_and_answers_the_next_run_with_no_test(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, runs, _ = _gate(monkeypatch, tmp_path)
    assert rc == 0 and runs
    entry = json.loads((tmp_path / "store" / "key-fb-core-wwr.json").read_text())
    assert entry["commit"] == _SHA and entry["crate"] == "fb-core-wwr"
    assert (entry["passed"], entry["ignored"]) == (2, 0)
    capsys.readouterr()
    rc, runs, stats = _gate(monkeypatch, tmp_path)
    assert rc == 0
    assert runs == []
    out = capsys.readouterr().out
    assert "fb-core-wwr answered from the store: its inputs passed at 0123456789ab" in (
        out
    )
    assert "every crate answered from the store -- no test run" in out
    assert stats["cached"] == {"fb-core-wwr": entry}
    # Its record's run: no crate ran, the one answered is named.
    assert stats["tier4"] == {
        "crates": [],
        "path": "core/wwr/src/lib.rs",
        "seconds": 0.0,
        "binaries": [],
        "skipped": [],
        "cached": [
            {
                "crate": "fb-core-wwr",
                "commit": _SHA,
                "date": entry["date"],
                "passed": 2,
                "ignored": 0,
            }
        ],
    }


def test_a_pass_is_stored_under_its_key_as_the_build_left_it(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first build configures the CMake project after the lookup, so the
    toolchain the key reads changes under the run: the pass is stored
    under the key read after it, which the next run looks up."""
    reads = iter(range(10))
    monkeypatch.setattr(gates, "gate_context", lambda *_a, **_k: {"read": next(reads)})
    monkeypatch.setattr(
        gates,
        "gate_keys",
        lambda crates, _c, ctx: {c: f"key-{c}-{ctx['read']}" for c in crates},
    )
    rc, _, _ = _gate(monkeypatch, tmp_path)
    assert rc == 0
    stored = sorted(p.name for p in (tmp_path / "store").glob("*.json"))
    assert stored == ["key-fb-core-wwr-1.json"]


def test_a_partial_hit_runs_only_the_crates_the_store_cannot_answer(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gates, "tier4_crates", lambda _f: ["fb-core-wwr", "fb-scf"])
    (tmp_path / "store").mkdir()
    entry = {"crate": "fb-scf", "commit": _SHA, "date": gates.utc_now()}
    entry |= {"passed": 7, "ignored": 0}
    (tmp_path / "store" / "key-fb-scf.json").write_text(json.dumps(entry))
    rc, runs, stats = _gate(monkeypatch, tmp_path)
    assert rc == 0
    assert all("-p fb-core-wwr" in r and "fb-scf" not in r for r in runs)
    assert stats["tier4"]["crates"] == ["fb-core-wwr"]
    assert list(stats["cached"]) == ["fb-scf"]
    assert [(c["crate"], c["passed"]) for c in stats["tier4"]["cached"]] == [
        ("fb-scf", 7)
    ]


def test_a_failure_stores_nothing(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_CARGO_TIER4_RC", "101")
    rc, _, _ = _gate(monkeypatch, tmp_path)
    assert rc == 101
    assert not list((tmp_path / "store").glob("*.json"))


def test_a_run_with_no_device_stores_nothing(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, _, _ = _gate(monkeypatch, tmp_path, devices=0)
    assert rc == 0
    assert "not stored: no device was visible" in capsys.readouterr().out
    assert not list((tmp_path / "store").glob("*.json"))


def test_an_expired_entry_is_not_used_and_is_swept(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "store"
    store.mkdir()
    old = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ",
        time.gmtime(time.time() - (gates.GATE_STORE_DAYS + 1) * 86400),
    )
    entry = {"crate": "fb-core-wwr", "commit": _SHA, "date": old}
    (store / "key-fb-core-wwr.json").write_text(json.dumps(entry | {"passed": 1}))
    (store / "key-gone.json").write_text(json.dumps(entry | {"crate": "gone"}))
    rc, runs, stats = _gate(monkeypatch, tmp_path)
    assert rc == 0 and runs
    assert "cached" not in stats
    fresh = json.loads((store / "key-fb-core-wwr.json").read_text())
    assert fresh["date"] != old
    assert not (store / "key-gone.json").exists()


def test_a_store_that_cannot_be_read_runs_the_tests(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_card(*_a, **_k):
        raise ValueError("the vendor tool cannot name the card")

    monkeypatch.setattr(gates, "gate_context", no_card)
    rc, runs, _ = _gate(monkeypatch, tmp_path)
    assert rc == 0 and runs
    assert "the store answers nothing: the vendor tool cannot name the card" in (
        capsys.readouterr().out
    )


# --- the gate's line and status --------------------------------------------


@pytest.mark.parametrize(
    "argv, env, why",
    [
        (["push", "--no-cache"], {}, "--no-cache"),
        (["push"], {"FB_GATE_CACHE": "0"}, "FB_GATE_CACHE=0"),
    ],
)
def test_the_escape_hatches_read_no_store(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], env: dict, why: str
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert gates.store_commit(gates.parse(argv)) == (None, why)


def test_an_uncommitted_workspace_path_reads_no_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FB_GATE_CACHE", raising=False)
    monkeypatch.setattr(gates, "_dirty_files", lambda *_a: ["scf/gpu/src/lib.rs"])
    assert gates.store_commit(gates.parse(["push"])) == (
        None,
        "scf/gpu/src/lib.rs is uncommitted",
    )


def test_the_nightly_and_pr_never_read_the_store() -> None:
    """Only push passes store_commit to cargo_tier4."""
    text = "".join(p.read_text() for p in (_ROOT / "devtools/testpy").glob("*.py"))
    assert text.count("store_commit=") == 1
    push = text.split("def push_tier4(")[1].split("\ndef ")[0]
    assert "store_commit=commit" in push


def test_a_cached_push_posts_success_naming_the_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gates, "tier4_crates", lambda _f: ["fb-scf"])
    entry = {"crate": "fb-scf", "commit": _SHA, "date": "2026-12-11T00:00:00Z"}
    stats = {"cached": {"fb-scf": entry | {"passed": 21, "ignored": 1}}}
    status = gates.gate_status(
        {}, "hip", _SHA, "", ["scf/gpu/src/lib.rs"], gates.Tier4Result(0, stats=stats)
    )
    assert status == (
        "success",
        "hip: fb-scf: cached from 0123456789ab: 21 passed, 1 ignored",
    )
