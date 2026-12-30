"""What a change outside every crate selects (docs/testing.md, "Selection:
the workspace graph is the selection graph"): `clippy.toml` no crate that
links, `tests/data/` the members whose sources reach it, `Cargo.lock` the
members whose tree holds a package the change moved, and every member
where that cannot be told. Over planted trees and the checkout's sources;
nothing here builds, runs cargo or needs a GPU."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import test_test_py

gates = test_test_py.gates
_ROOT = test_test_py._ROOT

# A planted workspace: `leaf` is under fb-b alone, `base` under every
# member, and fb-c depends on fb-b.
_MEMBERS = {"fb-a": "a", "fb-b": "b/gpu", "fb-c": "c", "fb-d": "d"}
_DEPS = {
    "fb-a": ["base"],
    "fb-b": ["leaf", "base"],
    "fb-c": ["fb-b"],
    "fb-d": ["mid"],
    "mid": ["base"],
    "leaf": [],
    "base": [],
}
_VERSIONS = {"leaf": "1.0.0", "base": "0.3.0", "mid": "2.1.0"}


def _meta(root: Path) -> dict:
    return {
        "workspace_root": str(root),
        "workspace_members": list(_MEMBERS),
        "packages": [
            {
                "name": name,
                "id": name,
                "version": _VERSIONS.get(name, "0.0.0"),
                "manifest_path": f"{root}/{_MEMBERS.get(name, 'vendor')}/Cargo.toml",
            }
            for name in _DEPS
        ],
        "resolve": {
            "nodes": [
                {"id": name, "deps": [{"pkg": d} for d in deps]}
                for name, deps in _DEPS.items()
            ]
        },
    }


def _lock(**versions: str) -> str:
    """The planted workspace's lock, a package's version replaced by name."""
    out = ["version = 4", ""]
    for name, deps in _DEPS.items():
        version = versions.get(name, _VERSIONS.get(name, "0.0.0"))
        out += ["[[package]]", f'name = "{name}"', f'version = "{version}"']
        if deps:
            out.append("dependencies = [" + ", ".join(f'"{d}"' for d in deps) + "]")
        out.append("")
    return "\n".join(out)


def _changed(*packages: str) -> list[str]:
    files = gates.ChangedFiles(["Cargo.lock"])
    files.lock = frozenset(packages)
    return files


# --- clippy.toml --------------------------------------------------------------


def test_clippy_toml_selects_no_crate_that_links() -> None:
    # It fires the gate, as docs/ does, and selects the one member whose
    # tests read it, which tier 3 runs.
    meta = test_test_py._META
    assert gates.tier4_fires(["clippy.toml"])
    assert gates.affected_crates(["clippy.toml"], meta) == {"fb-doc-check"}
    # A member's own clippy.toml lies in its crate, and selects it.
    assert "fb-steps" in gates.affected_crates(["steps/clippy.toml"], meta)


# --- Cargo.lock ---------------------------------------------------------------


def test_a_lock_change_names_the_packages_it_moved() -> None:
    old = _lock()
    assert gates.lock_changes(old, old) == frozenset()
    assert gates.lock_changes(old, _lock(leaf="1.0.1")) == {"leaf 1.0.1"}
    # A dependency added to an entry moves that entry.
    grown = old.replace('dependencies = ["mid"]', 'dependencies = ["mid", "leaf"]')
    assert gates.lock_changes(old, grown) == {"fb-d 0.0.0"}
    # What cannot be told package by package selects everything: the lock's
    # own version, a text that is no lock, a package dropped and no entry
    # altered.
    assert gates.lock_changes(old, old.replace("version = 4", "version = 5")) is None
    assert gates.lock_changes(old, "// edited\n") is None
    dropped = old[: old.index('[[package]]\nname = "leaf"')]
    assert gates.lock_changes(old, dropped) is None


def test_a_lock_change_selects_the_members_whose_tree_holds_the_package(
    tmp_path: Path,
) -> None:
    meta = _meta(tmp_path)
    every = set(_MEMBERS)
    # A list that does not carry what moved selects every member.
    assert gates.affected_crates(["Cargo.lock"], meta) == every
    # leaf is fb-b's, and fb-c's through it; mid is fb-d's alone.
    assert gates.affected_crates(_changed("leaf 1.0.1"), meta) == every
    assert gates.affected_crates(_changed("leaf 1.0.0"), meta) == {"fb-b", "fb-c"}
    assert gates.affected_crates(_changed("mid 2.1.0"), meta) == {"fb-d"}
    assert gates.affected_crates(_changed(), meta) == set()
    # A package of every member's tree still selects every member.
    assert gates.affected_crates(_changed("base 0.3.0"), meta) == every
    # A member's own entry selects it and its dependents.
    assert gates.affected_crates(_changed("fb-b 0.0.0"), meta) == {"fb-b", "fb-c"}


@pytest.fixture
def planted(tmp_path: Path) -> Path:
    """A repository holding the planted workspace's lock on main, cloned
    from an origin so that origin/main is its base."""
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    test_test_py._git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    test_test_py._git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "Cargo.lock").write_text(_lock())
    test_test_py._git(work, "add", "-A")
    test_test_py._git(work, "commit", "-q", "-m", "base")
    test_test_py._git(work, "push", "-q", "origin", "HEAD:main")
    test_test_py._git(work, "checkout", "-q", "-b", "topic")
    return work


def _push_env(work: Path) -> dict[str, str]:
    return test_test_py._clean_env(
        PRE_COMMIT="1",
        PRE_COMMIT_FROM_REF=test_test_py._git(work, "rev-parse", "origin/main"),
        PRE_COMMIT_TO_REF=test_test_py._git(work, "rev-parse", "HEAD"),
        GIT_DIR="/nowhere",
    )


def test_a_pushed_lock_change_is_read_from_the_range(planted: Path) -> None:
    (planted / "Cargo.lock").write_text(_lock(leaf="1.0.1"))
    test_test_py._git(planted, "commit", "-q", "-a", "-m", "leaf moves")
    # The tree's file is not the pushed head's: the push reads the head.
    (planted / "Cargo.lock").write_text(_lock(base="0.4.0"))
    files = gates.changed_files(_push_env(planted), planted)
    assert files == ["Cargo.lock"]
    assert files.lock == {"leaf 1.0.1"}
    meta = _meta(planted)
    meta["packages"][list(_DEPS).index("leaf")]["version"] = "1.0.1"
    assert gates.affected_crates(files, meta) == {"fb-b", "fb-c"}


def test_a_lock_change_by_hand_is_read_from_the_tree(planted: Path) -> None:
    (planted / "Cargo.lock").write_text(_lock(base="0.4.0"))
    files = gates.changed_files(test_test_py._clean_env(), planted)
    assert files == ["Cargo.lock"]
    assert files.lock == {"base 0.4.0"}
    meta = _meta(planted)
    meta["packages"][list(_DEPS).index("base")]["version"] = "0.4.0"
    assert gates.affected_crates(files, meta) == set(_MEMBERS)


def test_a_lock_with_no_base_selects_every_member(planted: Path) -> None:
    # The lock is new in the range: there is no old one to tell it from.
    test_test_py._git(planted, "rm", "-q", "Cargo.lock")
    test_test_py._git(planted, "commit", "-q", "-m", "no lock")
    test_test_py._git(planted, "push", "-q", "origin", "HEAD:main")
    (planted / "Cargo.lock").write_text(_lock())
    test_test_py._git(planted, "add", "-A")
    test_test_py._git(planted, "commit", "-q", "-m", "a lock")
    files = gates.changed_files(_push_env(planted), planted)
    assert files == ["Cargo.lock"] and files.lock is None
    assert gates.affected_crates(files, _meta(planted)) == set(_MEMBERS)


# --- tests/data/ --------------------------------------------------------------


def _plant(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


_JOIN = 'Path::new(env!("CARGO_MANIFEST_DIR")).join'
# data_readers' answer for fb-d: read by its tests alone, or by its library.
_TESTS = {"fb-d": False}
_LIBRARY = {"fb-d": True}


def test_shared_data_selects_the_members_that_reach_it(tmp_path: Path) -> None:
    _plant(
        tmp_path,
        {
            "tests/data/h2o.xyz": "3\n",
            # fb-a reads its own data alone.
            "a/tests/data/own.json": "{}\n",
            "a/tests/t.rs": f'let d = {_JOIN}("tests/data/own.json");\n',
            # fb-b's integration test reads the shared data: fb-b alone.
            "b/gpu/tests/t.rs": f'let d = {_JOIN}("../../tests/data");\n',
            "c/src/lib.rs": "pub fn f() {}\n",
            "d/src/lib.rs": "pub fn f() {}\n",
        },
    )
    meta = _meta(tmp_path)
    assert gates.data_readers(tmp_path, gates.member_dirs(meta)) == {"fb-b": False}
    assert gates.affected_crates(["tests/data/h2o.xyz"], meta) == {"fb-b"}
    assert gates.affected_crates(["tests/data/new/x.json"], meta) == {"fb-b"}
    # Its library reads it: the members that depend on fb-b do, through it.
    _plant(tmp_path, {"b/gpu/src/testing.rs": f'let d = {_JOIN}("../../tests/data");'})
    assert gates.affected_crates(["tests/data/h2o.xyz"], meta) == {"fb-b", "fb-c"}


@pytest.mark.parametrize(
    "rel, text, readers",
    [
        # From the member's directory, the file's, and its own tests/data/.
        ("d/tests/t.rs", f'{_JOIN}("../tests/data/h2o.xyz")', _TESTS),
        ("d/src/x_tests.rs", 'include_str!("../../tests/data/h2o.xyz")', _LIBRARY),
        ("d/tests/data/run.toml", 'xyz = "../../../tests/data/h2o.xyz"', _TESTS),
        ("d/tests/t.rs", 'common::data("../../..").join("b")', _TESTS),
        # The workspace root, and a path from it.
        ("d/tests/t.rs", 'concat!(env!("CARGO_MANIFEST_DIR"), "/..")', _TESTS),
        ("d/tests/t.rs", 'read("tests/data/h2o.xyz")', _TESTS),
        ("d/tests/t.rs", 'd.ancestors(); format!("{}/tests/data/{f}", r)', _TESTS),
        ("d/tests/t.rs", 'format!("{}/../tests/data/sub/e.json", m)', _TESTS),
        # A doc example runs in the member's own tests.
        ("d/src/lib.rs", f'//! let d = {_JOIN}("../tests/data");', _TESTS),
        (
            "d/src/lib.rs",
            f'#[cfg(test)]\nmod t {{ {_JOIN}("../tests/data"); }}',
            _TESTS,
        ),
        ("d/src/lib.rs", f'pub fn data() {{ {_JOIN}("../tests/data") }}', _LIBRARY),
    ],
)
def test_each_spelling_of_the_shared_data_is_read(
    tmp_path: Path, rel: str, text: str, readers: dict[str, bool]
) -> None:
    _plant(tmp_path, {"tests/data/h2o.xyz": "3\n", rel: text + "\n"})
    dirs = gates.member_dirs(_meta(tmp_path))
    assert gates.data_readers(tmp_path, dirs) == readers


@pytest.mark.parametrize(
    "rel, text",
    [
        ("d/tests/t.rs", f'{_JOIN}("tests/data/own.json")'),
        ("d/tests/t.rs", 'format!("{}/tests/data/{name}", m)'),
        ("d/tests/t.rs", 'root().join("d/tests/data")'),
        ("d/tests/t.rs", f'{_JOIN}("../a/src"); let r = 0..n; let s = &v[..];'),
        ("d/tests/t.rs", "//! Reads `tests/data/h2o.xyz`'s twin, not the file."),
        ("d/notes.md", "../tests/data/h2o.xyz"),
    ],
)
def test_a_members_own_data_is_not_the_shared_data(
    tmp_path: Path, rel: str, text: str
) -> None:
    _plant(
        tmp_path,
        {
            "tests/data/h2o.xyz": "3\n",
            "d/tests/data/own.json": "{}\n",
            "a/src/lib.rs": "\n",
            rel: text + "\n",
        },
    )
    assert gates.data_readers(tmp_path, gates.member_dirs(_meta(tmp_path))) == {}


def test_a_test_only_module_is_no_dependents_reader(tmp_path: Path) -> None:
    _plant(
        tmp_path,
        {
            "b/gpu/src/lib.rs": "mod build;\n#[cfg(test)]\nmod build_tests;\n",
            "b/gpu/src/build_tests.rs": f'let d = {_JOIN}("../../tests/data");\n',
        },
    )
    dirs = gates.member_dirs(_meta(tmp_path))
    assert gates.data_readers(tmp_path, dirs) == {"fb-b": False}
    _plant(tmp_path, {"b/gpu/src/lib.rs": "mod build;\nmod build_tests;\n"})
    assert gates.data_readers(tmp_path, dirs) == {"fb-b": True}


# --- the checkout's own readers ------------------------------------------------


def _member_dirs(root: Path) -> dict[str, str]:
    """member_dirs' map read from the manifests, with no cargo."""
    members = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]
    return {
        f"{m}/": tomllib.loads((root / m / "Cargo.toml").read_text())["package"]["name"]
        for m in members
    }


def unnamed_readers(root: Path, dirs: dict[str, str], readers: set[str]) -> list[str]:
    """The members outside `readers` a source of which names a file of the
    shared data that the member holds no file of that name of: a second
    reading of the tree, by name where data_readers reads by path."""
    shared = {
        p.name for p in (root / "tests" / "data").rglob("*") if p.suffix != ".md"
    } - {"README.md"}
    names = re.compile(r"[\w.-]+")
    found = []
    for top, member in sorted(dirs.items()):
        if member in readers:
            continue
        nested = [d for d in dirs if d != top and d.startswith(top)]
        files = [
            p
            for p in (root / top).rglob("*")
            if p.is_file()
            and "target" not in p.parts
            and not any(p.relative_to(root).as_posix().startswith(d) for d in nested)
        ]
        own = {p.name for p in files}
        for p in files:
            if p.suffix not in (".rs", ".toml"):
                continue
            named = set(names.findall(p.read_text())) & shared - own
            if named:
                rel = p.relative_to(root)
                found.append(f"{member}: {rel} names {sorted(named)}")
    return found


def test_no_member_names_shared_data_it_is_not_selected_by() -> None:
    dirs = _member_dirs(_ROOT)
    readers = gates.data_readers(_ROOT, dirs)
    assert not unnamed_readers(_ROOT, dirs, set(readers)), (
        "a member reads tests/data/ in a way devtools/testpy/selection.py's"
        " data_readers does not see, so a change there would not select it"
    )
    # The narrowing is real: the step crate reads the geometries, and a
    # member with fixtures of its own alone is not selected.
    assert "fb-steps" in readers and "fb-integrals" in readers
    assert not {"fb-core-gpu", "fb-recipes", "fb-cc"} & set(readers)


def test_a_reader_the_paths_do_not_show_is_found_by_name(tmp_path: Path) -> None:
    # The negative control: a member reading the shared data through a
    # path it is handed, which no spelling of its sources shows.
    _plant(
        tmp_path,
        {
            "tests/data/gly5.xyz": "5\n",
            "a/tests/t.rs": 'let d = env::var("DATA").unwrap() + "/gly5.xyz";\n',
            "d/tests/data/gly5.xyz": "5\n",
            "d/tests/t.rs": f'let d = {_JOIN}("tests/data/gly5.xyz");\n',
        },
    )
    dirs = gates.member_dirs(_meta(tmp_path))
    readers = gates.data_readers(tmp_path, dirs)
    assert readers == {}
    assert unnamed_readers(tmp_path, dirs, set(readers)) == [
        "fb-a: a/tests/t.rs names ['gly5.xyz']"
    ]
