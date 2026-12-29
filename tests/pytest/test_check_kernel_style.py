"""devtools/check-kernel-style.py: what each rule flags, and what it leaves.

The checker is the only gate on seven rules of docs/style.md's kernel half,
so each rule has a failing snippet and a passing one, and its pattern inside
a comment and inside a string literal, which are no findings. The exemption
table is held too: an entry whose file is gone fails the run.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "devtools" / "check-kernel-style.py"
_spec = importlib.util.spec_from_file_location("check_kernel_style", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

_IN_DEVICE = "namespace free_breakfast::device {\nnamespace {\n%s\n}\n}\n"

# rule -> (suffix, failing sources, passing sources). A failing source holds
# exactly one finding, of its rule.
_CASES: dict[str, tuple[str, list[str], list[str]]] = {
    "launch-status": (
        ".cu",
        [
            "return static_cast<fb_launch_status>(wwr_get_last_error());",
            "const auto raw = wwr_get_last_error ();",
        ],
        ["return launched();", "return free_breakfast::device::launched();"],
    ),
    "packed-triangle": (
        ".cu",
        [
            "const int64_t total = (n * (n + 1)) / 2;",
            "const int64_t total = n * (n + 1) / 2;",
            "const int64_t total = (n + 1) * n / 2;",
            "auto t = static_cast<int64_t>(a) * (a + 1) / 2;",
            "auto t = static_cast<size_t>(n) * static_cast<size_t>(n + 1) / 2;",
            "auto t = int64_t{n_ao} * (int64_t{n_ao} + 1) / 2;",
            "auto t = ((n + 1) * static_cast<int64_t>(n)) / 2;",
            "constexpr int32_t kPacked = kBlock * (kBlock + 1) / 2;",
        ],
        [
            "const int64_t total = math::triangle_len(n);",
            "const int64_t at = math::lower_index(p, q);",
            "const int32_t mid = lo + ((hi - lo + 1) / 2);",
            "static_assert((kOrder + 1) / 2 <= kLanes);",
            "auto t = n * (m + 1) / 2;",
            "auto t = n * (n + 1) / 4;",
            "auto t = n * (n + 2) / 2;",
            "auto bytes = (kMax + 1) * kMax * sizeof(double);",
        ],
    ),
    "using-namespace": (
        ".cu",
        ["using namespace free_breakfast;", "  using  namespace a::b;"],
        [
            "using free_breakfast::device::block_reduce;",
            "namespace cg = cooperative_groups;",
        ],
    ),
    "block-comment": (
        ".h",
        ["/* The header. */\n#pragma once", "/** @brief x */", "f(); /* why */"],
        ["// The header.\n#pragma once", "/// The brief.\nvoid f(void);"],
    ),
    "brief": (
        ".h",
        [
            "///\n/// Detail first.\nvoid f(void);",
            "/// @param n the count\nvoid f(int32_t n);",
            "/// @brief A plain-C header's brief is its first line.\nvoid f(void);",
            "/// First.\n///\n/// @brief Tagged late.\ntypedef int32_t fb_t;",
        ],
        [
            "/// The first line is the brief.\n///\n/// Detail.\nvoid f(void);",
            "/// Success.\n#define FB_OK ((fb_t)0)",
            "namespace a {\n/// @brief Tagged, in a header that never crosses.\n"
            "void f();\n}",
            "/// @file\n/// @brief The file's own block is above no declaration.\n\n"
            "#pragma once",
            "///\n/// A block above a blank line documents nothing.\n\nvoid f(void);",
        ],
    ),
    "four-warps-alias": (
        ".cu",
        [
            "constexpr uint32_t kCiBlock = kFourWarps;",
            "constexpr auto kBlock = free_breakfast::kFourWarps;",
            "constexpr int32_t kThreads = static_cast<int32_t>(kFourWarps);",
            "inline constexpr uint32_t kB = kFourWarps ;",
        ],
        [
            "constexpr int64_t kWarps = kFourWarps / kWarpSize;",
            "constexpr int64_t kTile = int64_t{kMaxBlocksX} * int64_t{kFourWarps};",
            "const uint32_t block = kFourWarps;",
            "kernel<<<blocks, kFourWarps, 0, on>>>(n);",
        ],
    ),
    "device-namespace": (
        ".cu",
        [
            "namespace {\n__global__ void k() {}\n}",
            "__global__ void k() {}",
            "namespace free_breakfast::device {\n}\n__global__ void k() {}",
            "namespace free_breakfast::ci {\nnamespace {\n__global__ void k() {}\n}\n}",
        ],
        [
            _IN_DEVICE % "__global__ void k() {}",
            _IN_DEVICE % "struct S {\n  int32_t a;\n};\n__global__ void k() {}",
            "namespace free_breakfast::ci::device {\n__global__ void k() {}\n}",
            "namespace free_breakfast {\nnamespace device {\n"
            "__global__ void k() {}\n}\n}",
        ],
    ),
}

# Each rule's pattern as prose; `block-comment`'s cannot sit in a block
# comment, which is the finding itself.
_PROSE = {
    "launch-status": "wwr_get_last_error()",
    "packed-triangle": "n * (n + 1) / 2",
    "using-namespace": "using namespace free_breakfast;",
    "block-comment": "/* a comment */",
    "brief": "///\n/// @param n",
    "four-warps-alias": "constexpr uint32_t kCiBlock = kFourWarps;",
    "device-namespace": "__global__ void k() {}",
}


def _params(which: int) -> list:
    return [
        pytest.param(rule, suffix, source, id=f"{rule}-{index}")
        for rule, case in _CASES.items()
        for suffix in [case[0]]
        for index, source in enumerate(case[which])
    ]


def rules(source: str, suffix: str) -> list[str]:
    return [rule for _, _, rule in check.find_violations(source, suffix)]


def test_every_rule_has_its_cases() -> None:
    assert set(_CASES) == set(check.MESSAGES) == set(_PROSE)


@pytest.mark.parametrize(("rule", "suffix", "source"), _params(1))
def test_flags_the_rule(rule: str, suffix: str, source: str) -> None:
    assert rules(source, suffix) == [rule]


@pytest.mark.parametrize(("rule", "suffix", "source"), _params(2))
def test_leaves_the_right_spelling_alone(rule: str, suffix: str, source: str) -> None:
    assert rules(source, suffix) == []


@pytest.mark.parametrize("rule", sorted(_PROSE))
def test_a_comment_holding_the_pattern_is_no_finding(rule: str) -> None:
    suffix = _CASES[rule][0]
    prose = _PROSE[rule].replace("\n", " ")
    assert rules(f"// {prose}\nvoid f(void);\n", suffix) == []
    if rule != "block-comment":
        # Inside a block comment the one finding is the comment itself.
        assert rules(f"/* {prose} */\n", suffix) == ["block-comment"]


@pytest.mark.parametrize("rule", sorted(_PROSE))
def test_a_string_literal_holding_the_pattern_is_no_finding(rule: str) -> None:
    suffix = _CASES[rule][0]
    literal = _PROSE[rule].replace("\n", "\\n")
    assert rules(f'const char *const kText = "{literal}";\n', suffix) == []


def test_brief_reads_headers_alone() -> None:
    source = "///\n/// Detail first.\nvoid f();\n"
    assert rules(source, ".cu") == []
    assert rules(source, ".cuh") == ["brief"]


def test_reports_line_and_column_in_source_order() -> None:
    source = "// header\n  using namespace a;\nreturn wwr_get_last_error();\n"
    assert check.find_violations(source) == [
        (2, 3, "using-namespace"),
        (3, 8, "launch-status"),
    ]


def test_main_reports_and_fails(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "k.cu"
    bad.write_text("using namespace free_breakfast;\n")
    good = tmp_path / "ok.cu"
    good.write_text("using free_breakfast::device::launched;\n")
    assert check.main([str(good)]) == 0
    assert check.main([str(bad)]) == 1
    assert "k.cu:1:1: [using-namespace] `using namespace`" in capsys.readouterr().out


def test_generated_kernel_is_skipped(tmp_path: Path) -> None:
    generated = tmp_path / "s_00.cu"
    generated.write_text(
        "// s_00: generated by felizjueves.emit.cuda -- do not edit.\n"
        "/* emitted */\nusing namespace x;\n__global__ void k() {}\n"
    )
    assert check.main([str(generated)]) == 0


def test_an_exempt_file_is_exempt_from_its_rule_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "launch.cuh").write_text(
        "namespace a {\n/// @brief The status.\ninline fb_launch_status launched() {\n"
        "  return static_cast<fb_launch_status>(wwr_get_last_error());\n}\n}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "EXEMPT_FILES", {})
    assert check.main(["launch.cuh"]) == 1
    exempt = {("launch.cuh", "launch-status"): "defines launched()"}
    monkeypatch.setattr(check, "EXEMPT_FILES", exempt)
    assert check.main(["launch.cuh"]) == 0
    (tmp_path / "launch.cuh").write_text("using namespace a;\n")
    assert check.main(["launch.cuh"]) == 1


def test_an_exemption_that_matches_no_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    clean = tmp_path / "ok.cu"
    clean.write_text("return launched();\n")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    gone = {("device_headers/gone.h", "launch-status"): "a file since deleted"}
    monkeypatch.setattr(check, "EXEMPT_FILES", gone)
    assert check.main([str(clean)]) == 1
    assert "EXEMPT_FILES names (device_headers/gone.h" in capsys.readouterr().out
    unknown = {("ok.cu", "no-such-rule"): "a rule since renamed"}
    monkeypatch.setattr(check, "EXEMPT_FILES", unknown)
    assert check.main([str(clean)]) == 1


def test_the_table_names_files_of_this_tree_each_with_a_reason() -> None:
    for (name, rule), reason in check.EXEMPT_FILES.items():
        assert (_REPO / name).is_file(), name
        assert rule in check.MESSAGES, rule
        assert reason.strip(), name
