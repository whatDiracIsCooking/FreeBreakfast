# Rules: style

The register's rows for the coding style, one section per half of
[`style.md`](../style.md). How a row reads, what checks it and which file
holds which area: [`rules.md`](../rules.md), "Reading the register", "The
areas". A rule added to a half of the page adds its row at the end of that
half's table.

## Rust

| Rule | Stated | Checked by |
|---|---|---|
| A comment gives the reason, in sentences with a subject and a verb, and never restates the code | [`style.md`](../style.md), "Comments say why" | **unenforced** (review: whether a sentence parses and gives a reason is a reader's judgement) |
| The first paragraph of a doc comment is one sentence that stands alone | [`style.md`](../style.md), "A doc comment's first paragraph" | **unenforced** (review: no scan tells a sentence that stands alone from one that does not) |
| Within a file a concept has one name, and a short name one meaning | [`style.md`](../style.md), "One name per concept" | **unenforced** (review: what a name means is not in its spelling) |
| A test's name states the property it checks | [`style.md`](../style.md), "A test's name" | **unenforced** (review: whether a name states a property is a reader's judgement) |
| The `reason` of an `#[allow]` or `#[expect]` says why the lint is wrong at its site, never what the code is | [`style.md`](../style.md), "An allowed lint's reason" | **unenforced** (review: a scan can require a reason, not judge it) |
| A tolerance is a named constant whose doc comment says where its value comes from | [`style.md`](../style.md), "Tolerances" | **unenforced** (review: no lint names a bare literal a tolerance) |
| `rustfmt.toml` states the format: `max_width` is 100 and `style_edition` the workspace's edition | [`style.md`](../style.md), "What is enforced in Rust, and where" | `doc_check/tests/lint_config.rs::rustfmt_states_the_width_and_the_style_edition` |
| A lint is suppressed by an `#[expect]`, an `#[allow]` only under an `#[expect]` of `allow_attributes` naming the builds the lint fires in | [`style.md`](../style.md), "An allowed lint's reason" | lint `allow_attributes` |
| Every `#[expect]` and `#[allow]` carries a `reason` | [`style.md`](../style.md), "An allowed lint's reason" | lint `allow_attributes_without_reason` |
| A function is at most 100 lines | [`style.md`](../style.md), "A function's shape" | lint `too_many_lines` |
| Every `clippy.toml` states the same three shape thresholds: 100 lines, 7 arguments, a type complexity of 250 | [`style.md`](../style.md), "A function's shape" | `doc_check/tests/lint_config.rs::every_clippy_toml_states_the_same_shape_thresholds` |
| A member's suppressions of `too_many_lines`, `too_many_arguments` and `type_complexity` are at their ceilings, which only shrink | [`style.md`](../style.md), "A function's shape" | `doc_check/tests/shape_ceilings.rs::every_member_is_within_its_shape_ceilings` |
| A parameter is no tuple of two or more but those a member has today, under a ceiling that only shrinks | [`style.md`](../style.md), "A function's shape" | `doc_check/tests/shape_ceilings.rs::every_member_is_within_its_shape_ceilings` |
| More than seven inputs, and a return of more than two values of one type, are a struct with named fields | [`style.md`](../style.md), "A function's shape" | **unenforced** (review: `too_many_arguments` counts parameters, and no lint reads a return's types) |
| An integer cast that can truncate, wrap or lose a sign is a `try_from`, or an `as` under an `#[expect]` whose reason names the always-on check that bounds it | [`style.md`](../style.md), "Narrowing casts" | lint `cast_possible_truncation`; lint `cast_possible_wrap`; lint `cast_sign_loss` |
| Outside test code no crate or module suppresses a cast lint whole, but the crate roots not yet converted, a list that only shrinks | [`style.md`](../style.md), "Narrowing casts" | `doc_check/tests/lint_config.rs::only_the_listed_crate_roots_suppress_the_cast_lints`; `doc_check/tests/lint_config.rs::an_unlisted_crate_roots_cast_expect_is_found` |
| The first paragraph of a doc comment is at most 200 characters, on every module, function, type, constant and macro | [`style.md`](../style.md), "A doc comment's first paragraph" | lint `too_long_first_doc_paragraph` |
| That lint is suppressed only by a crate-root `#![expect]` in the members not yet converted, a list that only shrinks, and on a generated `bindings` module | [`style.md`](../style.md), "A doc comment's first paragraph" | `doc_check/tests/lint_config.rs::the_opening_lint_is_denied_and_expected_in_exactly_the_listed_members`; `doc_check/tests/lint_config.rs::an_unlisted_members_crate_root_expect_fails` |
| A file's leading `//!` block is at most 60 lines, a longer one today within its ceiling, a list that only shrinks | [`style.md`](../style.md), "A module's header" | `doc_check/tests/doc_header.rs::a_header_is_within_the_cap_or_its_ceiling` |
| A module's header describes its own file, never a sibling's contents | [`style.md`](../style.md), "A module's header" | **unenforced** (review: no scan tells whose contents a paragraph describes) |
| An assertion that a value is empty prints the value when it fails | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `assert_is_empty` |
| A widening cast is a `From` conversion, not an `as` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `cast_lossless` |
| A lifetime that can be elided has no name | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `elidable_lifetime_names` |
| A loop is over a reference, not over its `.iter()` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `explicit_iter_loop` |
| An `if` with an `else` tests the positive condition | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `if_not_else` |
| A copy of an owned value is spelled `.clone()` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `implicit_clone` |
| A conditional panic is an `assert!` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `manual_assert` |
| A `map` followed by an `unwrap_or` is one call | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `map_unwrap_or` |
| A range that holds its end is written `..=` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `range_plus_one` |
| A value not used again is moved, not cloned | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `redundant_clone` |
| A closure that only calls a method is the method's path | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `redundant_closure_for_method_calls` |
| A block's last statement that returns nothing ends in a semicolon | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `semicolon_if_nothing_returned` |
| A `match` on one pattern and a wildcard is an `if let … else` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `single_match_else` |
| A `&str` becomes a `String` by `.to_owned()` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `str_to_string` |
| A value is passed on, not rebuilt from its own fields | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `unnecessary_struct_initialization` |
| A name in scope is written without its path | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `unused_qualifications` |
| An `impl` names its own type `Self` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `use_self` |
| Non-test code has no `unwrap`: a failure that can happen is an error, one that cannot an `expect` saying why | [`style.md`](../style.md), "What non-test code never does" | lint `unwrap_used` |
| A library prints nothing to stdout; a binary's own output is under an `#[expect]` | [`style.md`](../style.md), "What non-test code never does" | lint `print_stdout` |
| A library prints nothing to stderr | [`style.md`](../style.md), "What non-test code never does" | lint `print_stderr` |
| No `dbg!` is left in non-test code | [`style.md`](../style.md), "What non-test code never does" | lint `dbg_macro` |
| No value is printed by its `Debug` form but one whose only form it is, under an `#[expect]` | [`style.md`](../style.md), "What non-test code never does" | lint `use_debug` |
| A float is not compared with `==` but under an `#[expect]` whose reason says which exact value is meant | [`style.md`](../style.md), "What non-test code never does" | lint `float_cmp` |
| A function that returns a `Result` does not panic on an outcome; a body `assert!` the contracts' rules leave is under an `#[expect]` | [`style.md`](../style.md), "What non-test code never does" | lint `panic_in_result_fn` |
| A public function that returns a `Result` names its errors under `# Errors` | [`style.md`](../style.md), "What non-test code never does" | lint `missing_errors_doc` |
| No must-use value is dropped by `let _` but under an `#[expect]` saying why | [`style.md`](../style.md), "What non-test code never does" | lint `let_underscore_must_use` |
| No `todo!` is left | [`style.md`](../style.md), "What non-test code never does" | lint `todo` |
| No `unimplemented!` is left | [`style.md`](../style.md), "What non-test code never does" | lint `unimplemented` |
| Every `clippy.toml` sets the four `-in-tests` keys, and outside test code nothing suppresses a non-test lint over a crate or module but the listed test support | [`style.md`](../style.md), "What non-test code never does" | `doc_check/tests/lint_config.rs::the_non_test_lints_are_denied_and_test_code_alone_is_left_out`; `doc_check/tests/lint_config.rs::a_clippy_toml_without_a_test_key_and_an_unlisted_expect_are_found` |
| An item no other crate can reach is `pub(crate)`, never `pub` | [`style.md`](../style.md), "Lints whose fix is mechanical" | lint `unreachable_pub` |
| A file's imports are three groups, std, external crates, the crate's own, and one `use` per module | [`style.md`](../style.md), "What is enforced in Rust, and where" | `rustfmt.toml`; `tests/pytest/test_test_py.py::test_the_format_check_runs_on_the_weeklys_pinned_nightly` |
| The format check, the commit hook's mirror, `devtools/format.sh` and CI's `lint` run rustfmt on one pinned nightly toolchain, the weekly's sanitizers' | [`style.md`](../style.md), "What is enforced in Rust, and where" | `tests/pytest/test_test_py.py::test_the_format_check_runs_on_the_weeklys_pinned_nightly`; `tests/pytest/test_test_py.py::test_a_toolchain_without_rustfmt_fails_the_format_check_and_names_the_fix` |
| A file does one job, which the first sentence of its module doc names | [`style.md`](../style.md), "A source file's length" | **unenforced** (review: a scan counts lines, not jobs) |
| A member's `.rs` is at most 1,000 lines outside its test modules, a file of tests 1,500 in all, and a generated `bindings.rs` uncapped, under a ratchet whose ceilings are maxima and whose list only shrinks | [`style.md`](../style.md), "A source file's length" | `doc_check/tests/source_length.rs::a_source_file_is_within_its_cap_or_its_ceiling`; `doc_check/tests/source_length.rs::a_file_one_line_over_its_ceiling_fails`; `doc_check/tests/source_length.rs::the_ceilings_are_in_path_order_one_entry_a_file` |

## Kernel sources

The three rows the checkers hold (integer types, shared memory, ceiling
division) are [`core.md`](core.md)'s, "The GPU layer".

| Rule | Stated | Checked by |
|---|---|---|
| A hand-written kernel source's names follow the naming table: `lower_case` namespaces, functions, variables and parameters, `CamelCase` types and enumerators, `kCamelCase` constants, `FBF_` macros, and `fb_` and `FB_` for the C ABI's | [`style.md`](../style.md), "Naming" | `devtools/kernel-tidy.sh`; `tests/pytest/test_kernel_tidy.py::test_each_row_of_the_naming_table_is_held` |
| The status of a launch is `launch.cuh`'s `launched()`: no other kernel source calls `wwr_get_last_error()` | [`style.md`](../style.md), "Launch shape and integer rounding" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| A packed triangle's length and index are `primitives.h`'s `math::triangle_len`, `math::lower_index` and `math::lower_column_index`, never a hand-written `x * (x + 1) / 2` | [`style.md`](../style.md), "Launch shape and integer rounding" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| No constant renames `kFourWarps` | [`style.md`](../style.md), "Launch shape and integer rounding" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| No kernel source writes `using namespace` | [`style.md`](../style.md), "Namespaces" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| A `__global__` kernel is defined in a namespace whose leaf is `device` | [`style.md`](../style.md), "Namespaces" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| A hand-written kernel source has no block comment | [`style.md`](../style.md), "Comments" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| A header's `///` comment above a declaration opens with its brief, a first line of text, and a plain-C header never tags it `@brief` | [`style.md`](../style.md), "Comments" | `devtools/check-kernel-style.py`; `tests/pytest/test_check_kernel_style.py::test_flags_the_rule` |
| An entry of `check-kernel-style.py`'s `EXEMPT_FILES` names a file of the tree and a rule, with its reason | [`style.md`](../style.md), "What is enforced, and where" | `tests/pytest/test_check_kernel_style.py::test_an_exemption_that_matches_no_file_fails`; `tests/pytest/test_check_kernel_style.py::test_the_table_names_files_of_this_tree_each_with_a_reason` |

## Python

| Rule | Stated | Checked by |
|---|---|---|
| `ruff check` selects the families the page names, in `pyproject.toml`'s `[tool.ruff.lint]` | [`style.md`](../style.md), "The lint families, and a suppression's reason" | `tests/pytest/test_ruff_config.py::test_the_selected_families_are_the_style_pages` |
| A rule ignored over the whole tree is an `ignore` entry of `[tool.ruff.lint]` under a comment giving its reason | [`style.md`](../style.md), "The lint families, and a suppression's reason" | `tests/pytest/test_ruff_config.py::test_every_tree_wide_ignore_carries_its_reason` |
| A per-file ignore of those families names a generator a committed reference hashes, and only codes that file still trips | [`style.md`](../style.md), "The lint families, and a suppression's reason" | `tests/pytest/test_ruff_config.py::test_a_per_file_ignore_is_a_hashed_generator_and_still_trips` |
| Outside `experimental/`, a `# noqa` names its code and, after ` -- `, its reason; an `E402` alone needs none | [`style.md`](../style.md), "The lint families, and a suppression's reason" | `tests/pytest/test_ruff_config.py::test_a_noqa_names_its_code_and_its_reason` |
| A Python function is within the page's limits on complexity, branches, parameters and statements, takes a boolean by keyword and is annotated | [`style.md`](../style.md), "A function's shape and its annotations" | `.github/workflows/ci.yml` (`lint`'s `ruff check`); `tests/pytest/test_ruff_ratchet.py::test_the_thresholds_are_the_style_pages` |
| A file that breaks one of those rules is one `per-file-ignores` line naming exactly the codes it still breaks; only `experimental/`, and `tests/pytest/` for `ANN`, are ignored as directories | [`style.md`](../style.md), "A function's shape and its annotations" | `tests/pytest/test_ruff_ratchet.py::test_every_per_file_ignore_still_fires`; `tests/pytest/test_ruff_ratchet.py::test_an_entry_is_a_file_with_whole_codes` |
| The list of those files, and of their codes, only shrinks | [`style.md`](../style.md), "A function's shape and its annotations" | `tests/pytest/test_ruff_ratchet.py::test_the_ignore_list_only_shrinks` |
| More than seven inputs are a dataclass, and a function fills no caller-supplied list or dict as a second return value | [`style.md`](../style.md), "A function's shape and its annotations" | **unenforced** (review: `PLR0913` counts the parameters, and no lint tells an out-argument from an input) |
| A `.py` under `devtools/`, `tools/` or `tests/pytest/` is at most 1,000 lines, under a ratchet whose ceilings are maxima and whose list only shrinks | [`style.md`](../style.md), "A Python file's length" | `tests/pytest/test_source_length.py::test_every_python_file_is_within_its_length_ceiling`; `tests/pytest/test_source_length.py::test_a_python_file_one_line_over_its_ceiling_fails` |

## Shell

| Rule | Stated | Checked by |
|---|---|---|
| `shellcheck -x` has no finding over the tracked `.sh` scripts outside the submodules and `experimental/`, by `uv.lock`'s shellcheck | [`style.md`](../style.md), "What is enforced in shell, and where" | `.github/workflows/ci.yml` (`lint`'s `shellcheck`); `tests/pytest/test_shell_style.py::test_shellcheck_lints_every_tracked_script_by_the_locked_tool`; `tests/pytest/test_shell_style.py::test_the_shellcheck_hook_fails_on_a_finding_and_without_its_tool` |
| A script that is run sets `set -euo pipefail` within its first 15 lines of code; a sourced file says `# sourced, not run`, and a script without `-e` gives its reason on the `set` line | [`style.md`](../style.md), "Strict mode" | `tests/pytest/test_shell_style.py::test_every_run_script_is_strict` |
| A `# shellcheck disable` carries its reason on its line | [`style.md`](../style.md), "A silenced finding" | `tests/pytest/test_shell_style.py::test_every_shellcheck_disable_carries_its_reason` |
