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

## Kernel sources

The three rows the checkers hold (integer types, shared memory, ceiling
division) are [`core.md`](core.md)'s, "The GPU layer".

| Rule | Stated | Checked by |
|---|---|---|

## Python

| Rule | Stated | Checked by |
|---|---|---|

## Shell

| Rule | Stated | Checked by |
|---|---|---|
