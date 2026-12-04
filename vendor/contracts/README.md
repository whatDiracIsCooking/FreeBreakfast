# contracts, patched

The `contracts` crate (design-by-contract attributes, MPL-2.0, `LICENSE`
here), version 0.6.11 as published on crates.io, from
<https://github.com/x52dev/contracts> at `c505a34`. The workspace's
`Cargo.toml` puts it in place of the published crate with
`[patch.crates-io]`, so every member's `contracts.workspace = true` builds
this copy. Only `src/` and the licence are carried.

## The patch

One change, in `src/implementation/codegen.rs`'s `generate` (#2539):

- **The new body keeps the old body's braces.** Upstream writes the
  function's new body, its checks around the original block, in a
  `quote!` whose braces carry the attribute's span. rustc's coverage
  instrumentation counts only what lies inside a function's body span, so
  every line of a function with a contract left llvm-cov's count, the
  function's signature line included. The braces are now the original
  block's, span and all.
- **The checks stay the macro's.** A check's `assert!` was spanned at the
  condition's tokens, which are the user's; once the body is the user's
  too, clippy read each `#[requires]` as an `assert!` of the function's own
  and asked for a `# Panics` section. Each check is now spanned at the
  condition's place in the expansion's context
  (`Span::call_site().located_at(…)`), so a lint still sees the macro's
  check and a panic still points at the condition.

A function with a `#[debug_requires]` went from no counted line to every
line of its body counted, and `devtools/test.py coverage` over the
workspace from 26,191 counted lines to 30,653 at the same commit.
Upstream's own test suite passes over the patch. Drop the copy when
an upstream release carries the same fix.
