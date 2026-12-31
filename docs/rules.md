# Rust rebuild: rules

The other documents state rules: what must hold, what never happens, what
every crate or step does. This one is the register of them, one row per
rule, each with where it is stated and what checks it. The reason it exists
is a measurement: every rule in these documents that had a mechanical check
held, and every rule that was prose alone drifted. A row whose check is
**unenforced** is allowed, and is expected for a rule about review or about
code not yet written; what is not allowed is a rule whose lack of a check
nobody can see.

A new rule joins the register in the PR that states it, with its check or
an **unenforced** entry, in its area's file ("The areas", below). A
check that lands later edits the row.

## Reading the register

Each table of the area files has three columns, and a row is those three
and nothing else: no account of what its check does.

- **Rule**, in one sentence. The document cited is the full statement.
- **Stated**, as a section citation, the form
  `doc_check/tests/section_citations.rs` checks, so a renamed heading
  breaks the row as it breaks any other citation.
- **Checked by**, a list joined by `;`, each item one of:
  - ``lint `name` ``, a lint configured in `[workspace.lints]` of
    `Cargo.toml` or in `clippy.toml`;
  - ``type `krate::path::Name` ``, a struct, enum, trait or type alias
    whose shape is the check (misuse does not build), named by its path:
    the workspace member's crate it lives in, then its modules, private
    ones included, to the module that defines it or one that re-exports it
    (`fb_core_gpu::device::Stream`, `fb_steps::registry::Entry`), so a
    same-named type in another crate or module does not satisfy the row;
  - a path in backticks, a file from the repository root,
    optionally `::name` for a test or function it defines;
  - **unenforced**, alone.

  An **unenforced** item may end in its parenthesised reason.

`doc_check/tests/rules.rs` reads these tables, in this file and every
file under `docs/rules/`. It fails when an area file is missing from
"The areas", below, a named file does not exist, a named test is not in
its file, a named lint is not configured, a named type is not defined at
its path, a cell is in none of the forms above, or a document beside
this one is cited by no row. It checks that a check exists, not that it
checks the rule; that is the review's, row by row.

The lints the tree configures are in `[workspace.lints]` of `Cargo.toml`:
`missing_docs`, `disallowed_methods` (its list in `clippy.toml`: spawning,
the host syncs a step's body may not make, the GPU rules' kernel launch,
managed memory and free-memory read, and the raw allocators; `fb-steps`'
own `steps/clippy.toml` adds the plain heap's growers, and
`fb-integrals`' `integrals/gpu/clippy.toml` is that list too,
since its code runs inside a step's body), `disallowed_macros`
(`vec!`, in those two lists alone),
`undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`,
`missing_panics_doc`, and `allow_attributes` with
`allow_attributes_without_reason` (a suppression is an `#[expect]` with
a reason). They gate every member: `devtools/test.py cargo-lint`
the link-free ones in CI's `lint` job, and the push gate's tier 4 the
ones that link ([`testing.md`](testing.md), "Selecting GPU tiers in cargo").
`unsafe_code` is forbidden per crate root, or per top-level module in a
crate with a listed module, which `doc_check/tests/unsafe_code.rs` holds,
not a manifest line.

## Enforced at birth

A row marked **unenforced** with a note that begins `not built:` waits for
a feature, not for a check nobody can write. The PR that builds the feature
ships that row's check and edits the row to name it, in the same PR, as a
new rule's PR ships its own. The feature is where the check is cheapest:
its author knows what to assert, and the code it holds has no callers yet
to fix. A feature built without its check turns a row that waited honestly
into a rule that is prose alone, which is what this register exists to
prevent.

So a row waiting for a feature says so in that form, naming what is
missing, and every other unenforced row is a rule nothing can check yet,
or one only review can.

## The areas

The rows live in one file per area under `docs/rules/`, so that work on
two methods adds rows to two files. A row goes in the area of the
document that states its rule; a rule of the whole workspace is
`core`'s. Each file keeps the sections below as its headings, and a
citation of a row names the area file and its section:
(`docs/rules/steps.md`, "The step contract").

| File | Sections |
|---|---|
| [`rules/core.md`](rules/core.md) | Design, Contracts and capabilities, Memory, The GPU layer, Diagnostics, Documentation |
| [`rules/devtools.md`](rules/devtools.md) | Testing |
| [`rules/style.md`](rules/style.md) | Rust, Kernel sources, Python, Shell |
| [`rules/steps.md`](rules/steps.md) | Steps and the executor, A step's files, The step contract, The derivative properties |
| [`rules/integrals.md`](rules/integrals.md) | The conventional ERI |
| [`rules/scf.md`](rules/scf.md) | The gradient, The Hessian, The cubic force constants |
| [`rules/mp2.md`](rules/mp2.md) | The DF-MP2 energy, The DF-MP2 gradient, The DF-MP2 Hessian |
| [`rules/cc.md`](rules/cc.md) | The DF-CCSD energy, The DF-CCSD gradient, The DF-CCSD Hessian, EOM-CCSD |
| [`rules/mcscf.md`](rules/mcscf.md) | The CASSCF energy, The CASSCF gradient and coupling, The CASSCF Hessian, The CASSCF cubic, RASCI and RASSCF |
| [`rules/nevpt2.md`](rules/nevpt2.md) | The NEVPT2 energy, The NEVPT2 gradient and coupling, The NEVPT2 Hessian, The NEVPT2 cubic |
| [`rules/caspt2.md`](rules/caspt2.md) | The CASPT2 energy; its gradient and coupling |

## What is not here

Left out as not normative: the documents' history and measurements, the
examples (the
Coulomb build, the semi-numerical Hessian), the open questions, and what a
section only describes, such as the tables of what the C++ code becomes.
Left out as one rule stated twice: a rule cited from several documents has
one row, citing each.
