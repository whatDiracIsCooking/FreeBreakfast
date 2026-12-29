# Rust rebuild: documentation

Documentation is everything a reader learns about the rebuild without running
it: the API reference, the design and theory pages, the equations the code
implements, the sources those equations come from, and the pictures. The rule
that joins them is the one the testing document applies to checks: a
statement about the code lives where the build can hold it to the code. A
doc example compiles, a diagram is emitted from the structure it draws, an
equation names the line of the paper it transcribes, and a reference is one
entry that every citation keys into.

The C++ tree (tag `cpp-final`) had most of the habits: a README in every
directory under its `src/`, two LaTeX documents whose labelled equations
those READMEs cited, Park 2019 cited by equation number in the NEVPT2 code,
and Python checkers holding `docs/style.md`'s rules. It lacked a published
rendering, a bibliography, any rule about pictures, and a configuration
reference that could not drift from the parser. The rebuild keeps the habits
but one, the README beside every module, which rustdoc makes a second copy.

The design leans on the other documents' terms: the *tiers* of
[`testing.md`](testing.md), a *step* and its *`Output`*
([`programming_model.md`](programming_model.md)), and the *timing record*
([`diagnostics.md`](diagnostics.md)).

## What is built

Part of this page is built and part is the design of what is not. Each
section below says which it is; this is the list in one place.

| Piece | State |
|---|---|
| rustdoc of every member, `missing_docs` denied, warnings denied in the gates and in `docs.yml` | built |
| Contracts rendered in the reference and never restated | built (`doc_check/tests/contracts.rs`) |
| The C header's comments carried into the bindings' rustdoc | built (`devtools/rust-bindings.py`) |
| Section citations checked | built (`doc_check/tests/section_citations.rs`) |
| Figures on a rustdoc page | built (`doc_check/tests/figures.rs`) |
| The Pages site: the API at `/api/`, two design pages at `/design/` | built (`.github/workflows/docs.yml`, `docs/md2html.py`) |
| KaTeX on the rustdoc pages | not built |
| The bibliography and its key check | not built |
| The configuration reference emitted from the type | not built |
| The book (mdBook, `mdbook-katex`, `mdbook-mermaid`, `mdbook-linkcheck`) | not built: `md2html.py` renders the design pages until it is |
| A step DAG's emitted diagram and its golden | not built |
| Animations from the nightly's runs | not built |

## Code: rustdoc

**The API reference is rustdoc**, built with `cargo doc --no-deps`. An item's
doc comment carries the item's spec: what it does and its contracts, not
the method's derivation ("What a comment and a page hold", below).

**Warnings are errors, and the manifest says so.** The gates and `docs.yml`
run `cargo doc` under `RUSTDOCFLAGS=-D warnings`, which fails a broken
intra-doc link, and the workspace's `Cargo.toml` denies the one lint that
flag never reaches:

```toml
[workspace.lints.rust]
missing_docs = "deny"
```

`missing_docs` is the half `-D warnings` never covered: a public item with no
doc comment is an error, so "an item's doc comment carries its spec" is a
rule the build enforces rather than a habit. The same table carries the
capability lints, clippy's `disallowed_methods` among them, beside the
`#![forbid(unsafe_code)]` at each crate root that may not hold `unsafe`
([`programming_model.md`](programming_model.md), "Capabilities are enforced
by lints").

**A doc example is a test, so it is never `ignore`.** `cargo test` compiles and
runs every example, which is what keeps an example from drifting from the API
it shows. An ```` ```ignore ```` block opts out of both, and the workspace has
none. The three markers that stay are:

| Marker | What `cargo test` does | For |
|---|---|---|
| none | Compiles and runs | Host-only code: a `Result` chain, a layout's sizes, an error's exit code |
| `no_run` | Compiles, never runs | Anything that touches a device. The example is checked against the API; the card is not needed |
| `compile_fail` | Fails to compile, and the test fails if it compiles | A tier-1 contract: a view outliving its handle, a host buffer passed where a device one goes, two dimension newtypes swapped |

The last row makes the documentation the tier-1 test suite. A type-level
contract has no runtime test to write, so its `compile_fail` example is both
the place a reader learns the rule and the check that the rule still holds.
Each one carries the error code it expects (```` ```compile_fail,E0597 ````),
so a different compile error does not pass for the intended one.

**Doctests touch no device.** With `no_run` for every GPU example, the doctests
are tier 3 and run on every PR with the other device-free tiers
([`testing.md`](testing.md), "What runs when"). An example that needs a card
to be worth running is an integration test, not an example.

**No README beside a module.** The C++ tree has a README in every directory
under its `cpp-final:src/`, 152 of them, beside the Doxygen comments, because Doxygen is not
built and the README is what a reader finds. rustdoc renders the module doc
comment, so a `README.md` beside a module would be a second copy of the same
spec, and the two would drift. No member has Markdown under `src/`. What the C++ README said about a module goes
in the module's doc comment, which is also where `missing_docs` can see it.
[`crates.md`](crates.md), "What is here", lists the area files that hold
one row for each crate or module, one line of what it is and why it is its
own crate; the reference holds its names. The root `README.md` is
the front page and holds none of it: what the tree is, what it can run,
and the shortest path to a build.

**A contract appears in the reference, and only once.** The testing document
makes contracts part of the spec ([`testing.md`](testing.md), "Contracts are
part of the spec"), so a reader of the reference must see them without
opening the source. The `contracts` crate writes them there itself: each
`#[debug_requires]`, `#[debug_ensures]` and `#[debug_invariant]` renders as a
`§ Contracts` section after the item's own, one line per condition with its
message (`Pre-condition - debug: a matrix of at least one row`) over its
expression (`n > 0`). The always-on forms, `#[requires]`, `#[ensures]` and
`#[invariant]`, render the same without the "- debug"
(`Pre-condition: x holds n`), so the page tells a reader which checks a
release build keeps. A doc comment therefore never restates a contract, in
`# Panics` or anywhere else: a hand-written copy is a second spec that
drifts from the first. `fb-doc-check`'s `tests/contracts.rs` fails a doc
comment that does, by the old restating phrase or by the contract's own
message.

**The verification record is the metrics branch, not the README.** A dated
paragraph per change (card, test counts, clippy and rustdoc clean) is a
changelog, and it does not scale past a few modules. The nightly writes
what ran, where and how long to the metrics branch
([`testing.md`](testing.md), "Performance"), so that branch is the record
and the site reads it. The README says what the tree is and how it is
built and run, and carries no log of runs or of the order work landed
in; a PR's own run is in its description.

## What a comment and a page hold

Each fact has one home, and these rules say which.

- **A method's mathematics lives on its method page.** A module's doc
  comment points at the page's section and adds only what is the
  implementation's own: a layout, an order of passes, an error bound of
  this code. A rule for new code; no pass sweeps the old.
- **An item's reference is its doc comment.** There is no
  `docs/reference/`, and a design page does not restate an item's
  signature, fields or arguments; it names the item.
- **`missing_docs` stays on, and one line is enough.** A doc comment that
  restates the item's name, signature, types or a contract is wrong.
- **History is not in the tree.** No landing section, issue ledger,
  "moved from" or "ported from" line, or C++-to-Rust table, in a page or
  a comment: git and the issues hold them. A ported module's doc
  comment keeps a one-line `cpp-final:<path>` citation of its source, the
  only home of a port citation.
- **A comment says what is true now**, in every language here, and so does
  an `ignore` or a `reason` string: no issue number, no date, no "used
  to", "no longer", "as before" or "previously", and no past run's timing
  or size. Keep the mechanism ("so the buffer gets a huge page") and drop
  the measurement, unless the number is the reason for a constant:
  `doc_check/tests/doc_history.rs` reads them all and lists such a line
  with why. A generator whose bytes a committed reference hashes is not
  read.
- **A measurement lives in a dated record**, `docs/measured/<method>.md`:
  one file a method, append-only, each entry with its date, card and
  commit, and not spec. A design page keeps only a number a decision
  still in force rests on, with a link to its entry.
- **A page has a word budget.** Each page under `docs/` but
  `docs/measured/` has a count in `docs/word_budget.toml`, its `wc -w`
  rounded up to the next 100 when it is set. A PR that needs more words
  raises the line by hand, a diff its reviewer accepts or refuses; a page
  over its count fails, a new page with no line fails, and so does one
  100 words and more than 5% under, until its line is lowered.
- **`docs/` never links into `.claude`.** `docs/` is the design and its
  rules; how an agent goes about a task is `.claude`'s, which cites
  `docs/`, never the reverse.
- **The cutting rule.** A PR that removes prose names, for each cut, where
  the fact still lives (an item, a page or a check); a fact moved moves in
  the same PR; and the PR adds no prose but a one-line pointer.

## The C header

The GPU layer makes a C header the single source for everything that crosses
the boundary: the launch wrappers' signatures, their status enum and the
shared types ([`gpu_layer.md`](gpu_layer.md), "From bridge to C ABI"). It is
the single source for their documentation too.

- **The header's comment is the wrapper's contract.** What a launch wrapper
  requires of its pointers and sizes, which stream it enqueues on, and which
  refusals it returns are written once, as a `///` comment in the header, the
  C++ style ([`docs/style.md`](style.md), "Comments").
- **The bindings script carries it across.** `devtools/rust-bindings.py`,
  which generates the bindings with no bindgen, copies each `///`
  comment onto the item it generates, so the header's text is the binding
  crate's rustdoc with nothing retyped ([`gpu_layer.md`](gpu_layer.md),
  "Build"). It reads `///` comments only, which the style already requires.
- **The safe wrapper links down, and adds only what is new.** Its doc comment
  says what the Rust type guarantees over the C call (lifetimes, the checked
  shapes) and links to the binding's item for the rest. The kernel's contract is
  therefore read in one place whichever side the reader starts from.
- **Device code is documented on the C++ side only.** A `.cuh` that never
  crosses is never mirrored, so its comments stay in the C++ style with no Rust
  counterpart.

## Equations

rustdoc does not render math. KaTeX, loaded through `--html-in-header`
(`RUSTDOCFLAGS`), is to render `$...$` and `$$...$$` in doc comments. It is one HTML
file in the repo and adds no build dependency; it is not built yet.

**Markdown reads the equation first.** KaTeX runs in the browser over the HTML
rustdoc produced, so every equation has already been through Markdown, which
treats `\\` as an escaped backslash and `*` as emphasis. A row break in a
matrix does not survive, and nothing reports it. Doc comments therefore carry
the equations that fit one line, and a derivation goes to the narrative pages,
where the KaTeX preprocessor runs before Markdown (below).

**Unicode for a name, KaTeX for a displayed equation.** A doc comment is read
in an editor more often than on the site, and the C++ READMEs were written for
that: `⟨Ψ_P|∇Ψ_Q⟩`, `Σ_k N_k / (Δ_k + H_k / N_k)`. An inline quantity keeps
that spelling, which also makes it greppable. `$$` is for an equation set
off on its own lines, where the source's readability matters less than the
rendering's.

**Cite a published equation by number, our own by label.** Park 2019's
equation numbers are fixed, so `Park 2019 Eq. 47` is a stable address, and the
NEVPT2 code uses it. The tree's own documents are edited, so their numbers
move, and they are cited by label (`hessian.tex` eq. `(df2)`, `nevpt2.tex`
eq. `koo`). The rebuild keeps both conventions, and a
label in a doc comment is a link to the equation on the site.

## References

None of this section is built. References are to be tracked in one
bibliography file (BibTeX) in the repo, with one entry per source and a stable key. Docs cite by key, and the key links to a
generated references page. There are five kinds of entry:

| Kind | What the entry records |
|---|---|
| Article | DOI. The equations and sections the code uses. |
| Textbook | Edition, and the chapters and sections the code uses. |
| Other codebase | URL, the version or commit compared against, and its license. For example, PySCF as the reference for regression values. |
| Data | Source and version, such as the BSE basis sets |
| License obligation | Code or data derived from someone else's, and what it requires: a notice, attribution, or a compatible license |

Two rules come with the bibliography:

- **Consulted and derived are different.** Reading a paper or a codebase owes
  nothing. Porting code from one carries its license. The entry says which it
  was, so an obligation such as a BSD notice is recorded when the code arrives,
  not discovered later.
- **Metadata only.** The bibliography is public, so it holds no PDFs (they are
  copyrighted) and no references to private material.

**The tree already has derived entries, kept in prose.** `data/basis/minao.json`
is PySCF's MINAO table, converted by `tools/minao_from_pyscf.py`, whose
docstring records PySCF's license and the version it was taken from, and
`THIRD-PARTY-NOTICES.md` carries the notices such entries require. That is
exactly a License-obligation entry, written where one script could hold it.
The bibliography is that bookkeeping generalised.

**One file for the whole tree**: `docs/references.bib`.

**A key is checked.** A tier-3 test is to read every `[@key]` in the docs and every
key in the bibliography, and fail on a citation with no entry or an entry
with no citation, the way the C and Rust launch-status lists are checked
against each other ([`testing.md`](testing.md), "The C++ boundary"). A
reference that nothing cites is as stale as a comment that nothing matches.

## Configuration: the reference is emitted from the type

The reader who runs the binary reads none of the above. They read the
configuration reference and the examples. In the C++ tree the reference is
`cpp-final:src/pipeline/config/README.md`, 772 lines kept by hand against the TOML the
parser accepts, and `examples/` holds one config per step family, three of
which `cpp-final:test/examples/` runs through the binary.

**The reference is emitted from the config type.** The rebuild's config is a
serde type, so each key's documentation is the field's doc comment, with its
default and its unit, and the reference page is to be generated from the
type by the docs build; no generator is built yet, and the type's rustdoc is
the reference until one is. A key the parser accepts and the reference lacks, or the
reverse, cannot exist. The page is also the rustdoc of the type, so the two
readers see one text.

**Examples are checked, then linked.** `examples/` holds one
small config per calculation, each run through the binary by a test, so an
example that stops parsing fails a PR. The reference links each key to the
example that sets it, and the examples page is the generated list of them
with their first-line comments, not a hand-kept table.

**Error messages are documentation.** The reference says what a key takes;
the parser's refusal says what it got. The refusal names the key, the file
and the line, and a reference entry quotes its own refusal, so a reader
searching the error text lands on the key.

## Narrative: mdBook beside the rustdoc

rustdoc is for the API. The design pages (this one and its siblings) and the
theory are Markdown, and they stay Markdown in the repo, where they are
written, reviewed in a diff and read on GitHub without a build. Moving them
into a format only a site can show would lose the readers they have.

The book is not built. Today `docs/md2html.py` renders two of the pages for
the site ("Publishing", below). mdBook is the choice for the rest because it
changes nothing about the source:

- **The source stays readable raw.** mdBook's input is CommonMark with a
  `SUMMARY.md` table of contents. The design documents under `docs/` are its
  first chapters unchanged, `design.md` first.
- **Equations are preprocessed.** `mdbook-katex` renders math before the
  Markdown pass, so a matrix survives. A derivation belongs here, not in a
  doc comment, for that reason.
- **Diagrams render on GitHub and on the site alike.** A Mermaid block renders
  in GitHub's Markdown view natively and in mdBook through `mdbook-mermaid`.
  That is why a checked-in diagram is Mermaid rather than DOT when there is a
  choice.
- **It is a cargo install.** Rust's toolchain is in the image at `/opt/rust`
  (`docker/Dockerfile.base`), so `mdbook`, `mdbook-katex` and `mdbook-mermaid`
  are three more pinned installs in the same stage, not a new toolchain.

**A section citation is checked.** These documents cite each other as a file
and a quoted section name, and a renamed heading breaks the citation
silently: two such references pointed at sections of `design.md` that had
moved to documents of their own, and were found by hand. A tier-3 check,
`doc_check/tests/section_citations.rs`, reads every
`` [`x.md`](x.md), "Section" `` in the README and these documents, and every `` `docs/x.md`, "Section" `` in a Rust comment, and
fails when `x.md` has no such heading. A citation may run on: in
`` `a.md`, "A", `b.md`, "B" `` each name is looked up in the nearest file
before it, and in a document, `"Section", below` (or `above`) cites the
document itself. A name is the whole heading or exactly its text before the
first `": "`, and it must match one heading only, so a short name two
headings share fails rather than picks one. Only headings count: a bold
paragraph lead has no anchor on GitHub or in mdBook, so cite the heading it
sits under. Examples in code fences or inline code are skipped. Links
between pages and into the API get `mdbook-linkcheck` the same way once the
book is built, so a page that moves is a failed build, not a dead link.

**The two LaTeX documents stay LaTeX.** `nevpt2.tex` and `hessian.tex` are
long derivations with TikZ figures and algorithm floats, and a conversion
would be a rewrite. Their PDFs move out of the tree: the site build renders
the `.tex` and publishes the PDF, so the repo holds the source and the site
holds the picture. `hessian.tex`'s committed PDF stays until the site exists;
`nevpt2.tex`'s was stale and is gone. Build either by hand from its
directory with `pdflatex`, run twice for the cross-references, its
output kept out of the tree: in `docs/nevpt2/`,
`pdflatex -output-directory=/tmp nevpt2.tex`, twice, writes
`/tmp/nevpt2.pdf`.

**One site, two generators.** `cargo doc` writes the API under `/api/` and
mdBook is to write the book at the root, with a link each way, published to
GitHub Pages by one workflow.

## Diagrams and animations

**Diagrams are source, not pictures.** They are checked in as text, Mermaid or
hand-written SVG, and rendered when the docs build. The tree already does the
second half: `docs/figures/programming_model.figs` holds that page's figures
as hand-written SVG, which `md2html.py` splices into the rendered page.

**A figure on a rustdoc page is an SVG beside its module, included
inline.** The file sits in a `figures/` directory beside the module whose
item it illustrates, and reaches that item's page through
`#[doc = include_str!("figures/x.svg")]` between the doc comment's
paragraphs: the comment stays readable in an editor, and the picture is
reviewed as a text diff. rustdoc hands the file to Markdown as one raw HTML
block, and renders it under each of its themes, beside whatever other
figures the page has. So the file is one `<figure>` from its first byte
with no blank line, which would end the block; it holds one
`<svg role="img">` with an `aria-label`, and a `<figcaption>`; its ink is
`currentColor` and rustdoc's CSS variables, a hex colour only as a
`var()`'s fallback; its ids are shared with no other figure; and every
figure carries the same `<style>`, scoped to the figures' class.
`doc_check/tests/figures.rs` holds each of those for every `.svg` under a
member's `src/`. Whether a label is true to the code and legible is seen
only by looking: a figure is rasterized in a light and a dark ink when it
is drawn or changed. The figures of
`fb_integrals::df_eri::EriManager` are the first.

**A step DAG's diagram is emitted, not drawn.** The diagram worth having
shows the DAG the config built, its steps and their declared reads, so its
emitter is on the built DAG and writes Mermaid (for the pages) or DOT (for a
reader's own tools), and a committed one is a tier-3 golden compared as
text, so a change that adds or moves a read is a diagram diff in the PR. No
emitter is built yet.

**Animations are generated from real runs, never drawn by hand**; none is
yet. A step
timeline from a run's timing record, SCF convergence, an IRC path, orbitals
along a reaction coordinate. A run needs a card, and the docs build has none
(below), so the nightly makes them: it already runs on a card and already
writes the timing record's step times to the metrics branch
([`diagnostics.md`](diagnostics.md), "The timing record"). The media goes to
the same branch, and the site build reads it from there. Binary media stays
out of `main` either way, and the site shows last night's run.

## Publishing

**The Pages site needs no GPU, and must not need the toolchain.** `cargo doc`
runs each crate's `build.rs`, and every crate that links the wwr library
panics in its `build.rs` when
`libwwr_capi_runtime_api.so` is missing. That library is CMake's, built with
the CUDA or HIP toolchain, which is the one thing a GitHub-hosted runner
cannot have, and why nothing on the server builds the CMake project. A Pages
workflow that builds the rustdoc therefore cannot link, unless `build.rs` is
told it is documenting. `FB_RUST_DOC_ONLY=1`
does that: every `build.rs` that links asks `capi_dir.rs`'s
`doc_only()` first, emits no link line and returns, naming CUDA for the
crates whose `env!()` reads a backend, and rustdoc, which never links,
succeeds. A test or binary built so fails at the link. Doctests do link, so
they stay on the card hosts with the PR's tiers; the runner builds the pages
and nothing else.

**The workflow is `.github/workflows/docs.yml`.** A PR touching the workspace
builds the site there, `cargo doc --workspace --no-deps` under
`RUSTDOCFLAGS=-D warnings` and the design pages, and deploys nothing; a push
to `main` builds and deploys. The rustdoc check's home is CI's `link-free`
job, which documents every member under the same switch on every PR, and
CI's `lint` checks every member under it too (`cargo-lint`'s clippy)
([`testing.md`](testing.md), "Gates"): the PR build's rustdoc duplicates
it, and the build stays for the design pages, which nothing else renders
before a merge. The API is
at `/api/`, beside a generated list of the crates, and the site root
redirects there until the book takes it. Until the book exists,
[`memory.md`](memory.md) and [`programming_model.md`](programming_model.md)
are rendered by `docs/md2html.py`, with the commands its header gives, into
`/design/`, linked from that list. The `.md` is the source and the rendered
pages are not tracked (`docs/.gitignore`): a tracked copy is checked by
nothing, and one drifted from its source.

**Publish now, as experimental.** The site is the only rendering of
these documents, the KaTeX and Mermaid conventions are only checked by
rendering them, and the `build.rs` change above is the whole cost. The site
says it documents an experimental tree, the way `experimental/README.md`
does. The rustdoc and the two rendered design pages are published today;
the book, KaTeX and Mermaid are not yet built.

**What the docs build checks, and where.** The checks are tier 3 and tier 1,
and run where the testing document puts those tiers:

| Check | Tier | Runs |
|---|---|---|
| `cargo doc` with the lints above | 1 | Every PR, on the runner |
| Doctests, including `compile_fail` | 1 and 3 | Every PR, on a card host (they link) |
| Bibliography keys match citations | 3 | Every PR, on the runner (not built) |
| Section citations name a heading that exists | 3 | Every PR, on the runner; `mdbook-linkcheck` joins it with the book (not built) |
| No doc comment restates a contract, debug or always-on | 3 | Every PR, on the runner |
| The config reference matches the config type | 3 | Every PR, on the runner; it is generated, so the check is that the committed page is the generated one (not built) |
| Step DAG diagrams match their goldens | 3 | Every PR, on the runner (not built) |
| The book builds, with every equation and diagram rendered | 3 | Every PR, on the runner; `mdbook-katex` and `mdbook-mermaid` fail on a construct they cannot render (not built) |

## Open questions

- **Private items.** `cargo doc --document-private-items` would put the
  executor's and the wrapper's internals on the site, which the design pages describe
  anyway. The question is whether `missing_docs` should extend to them, which
  it does not by default.
- **How a doc comment links to the book.** A rustdoc page can link to a book
  page by relative URL once both are on one site, but the link is a string
  rustdoc cannot check, unlike an intra-doc link. A tier-3 test that resolves
  every such URL against the built site is one answer.
- **Equation labels across the two generators.** A label in `hessian.tex` is
  LaTeX's; one in a book page is `mdbook-katex`'s; a doc comment's `$$` has
  none. Whether one labelling convention can span all three, or the doc
  comments only cite and never define, is open.
- **The site's version.** One site for `main`, or one per tag as well? The
  tree's one tag is `cpp-final`, which the site does not document, so one
  site, rebuilt on merge, is the answer until a release is tagged.
