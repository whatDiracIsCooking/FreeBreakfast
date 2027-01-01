//! One rule of the register (`docs/rules.md`) that a scan of `fb-steps`'
//! tests holds, as a ratchet:
//!
//! - **A step's tests cover the wrapper; the numbers are the crate's**
//!   (`docs/testing.md`, "The steps' tests"; `docs/step.md`, "What the
//!   steps crate tests"): a file of `steps/tests/` calls no method crate's
//!   API, bare or through a probe step of its own, and holds one chain run
//!   per target at its bar. Today's offenders are [`KEPT`], each with the
//!   issue that moves it, and the list may only shrink; the files that stay
//!   chain tests by decision are [`STAYS`], each with its reason.
//!
//! The reading is `devtools/step_tests.py`'s (`docs/testing.md`, "The move
//! list"), ported: each `#[test]` case of a file (a top-level one, or a
//! module of a binary's directory, by its own stem) is read with
//! every file-local and `common/` helper it calls, by name, and every
//! `fn` of a probe step of the file's (an `impl … Step<…> for` it holds)
//! whose type the case names, since the executor calls those.
//!
//! - **A direct call** is a call through a path rooted at `fb_scf`,
//!   `fb_mp2`, `fb_cc`, `fb_mcscf`, `fb_mrpt`, `fb_ci` or `fb_integrals`, of a
//!   name the file `use`s from one, or of `EriManager::…`, in the file's own code
//!   (not `common/`'s), other than a budget read ([`budget_read`]).
//! - **A chain run** is a case with no direct call and no round trip that
//!   runs a plan (a real `Backing`, a plan's `execute`, `fb_steps::run`, a
//!   replay, `planned_and_run`, `converged`), unless it is a refusal (it
//!   takes an `Err` and reads no step's output), its file is a `*_host`
//!   one, or its subject is a facility of the wrapper ([`wrapper`]). Its
//!   target is the most specific table it names, sets or reads past the
//!   chain to the SCF ([`target`]).
//! - **A reference load** is no offence: the rule's one chain run a target
//!   is at its bar, which a committed reference sets.
//!
//! A file making a direct call, or holding two chain runs for one target,
//! fails unless it is in [`KEPT`]; a [`STAYS`] file is read for direct
//! calls alone. A [`KEPT`] entry whose file does not offend, or is gone,
//! fails, so its entry is dropped in the PR that moves or converts it; a
//! [`STAYS`] entry whose file is gone fails too.
//!
//! A text scan, as the classifier is: a method called on a crate's value
//! (`manager.fit(…)`), a call through an alias or a macro, a helper
//! reached through a method or a closure stored and called later,
//! and a chain run whose target no table, `set_table` or `output` names
//! (it counts as the SCF's) are misread. Tier 3: it reads files and
//! nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use fb_doc_check::{
    closing, code_only, files_under, fn_items, is_ident, word_at, words, workspace_root,
};

/// The steps' tests, from the repository root.
const TESTS: &str = "steps/tests";

/// The crates a step's test may not call (`docs/step.md`, "What the
/// steps crate tests"): every method crate and the integrals it wraps.
const METHOD_CRATES: [&str; 7] = [
    "fb_scf",
    "fb_mp2",
    "fb_cc",
    "fb_mcscf",
    "fb_mrpt",
    "fb_ci",
    "fb_integrals",
];

/// Today's offenders, each file's stem under [`TESTS`] with the issue that
/// moves it to its crate or converts it to one chain run a target
/// (`docs/testing.md`, "The move list", its issues as split since). It
/// may only shrink.
const KEPT: &[(&str, u32)] = &[];

/// The files that stay chain tests by decision, each with why: a chain run
/// is their subject, so they are read for direct calls alone. No debt, so
/// no issue.
const STAYS: &[(&str, &str)] = &[
    (
        "hessian_device",
        "measured too small to pay (~0.75 s on the gfx1200, under the 2 s line, since the CPHF \
         tolerance pair (#3807) and the quadrupole and octupole derivatives (#4398) moved to \
         fb-scf: the frequencies 0.45 s and the first-order Fock matrix 0.30 s in the gate, the \
         skew H₂CO, cc-pVTZ water and ZnH₂ slow cases); fixture cost: an fb-scf probe composing \
         `EriManager::hessian`, `fb_integrals_host::df_hessian` and `fb_scf::hessian_response`, \
         an `orbitals_reference.py` row and `frequencies.json` moved, and the first-order Fock \
         matrix's file read-back the step's (#3807)",
    ),
    (
        "eri_device",
        "measured too small to pay (0.84 s on the gfx1200, 2026-12-17: its three chain runs); \
         fixture cost: an fb-integrals harness replaying the SCF's J/K calls at a committed C, and committed C and ε for water at tests/data/h2o.xyz \
         and benzene (no run directory: a new generator row kind) (#3833)",
    ),
    (
        "examples",
        "the end-to-end level: every example through the binary",
    ),
    ("runs_device", "the guards of fb-steps' own run directories"),
    (
        "nevpt2_hessian_device",
        "its number is the NEVPT2 Hessian chain's sum",
    ),
    (
        "nevpt2_dw_cubic_control_device",
        "its number is the difference of two whole dynamically weighted NEVPT2 cubic chains, at \
         the example's point and at one where the converged point's residual decides the bar \
         (#7747)",
    ),
    (
        "nevpt2_dw_hessian_device",
        "its number is the dynamically weighted NEVPT2 Hessian chain's sum, and its controls \
         the chain's with a correction off (#4158)",
    ),
    (
        "qd_nevpt2_uniform_hessian_device",
        "its number is the uniform QD-NEVPT2 Hessian chain's sum, from the config (#4885)",
    ),
    (
        "nevpt2_open_shell_hessian_device",
        "its number is a doublet's NEVPT2 Hessian chain's sum, from the config (#3372)",
    ),
    (
        "nevpt2_open_shell_cubic_device",
        "its number is a doublet's NEVPT2 cubic chain's sum, from the config (#5256)",
    ),
    (
        "caspt2_root_gradient_device",
        "its subject is what `caspt2_response` hands the derivative pass at each kind of \
         weights, ζ, Θ or the roots' solves and the mix: one chain run a kind, the dynamic \
         one a slow case; the Lagrangian's numbers are fb-mrpt's",
    ),
    (
        "caspt2_xms_gradient_device",
        "its subject is what `caspt2_response` hands the one derivative pass of several XMS \
         states, each against its own run's: one chain run a kind of weights; the Lagrangian's \
         numbers are fb-mrpt's",
    ),
    (
        "caspt2_xdw_gradient_device",
        "its subject is what `caspt2_response` hands the one derivative pass of XDW and RMS \
         states, each rotated state's frame rotated back: one chain run a form and a kind of \
         weights; the Lagrangian's numbers are fb-mrpt's",
    ),
    (
        "caspt2_doublet_gradient_device",
        "its subject is the CASPT2 gradient chain over an open shell, from the ROHF's config to \
         the sum: one chain run one root and one the XMS states; the Lagrangian's numbers are \
         fb-mrpt's",
    ),
    (
        "caspt2_nac_device",
        "its subject is what `caspt2_response`'s coupling hands the one derivative pass and \
         `Nac<Caspt2>`'s sum, each piece in its place: one chain run a pair or an option; the \
         solves' numbers are fb-mrpt's",
    ),
    (
        "caspt2_xdw_nac_device",
        "its subject is the same under XDW and RMS, each form's own differences: a chain run a \
         pair or an option over one CASSCF, loaded",
    ),
    (
        "caspt2_nac_dynamic_device",
        "its subject is the same at dynamic weights, each piece with its q and u: one CASSCF, \
         loaded by a chain run a pair or an option",
    ),
    (
        "nevpt2_empty_core_gradient_device",
        "its subject is the NEVPT2 gradient chain from the config on a space with no core, \
         whose stage the chain lays (#6068), against a committed difference of the chain's \
         energy, which its generator takes",
    ),
    (
        "nevpt2_sc_nh3_refusal_device",
        "its subject is the NEVPT2 Hessian chain's refusal, from the config (#4049)",
    ),
    (
        "scf_limits_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "stability_device",
        "its check is fb-scf's (`fb_scf::stability::check`, #3738); its cases over it convert \
         to fb-scf on committed arrays, measured too small to pay (1.67 s on the gfx1200, \
         2026-12-17: its eight gate cases; gly10 a slow case) (#3789); gly10's C would be \
         4.2 MiB and still build an ERI (decision 6)",
    ),
    ("leak_device", "the leak case, a wrapper facility"),
    (
        "recorded_device",
        "the recorded references, a wrapper facility",
    ),
    (
        "rohf_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "rohf_ediis_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "mp2_hessian_amplitudes_device",
        "measured too small to pay (~1.8 s: its reference case; the rest compare chain runs); \
         fixture cost: a generator row type committing U^x and an fb-mp2 harness replaying the \
         amplitudes part's crate calls (#3873)",
    ),
    (
        "mp2_hessian_device",
        "measured too small to pay (~0 s since #4103: the frozen-core water, the ammonium, the CO \
         and the amplitudes' and response's reference cases are slow cases; the all-electron \
         water is the target's chain run, the parts' sum and the round trip the steps'); fixture \
         cost: a generator row type committing U^x and an fb-mp2 harness composing the three \
         parts (#3873)",
    ),
    (
        "ccsd_hessian_device",
        "measured too small to pay (the frozen-core water on one and two logical GPUs and the \
         ammonium are slow cases; the all-electron water is the target's chain run); fixture \
         cost: a generator row type committing U^x and t^x and an fb-cc harness composing the \
         three parts",
    ),
    (
        "mp2_hessian_response_device",
        "measured too small to pay (~2.3 s: its reference case; the rest compare chain runs); \
         fixture cost: a generator row type committing U^x and an fb-mp2 harness replaying the \
         response part's crate calls (#3873)",
    ),
    (
        "mp2_df_hessian_device",
        "a chain test, decided in milestone 3",
    ),
    (
        "chain_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "conventional_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "cubic_device",
        "measured too small to pay (~0 s: its cases past the chain run are slow cases); \
         fixture cost: a probe composing every group's crate call on committed fixtures and \
         `cubic_reference.json` moved (#3846)",
    ),
    (
        "cubic_response_device",
        "a chain test, decided in milestone 3",
    ),
    (
        "explicit_orbital_hessian_device",
        "a chain test, decided in milestone 3",
    ),
    (
        "gradient_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\"): the default \
         screen's and the default tolerances' cases, beside the gradient's one chain run",
    ),
    (
        "casscf_start_device",
        "its subject is the CASSCF step's own start, its extrapolation over two and four runs \
         (`fb_steps`' carry), no method crate's",
    ),
    (
        "qd_nevpt2_carried_start_device",
        "its subject is `nevpt2_response`'s own start = \"input\", the last step's columns \
         carried (`fb_steps`' response start), no method crate's; decapentaene in SC and \
         in PC heavy cases beside the water",
    ),
    (
        "qd_nevpt2_extrapolated_start_device",
        "its subject is `nevpt2_response`'s own start = \"input\" beside `[casscf] \
         earlier_input`, the start extrapolated over two and four points (`fb_steps`' response start), \
         no method crate's; decapentaene a heavy case beside the water",
    ),
    (
        "qd_nevpt2_b_mo_resident_device",
        "its subject is `nevpt2_response`'s own B in the MO basis, its two claims on gpu0 and \
         the pieces it fills and hands the readers (`fb_steps`' response), no method crate's; \
         decapentaene's carried step a slow case beside the water",
    ),
    (
        "qd_nevpt2_gamma_stores_resident_device",
        "its subject is `DfGradient<Casscf>`'s own claim on gpu0 of the Γ stores' and partner's \
         rows beside `nevpt2_response`, handed to the shared pass (`fb_steps`' CASSCF gradient), \
         no method crate's; decapentaene's carried step a heavy case beside the water",
    ),
    (
        "qd_nevpt2_lambda_resident_device",
        "its subject is `nevpt2_response`'s own Λ, a buffer a seed resident on gpu0 under its \
         two claims, its write and load (`fb_steps`' response), no method crate's; \
         decapentaene's carried step a heavy case beside the water",
    ),
    (
        "qd_nevpt2_write_lambda_device",
        "its subject is `nevpt2_response`'s own write, `write_lambda = false`, and the carried \
         start from it (`fb_steps`' files), no method crate's",
    ),
    (
        "qd_nevpt2_roots_sum_device",
        "its subject is `gradient`'s own sum over `[gradient] roots`, a state's total after \
         another's, and its files (`fb_steps`' gradient step), no method crate's; decapentaene \
         a heavy case beside the water",
    ),
    (
        "qd_nevpt2_nac_device",
        "its subject past the slow every-pair run is `nevpt2_response`'s own fold, h_PQ's \
         Z-vector over its right-hand side and d^CAS + d^PT2's (the step's `nac::solve`), which \
         no method crate composes, at fixed and dynamic weights",
    ),
    (
        "guess_orbitals_device",
        "its subject is the SCF itself (docs/testing.md, \"The steps' tests\")",
    ),
    (
        "one_electron_gradient_device",
        "a chain test, decided in milestone 3",
    ),
    (
        "open_localization_device",
        "measured too small to pay (0.37 s on the gfx1200, 2026-12-17: the CH2 triplet's three \
         gate cases, the water cation's slow); fixture cost: a new fb-localization generator for \
         the two open shells' C and ε (it takes no fb-scf edge, so fb-scf's rows cannot serve) \
         and a harness over the blocks, the IAOs and the LIVVOs (#3869)",
    ),
    (
        "ccsd_device",
        "its iteration is fb-cc's (#3645) and its cases over it are fb-cc's `ccsd_device`; carbon \
         monoxide's cc-pVTZ MO store would be 2.2 MiB and still build an ERI (decision 6)",
    ),
    (
        "eom_device",
        "its solve is fb-cc's (#3676) and formaldehyde over it is fb-cc's `eom_device`; the \
         water's chain run stays, and the vectors' round trip, hand-rolled as `ccsd_device`'s, \
         the scan reads as a second chain run",
    ),
    (
        "eom_transition_device",
        "its number is fb-steps' own body's (`steps/src/steps/eom/solve.rs`); moving the body to \
         its crate is the fix",
    ),
    (
        "ccsd_response_device",
        "its z is fb-scf's (#3783); its D_rel and W are measured too small to pay (0.36 s on the \
         gfx1200, 2026-12-17: the frozen-core water); \
         fixture cost: a CCSD probe in fb-mp2's mp2_density_device, generator rows for z, D, F^g \
         and x, and X⁰ a second copy of fb-cc's without_z (#3800)",
    ),
    (
        "ccsd_gradient_device",
        "its sum is `fb_integrals_host::df_gradient`'s (#3668); its frozen-core water, ammonium \
         and carbon monoxide are measured too small to pay (0.91 s on the gfx1200, 2026-12-17: \
         the frozen-core water 0.37 s and the ammonium 0.54 s, the carbon monoxide a slow case); \
         fixture cost: an fb-integrals \
         harness over committed D_rel, W and Γ3 stores, 1.5 and 4.5 MiB for the ammonium and \
         carbon monoxide (#3823)",
    ),
    (
        "casscf_gradient_device",
        "its sum is `fb_integrals_host::df_gradient`'s (#3668), which fb-mcscf's gradient cases \
         compose (#3682); its triplet, SA-2 formaldehyde and stretched water are measured too \
         small to pay (1.15 s on the gfx1200, 2026-12-17: the SA-2 formaldehyde, the triplet and \
         the stretched water slow cases); fixture \
         cost: a ROHF start row and a state-averaged response harness in fb-mcscf (#3812)",
    ),
    (
        "casscf_coupled_device",
        "its subject is `[casscf] response_solve`, the steps' choice of `casscf_response`'s \
         solve (`fb_steps`' casscf gradient `coupled`), no method crate's: the gradient and the \
         coupling beside the block solve's runs at their references",
    ),
    (
        "qd_nevpt2_coupled_device",
        "its subject is `[casscf] response_solve` beside QD-NEVPT2, the steps' choice of the QD \
         Lagrangians' solve at `lagrangian::Spans::streamed`, no method crate's: a state's \
         gradient and the folded coupling at their references",
    ),
    (
        "casscf_dw_gradient_device",
        "measured too small to pay (~0 s: all four cases are slow cases); fixture cost: an \
         fb-mcscf harness arm converging the dynamically weighted CASSCF and its fixed-weight \
         control, with u, v and the gradient's crate calls composed (#3878)",
    ),
    (
        "casscf_hessian_device",
        "its stretched water's total is the state-specific chain run and its partly equal \
         average's root 0 the state-averaged one; every average's roots, that one's among them \
         since its case carries z, are fb-mrpt's casscf_hessian_roots_device (#3889, #3894); \
         its E_xy with the run width stays for the step's width at the least [eri] mem_per_gpu \
         and its round trip, the width's arithmetic fb-mrpt's casscf_hessian_roots_device \
         (#3875); the formaldehyde directionals are slow cases (#3875)",
    ),
    (
        "casscf_dw_hessian_device",
        "its number is the dynamically weighted CASSCF Hessian chain's sum at each β, its controls \
         the chain's with the corrections off and its walk a root at a time the step's cap; every \
         case a slow case (~0 s of gate time); the λ₀ controls are fb-mcscf's \
         casscf_dw_hessian_device and casscf_dw_qd_nevpt2_device (#3883, #4396, #4397)",
    ),
];

/// Tables that set no target: the molecule and the chain to the SCF.
const BASE_TABLES: &[&str] = &[
    "molecule",
    "basis",
    "eri",
    "resources",
    "overlap",
    "core_hamiltonian",
    "guess",
    "orthogonalizer",
    "metric",
    "scf",
];

/// Tables a case configures on the way to its target, its target only
/// when it names no other.
const AUXILIARY: &[&str] = &[
    "hessian_response",
    "scf.response",
    "mo_store",
    "casscf_response",
    "nevpt2_response",
    "hessian_shell",
    "gradient",
    "hessian",
];

/// One parsed source: its text, its code (`code_only`), its `fn`s, each a
/// name, its body's span and whether it is a `#[test]` case, and its probe
/// steps, each the type an `impl … Step<…> for` names with the `fn`s of
/// that block.
struct Source {
    text: String,
    code: String,
    fns: Vec<(String, usize, usize, bool)>,
    probes: BTreeMap<String, Vec<usize>>,
}

impl Source {
    fn new(text: String) -> Self {
        let code = code_only(&text);
        let fns = fn_items(&code)
            .into_iter()
            .filter_map(|f| {
                let (start, end) = f.body?;
                // The attributes above it: the lines just before its own,
                // back to a blank line or code.
                let line_start = text[..f.at].rfind('\n').map_or(0, |i| i + 1);
                let test = text[..line_start]
                    .lines()
                    .rev()
                    .map(str::trim)
                    .take_while(|l| l.starts_with("#[") || l.starts_with("//"))
                    .any(|l| l.starts_with("#[test]"));
                Some((f.name.to_owned(), start, end + 1, test))
            })
            .collect::<Vec<_>>();
        let mut probes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let b = code.as_bytes();
        for (at, w) in words(&code) {
            let Some(open) = (w == "impl").then(|| code[at..].find(['{', ';'])).flatten() else {
                continue;
            };
            let head = &code[at..at + open];
            let Some(ty) = head
                .contains("Step<")
                .then(|| head.rsplit(" for ").next())
                .flatten()
            else {
                continue;
            };
            let ty = word_at(ty.trim_start().as_bytes(), 0);
            let open = at + open;
            let close = closing(&code, open + 1).unwrap_or(b.len());
            let inside = fns
                .iter()
                .enumerate()
                .filter(|(_, f)| (open..close).contains(&f.1));
            probes
                .entry(ty.to_owned())
                .or_default()
                .extend(inside.map(|(i, _)| i));
        }
        Self {
            text,
            code,
            fns,
            probes,
        }
    }
}

/// The byte after any whitespace from `at` in `b`.
fn skip_space(b: &[u8], mut at: usize) -> usize {
    while at < b.len() && b[at].is_ascii_whitespace() {
        at += 1;
    }
    at
}

/// Whether the code from `at` opens a call: whitespace, an optional
/// turbofish (`::<…>`), then `(`.
fn opens_call(b: &[u8], at: usize) -> bool {
    let mut j = skip_space(b, at);
    if b[j..].starts_with(b"::<") {
        match b[j..].iter().position(|&c| c == b'>') {
            Some(k) => j += k + 1,
            None => return false,
        }
    }
    b.get(j) == Some(&b'(')
}

/// The names `code` calls as functions: each lowercase identifier not
/// after a `.` that opens a call.
fn calls(code: &str) -> Vec<&str> {
    let b = code.as_bytes();
    words(code)
        .into_iter()
        .filter(|&(at, w)| {
            (w.as_bytes()[0].is_ascii_lowercase() || w.starts_with('_'))
                && (at == 0 || b[at - 1] != b'.')
                && opens_call(b, at + w.len())
        })
        .map(|(_, w)| w)
        .collect()
}

/// Whether `code` calls `name`, a whole word.
fn calls_word(code: &str, name: &str) -> bool {
    words(code)
        .into_iter()
        .any(|(at, w)| w == name && opens_call(code.as_bytes(), at + w.len()))
}

/// Whether `pattern` occurs in `code` with no identifier byte just before
/// it.
fn has_word(code: &str, pattern: &str) -> bool {
    let b = code.as_bytes();
    code.match_indices(pattern)
        .any(|(at, _)| at == 0 || !is_ident(b[at - 1]))
}

/// A call that reads a length or a bound off a crate, as a step's budget
/// test does: no offence.
fn budget_read(name: &str) -> bool {
    name.contains("least")
        || [
            "len",
            "lens",
            "fits",
            "scratch",
            "bound",
            "pivots",
            "bytes",
            "rotations",
            "_width",
        ]
        .iter()
        .any(|s| name.ends_with(s))
        || ["layout", "count", "jk_densities"].contains(&name)
}

/// The names a file `use`s from a method crate, each with its crate: every
/// identifier of a `use <crate>::…;` that no `::` follows.
fn imported(code: &str) -> BTreeMap<String, &'static str> {
    let b = code.as_bytes();
    let mut out = BTreeMap::new();
    for (at, w) in words(code) {
        if w != "use" {
            continue;
        }
        let at = skip_space(b, at + 3);
        let krate = word_at(b, at);
        let Some(&krate) = METHOD_CRATES.iter().find(|c| **c == krate) else {
            continue;
        };
        let rest = &code[at + krate.len()..];
        let Some(tail) = rest.strip_prefix("::") else {
            continue;
        };
        let tail = &tail[..tail.find(';').unwrap_or(tail.len())];
        let tb = tail.as_bytes();
        for (k, name) in words(tail) {
            let next = skip_space(tb, k + name.len());
            if !name.as_bytes()[0].is_ascii_digit() && !tb[next..].starts_with(b"::") {
                out.insert(name.to_owned(), krate);
            }
        }
    }
    out
}

/// The direct calls of `code`, a body of the file whose imports are
/// `imported`, budget reads left out, each as `crate::…::name`.
fn direct_calls(code: &str, imported: &BTreeMap<String, &str>) -> Vec<String> {
    let b = code.as_bytes();
    let mut found = Vec::new();
    for (at, w) in words(code) {
        let after_path = at == 0 || !matches!(b[at - 1], b':' | b'.');
        // A path rooted at a method crate, ending in a call.
        if METHOD_CRATES.contains(&w) {
            let mut end = at + w.len();
            let mut last = "";
            while b[end..].starts_with(b"::") && b.get(end + 2).is_some_and(|&c| is_ident(c)) {
                last = word_at(b, end + 2);
                end += 2 + last.len();
            }
            let lower = last
                .as_bytes()
                .first()
                .is_some_and(|c| c.is_ascii_lowercase() || *c == b'_');
            if lower && opens_call(b, end) {
                found.push(format!("{w}::{last}"));
            }
        }
        // A name the file imports, or one of its associated functions.
        if let Some(krate) = imported.get(w).filter(|_| after_path) {
            let mut j = skip_space(b, at + w.len());
            let mut method = None;
            if b[j..].starts_with(b"::") {
                let m = skip_space(b, j + 2);
                let name = word_at(b, m);
                if name
                    .as_bytes()
                    .first()
                    .is_some_and(|c| c.is_ascii_lowercase() || *c == b'_')
                {
                    method = Some(name);
                    j = skip_space(b, m + name.len());
                }
            }
            let lower = w.as_bytes()[0].is_ascii_lowercase() || w.starts_with('_');
            if b.get(j) == Some(&b'(') && (method.is_some() || lower) {
                found.push(match method {
                    Some(m) => format!("{krate}::{w}::{m}"),
                    None => format!("{krate}::{w}"),
                });
            }
        }
        // The manager's calls.
        if w == "EriManager" && b[at + w.len()..].starts_with(b"::") {
            let name = word_at(b, at + w.len() + 2);
            if !name.is_empty()
                && opens_call(b, at + w.len() + 2 + name.len())
                && !name.as_bytes()[0].is_ascii_uppercase()
            {
                found.push(format!("fb_integrals::EriManager::{name}"));
            }
        }
    }
    found.retain(|d| !budget_read(d.rsplit("::").next().unwrap_or(d)));
    found
}

/// The step tables a case's text names in a TOML string: a `[table]` alone
/// on its line, or between a quote or an escaped newline and another.
fn toml_tables(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    for (open, _) in text.match_indices('[') {
        let mut j = open + 1;
        if !b.get(j).is_some_and(u8::is_ascii_lowercase) {
            continue;
        }
        while j < b.len() && (b[j].is_ascii_lowercase() || b[j].is_ascii_digit() || b[j] == b'_') {
            j += 1;
        }
        if b.get(j) == Some(&b'.')
            && b.get(j + 1)
                .is_some_and(|c| c.is_ascii_lowercase() || *c == b'_')
        {
            j += 1;
            while j < b.len() && (b[j].is_ascii_lowercase() || b[j] == b'_') {
                j += 1;
            }
        }
        if b.get(j) != Some(&b']') {
            continue;
        }
        let name = &text[open + 1..j];
        // After it: a newline in the whitespace, or an escaped one, a
        // quote or the end past it.
        let space = &text[j + 1..];
        let rest = space.trim_start();
        let after = space[..space.len() - rest.len()].contains('\n')
            || rest.is_empty()
            || rest.starts_with('"')
            || rest.starts_with("\\n");
        // Before it, the same.
        let space = &text[..open];
        let rest = space.trim_end();
        let before = space[rest.len()..].contains('\n')
            || rest.is_empty()
            || rest.ends_with('"')
            || rest.ends_with("\\n");
        if after && before {
            out.push(name);
        }
    }
    out
}

/// The step a case reads an output of, by its type (`output::<XStep>(` or
/// `output(XStep`), snake-cased.
fn outputs(code: &str) -> Vec<String> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    for (at, w) in words(code) {
        if w != "output" {
            continue;
        }
        let mut j = at + w.len();
        let turbofish = b[j..].starts_with(b"::<");
        if turbofish {
            j += 3;
        } else if b.get(j) == Some(&b'(') {
            j += 1;
        } else {
            continue;
        }
        j = skip_space(b, j);
        let ty = word_at(b, j);
        let Some(step) = ty.strip_suffix("Step").filter(|s| !s.is_empty()) else {
            continue;
        };
        if turbofish {
            let k = skip_space(b, j + ty.len());
            if b.get(k) != Some(&b'>') || b.get(skip_space(b, k + 1)) != Some(&b'(') {
                continue;
            }
        }
        let mut snake = String::new();
        for (i, c) in step.chars().enumerate() {
            if c.is_ascii_uppercase() && i > 0 {
                snake.push('_');
            }
            snake.push(c.to_ascii_lowercase());
        }
        out.push(snake);
    }
    out
}

/// The table a case runs its chain for, from its text and code: of those
/// it names past the chain to the SCF, the most specific (most `_`-parts)
/// that is not only configured on the way ([`AUXILIARY`]), else the most
/// specific of those, else the SCF.
fn target(text: &str, code: &str) -> String {
    let base = |t: &str| BASE_TABLES.contains(&t);
    let mut tables: BTreeSet<String> = toml_tables(text)
        .into_iter()
        .filter(|t| !base(t.split('.').next().unwrap_or(t)))
        .map(str::to_owned)
        .collect();
    for (at, _) in text.match_indices("set_table(") {
        let rest = text[at + 10..].trim_start();
        if let Some(name) = rest.strip_prefix('"').and_then(|r| r.split('"').next()) {
            let ok = !name.is_empty()
                && name
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c == b'_' || c == b'.');
            if ok && !base(name) {
                tables.insert(name.to_owned());
            }
        }
    }
    tables.extend(outputs(code).into_iter().filter(|t| !base(t)));
    let main: BTreeSet<&String> = tables
        .iter()
        .filter(|t| !AUXILIARY.contains(&t.as_str()))
        .collect();
    let pick = if main.is_empty() {
        tables.iter().collect()
    } else {
        main
    };
    let parts = |t: &&String| t.bytes().filter(|&c| c == b'_' || c == b'.').count();
    // The first of the most specific, in sorted order.
    let mut best: Option<&String> = None;
    for t in pick {
        if best.is_none_or(|b| parts(&t) > parts(&b)) {
            best = Some(t);
        }
    }
    best.map_or_else(|| "scf".to_owned(), Clone::clone)
}

/// Whether a chain run's subject is a facility of the wrapper (forced
/// batches, a ring of one, logical GPUs, the executor's width, a replay,
/// the allocation record, the step's own round trip through its files, its
/// stage report, its host-wait count, a device or host cap the budget
/// reads, a store batched under that cap), by the case's text or its name.
fn wrapper(text: &str, name: &str) -> bool {
    let b = text.as_bytes();
    let assigns = |word: &str, then: &[u8]| {
        words(text).into_iter().any(|(at, w)| {
            let j = skip_space(b, at + w.len());
            w == word
                && b.get(j) == Some(&b'=')
                && (then.is_empty() || b.get(skip_space(b, j + 1)) == then.first())
        })
    };
    assigns("devices", b"[")
        || assigns("ring", b"")
        || [
            "host_task_threads",
            ".replay(",
            "mem_per_gpu",
            "AllocationRecord",
            "live_bytes",
            "sync_stages",
            ".caps()",
        ]
        .iter()
        .any(|p| text.contains(p))
        || name.starts_with("tier5_")
        || [
            "logical_gpus",
            "two_gpus",
            "forced_batches",
            "ring_of_one",
            "rings_of_one",
            "worker_count",
            "replay",
            "least_grant",
            "a_batch",
            "narrowest_batches",
            "allocation_record",
            "leak",
            "round_trip",
            "stages",
            "host_wait",
            "waits_only",
            "device_cap",
            "past_the_cap",
            "batched_store",
        ]
        .iter()
        .any(|p| name.contains(p))
}

/// One case of `stem` (its body's span in `file`) read with every helper it
/// reaches: its direct calls, and its target when it is a chain run.
fn read_case(
    stem: &str,
    file: &Source,
    case: usize,
    common: &BTreeMap<&str, (&Source, usize)>,
) -> (Vec<String>, Option<String>) {
    let local: BTreeMap<&str, usize> = file
        .fns
        .iter()
        .enumerate()
        .map(|(i, f)| (f.0.as_str(), i))
        .collect();
    let imported = imported(&file.code);
    // Each body reached: from the file (`None`) or `common/`, and its index.
    let mut seen = BTreeSet::new();
    let mut todo = vec![(None, case)];
    let (mut text, mut code, mut direct) = (String::new(), String::new(), Vec::new());
    while let Some((from, i)) = todo.pop() {
        let src: &Source = from.map_or(file, |k: &str| common[k].0);
        if !seen.insert((from, i)) {
            continue;
        }
        let (_, start, end, _) = &src.fns[i];
        let body = &src.code[*start..*end];
        text.push_str(&src.text[*start..*end]);
        text.push('\n');
        code.push_str(body);
        code.push('\n');
        if from.is_none() {
            direct.extend(direct_calls(body, &imported));
            // A probe step of the file's the body names: the executor calls
            // its `fn`s.
            for (_, w) in words(body) {
                for &j in file.probes.get(w).into_iter().flatten() {
                    todo.push((None, j));
                }
            }
        }
        for name in calls(body) {
            match (from, local.get(name)) {
                (None, Some(&j)) if j != i => todo.push((None, j)),
                (_, None) => {
                    if let Some(&(_, j)) = common.get(name) {
                        let key = common.get_key_value(name).map(|(k, _)| *k);
                        todo.push((key, j));
                    }
                }
                _ => {}
            }
        }
    }
    direct.sort();
    direct.dedup();
    if !direct.is_empty() {
        return (direct, None);
    }
    let round_trip = calls_word(&code, "round_trip") || calls_word(&code, "round_trip_reporting");
    let chain = has_word(&code, "Backing::Real")
        || code.contains(".execute(")
        || has_word(&code, "fb_steps::run(")
        || code.contains(".replay(")
        || has_word(&code, "planned_and_run(")
        || has_word(&code, "converged(");
    if round_trip || !chain {
        return (direct, None);
    }
    let refused = ["let Err(", ".unwrap_err()", ".is_err()", "expect_err("]
        .iter()
        .any(|p| code.contains(p))
        || has_word(&code, "refused(");
    let (_, start, end, _) = &file.fns[case];
    let own = &file.text[*start..*end];
    if (refused && outputs(&code).is_empty())
        || stem.ends_with("_host")
        || wrapper(own, &file.fns[case].0)
    {
        return (direct, None);
    }
    (direct, Some(target(&text, &code)))
}

/// Each top-level file of `files` (stems, `common::<stem>` for `common/`'s,
/// with their text) that is over the rule, with how: its direct calls, or
/// its targets run twice or more. A file of `stays` is read for direct
/// calls alone.
fn offences(files: &BTreeMap<String, String>, stays: &[(&str, &str)]) -> BTreeMap<String, String> {
    let sources: BTreeMap<&str, Source> = files
        .iter()
        .map(|(k, t)| (k.as_str(), Source::new(t.clone())))
        .collect();
    let mut common: BTreeMap<&str, (&Source, usize)> = BTreeMap::new();
    for src in sources
        .iter()
        .filter(|(k, _)| k.starts_with("common::"))
        .map(|(_, s)| s)
    {
        for (i, f) in src.fns.iter().enumerate() {
            common.entry(f.0.as_str()).or_insert((src, i));
        }
    }
    let mut out = BTreeMap::new();
    for (stem, src) in sources.iter().filter(|(k, _)| !k.starts_with("common::")) {
        let mut direct = BTreeSet::new();
        let mut chains: BTreeMap<String, usize> = BTreeMap::new();
        for (i, _) in src.fns.iter().enumerate().filter(|(_, f)| f.3) {
            let (d, t) = read_case(stem, src, i, &common);
            direct.extend(d);
            if let Some(t) = t {
                *chains.entry(t).or_default() += 1;
            }
        }
        let stays = stays.iter().any(|(s, _)| s == stem);
        let twice: Vec<String> = chains
            .iter()
            .filter(|&(_, &n)| n > 1 && !stays)
            .map(|(t, n)| format!("{t} ×{n}"))
            .collect();
        let mut how = Vec::new();
        if !direct.is_empty() {
            let d: Vec<&str> = direct.iter().map(String::as_str).collect();
            how.push(format!("calls {}", d.join(", ")));
        }
        if !twice.is_empty() {
            how.push(format!("runs the chain {}", twice.join(", ")));
        }
        if !how.is_empty() {
            out.insert((*stem).to_owned(), how.join("; "));
        }
    }
    out
}

/// Each departure of `files` from `kept` and `stays`.
fn failures(
    files: &BTreeMap<String, String>,
    kept: &[(&str, u32)],
    stays: &[(&str, &str)],
) -> Vec<String> {
    let over = offences(files, stays);
    let mut out = Vec::new();
    for (stem, how) in &over {
        if !kept.iter().any(|(k, _)| k == stem) {
            out.push(format!(
                "{TESTS}: {stem}.rs {how}: a step's tests cover the wrapper, one chain run a \
                 target, and the numbers are the crate's (docs/testing.md, \"The steps' tests\")"
            ));
        }
    }
    for (stem, issue) in kept {
        if !files.contains_key(*stem) {
            out.push(format!(
                "{stem} is in KEPT (#{issue}) but is gone: drop its entry"
            ));
        } else if !over.contains_key(*stem) {
            out.push(format!(
                "{stem} is in KEPT (#{issue}) but is within the rule: drop its entry, the list only shrinks"
            ));
        }
    }
    for (stem, _) in stays {
        if !files.contains_key(*stem) {
            out.push(format!("{stem} is in STAYS but is gone: drop its entry"));
        }
    }
    out
}

/// The `.rs` files under `dir`, by stem: a top-level file's, and a
/// module's of a binary that is a directory (one holding `main.rs`, which
/// is no file of the rule's), by its own stem, the former file's;
/// `common/`'s as `common::<stem>`.
fn read(dir: &Path) -> BTreeMap<String, String> {
    let mut paths = BTreeSet::new();
    files_under(dir, &["rs"], &mut paths);
    paths
        .into_iter()
        .filter_map(|p| {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();
            let parent = p.parent()?;
            let binary = parent != dir && parent.join("main.rs").is_file();
            if binary && stem == "main" {
                return None;
            }
            let key = if parent == dir || binary {
                stem
            } else {
                format!("common::{stem}")
            };
            Some((key, std::fs::read_to_string(&p).unwrap()))
        })
        .collect()
}

#[test]
fn a_step_test_calls_no_crate_and_runs_the_chain_once_a_target() {
    let files = read(&workspace_root().join(TESTS));
    assert!(files.len() > 1, "no test under {TESTS}");
    let failures = failures(&files, KEPT, STAYS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a list of planted files and what each must report, over the same builders"
)]
fn a_planted_offender_fails() {
    let plan = "let r = plan.execute(Backing::Real);\n";
    let config = |table: &str| format!("    let c = \"[scf]\\n[{table}]\\nx = 1\\n\";\n");
    let case = |name: &str, body: &str| format!("#[test]\nfn {name}() {{\n{body}}}\n");
    let files = |pairs: &[(&str, String)]| -> BTreeMap<String, String> {
        let mut m: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        m.insert(
            "common::mod".to_owned(),
            "pub fn run_it() { plan.execute(Backing::Real); }\n".to_owned(),
        );
        m
    };
    let once = case(
        "a",
        &(config("casscf") + plan + "    let e = load(\"casscf.json\");\n"),
    );
    let twice = once.clone() + &case("b", &(config("casscf") + "    common::run_it();\n"));
    let bare = case("c", "    let e = fb_mcscf::energy(&x);\n");
    let budget = case("d", "    let n = fb_scf::Cphf::least_columns(&x);\n");
    let imported = "use fb_cc::{eom::left, Amplitudes};\n".to_owned()
        + &case(
            "e",
            "    let l = left(&t);\n    let a = Amplitudes::new(3);\n",
        );
    let probe = "impl Step<Run> for Probe {\n    fn compute(&self) { EriManager::build(&b); }\n}\n"
        .to_owned()
        + &case(
            "f",
            &(config("probe") + "    let dag = Dag::new().add::<Probe>();\n" + plan),
        );
    let twice_other = once.clone() + &case("g", &(config("casci") + plan));
    let host = case("h", &(config("casscf") + plan)) + &case("i", &(config("casscf") + plan));
    let refusal = once.clone()
        + &case(
            "j",
            &(config("casscf") + plan + "    let Err(e) = r else { panic!() };\n"),
        );
    // The wrapper's facilities: a hand-rolled round trip through the
    // step's files, a stage report, a host-wait count, a cap.
    let facilities = once.clone()
        + &case(
            "the_amplitudes_round_trip_with_no_iteration",
            &(config("casscf") + plan),
        )
        + &case(
            "k",
            &(config("casscf") + "    config.sync_stages = true;\n" + plan),
        )
        + &case(
            "the_turn_waits_only_in_its_rings",
            &(config("casscf") + plan),
        )
        + &case(
            "l",
            &(config("casscf") + "    let c = bus.ledger().caps();\n" + plan),
        )
        + &case("the_response_past_the_cap", &(config("casscf") + plan))
        + &case(
            "the_batched_store_gives_the_whole_stores_terms",
            &(config("casscf") + plan),
        );

    // Within the rule: one chain run, a reference load, a budget read,
    // two targets, a `*_host` file's plans, a refusal.
    let within = files(&[
        ("once_device", once.clone()),
        ("budget_device", budget),
        ("two_targets_device", twice_other),
        ("plans_host", host),
        ("refusal_device", refusal),
        ("facilities_device", facilities.clone()),
    ]);
    assert!(
        failures(&within, &[], &[]).is_empty(),
        "{:?}",
        failures(&within, &[], &[])
    );

    // Over it: a second run for a target (through a `common/` helper), a
    // bare call, an imported name and its associated function, a probe.
    // The facilities beside a second real run for the target still fail.
    let facilities_twice = facilities + &case("m", &(config("casscf") + plan));
    let got = failures(&files(&[("facilities_device", facilities_twice)]), &[], &[]);
    assert!(
        got.len() == 1 && got[0].contains("facilities_device.rs runs the chain casscf ×2"),
        "{got:?}"
    );

    let over = files(&[
        ("twice_device", twice.clone()),
        ("bare_device", bare),
        ("imported_device", imported),
        ("probe_device", probe),
    ]);
    let got = failures(&over, &[], &[]);
    assert_eq!(got.len(), 4, "{got:?}");
    assert!(
        got[0].contains("bare_device.rs calls fb_mcscf::energy"),
        "{got:?}"
    );
    assert!(
        got[1].contains("calls fb_cc::Amplitudes::new, fb_cc::left"),
        "{got:?}"
    );
    assert!(
        got[2].contains("calls fb_integrals::EriManager::build"),
        "{got:?}"
    );
    assert!(
        got[3].contains("twice_device.rs runs the chain casscf ×2"),
        "{got:?}"
    );

    // Listed, it passes; within the rule or gone, its entry fails.
    let twice_only = files(&[("twice_device", twice)]);
    assert_eq!(
        failures(&twice_only, &[("twice_device", 1)], &[]),
        [] as [String; 0]
    );
    let fixed = files(&[("twice_device", once)]);
    let stale = failures(&fixed, &[("twice_device", 1)], &[]);
    assert!(
        stale[0].contains("within the rule: drop its entry"),
        "{stale:?}"
    );
    let gone = failures(&files(&[]), &[("twice_device", 1)], &[("x", "why")]);
    assert!(
        gone[0].contains("twice_device is in KEPT (#1) but is gone"),
        "{gone:?}"
    );
    assert!(gone[1].contains("x is in STAYS but is gone"), "{gone:?}");
}
