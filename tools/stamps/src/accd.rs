//! `tools/stamps` (`fbf-accd`): write an acCD auxiliary set for
//! every element of an orbital basis set, as one named BSE document of the
//! kind `data/aux_basis/` carries and `fb_io::basis::resolve_aux_basis`
//! finds by its `name`.
//!
//! ```text
//! fbf-accd <orbital> <name> [-o <path>] [--max-l <l>]
//!     [--primitive-candidate-threshold <τ>] [--contraction-threshold <ε>]
//! ```
//!
//! `<orbital>` is resolved as `resolve_basis` resolves it, a compiled-in
//! name first, then a path, so a set this build does not carry is read from
//! disk. Each element's shells go through
//! [`fb_stamps::accd::contracted_shells`], the one per-element generator: with
//! no option, at [`PRIMITIVE_CANDIDATE_THRESHOLD`] and
//! [`CONTRACTION_THRESHOLD`] and the target l through `2 l_obs` capped at
//! [`MAX_L`], each element the cap binds on logged
//! (`Fe: aux truncated at l=8 (full span 10)`, which no carried set reaches). With no option, a carried
//! orbital set's output is its committed `*-acCD-6-6` set, which is how those
//! are made (`data/aux_basis/README.md`, "Regenerating"). The options set
//! the two thresholds and a `--max-l` every element takes alike, as
//! `tools/atomic_cd/aux_set.py`'s `--threshold`, `--contract-threshold` and
//! `--max-l` did.
//!
//! The document is written to `-o <path>`, by default `<name>.json` in the
//! working directory. Each l of an element is one general-contracted shell,
//! its functions the coefficient columns, over normalized primitives, `gto`
//! at s and p and `gto_spherical` above; each number is its shortest
//! round-trip decimal; and `revision_description` records the orbital set
//! and the settings. The computation is serial and its order fixed
//! (`fb_stamps::accd`), so a rerun writes the same bytes. Any failure is
//! reported before anything is written, and the process exits with its
//! kind's pinned code
//! ([`ErrorKind::exit_code`](fb_core::error_handling::ErrorKind::exit_code)).
//!
//! | Python (`tools/atomic_cd/aux_set.py`) | Here |
//! |---|---|
//! | `aux_set(orbital, name, source, max_l, threshold, contract_threshold)` | `document`, over the resolved [`BasisStamp`] |
//! | `cli.to_bse_spherical` | `element_shells` |
//! | `main`, its `argparse` refusals | `main`, `run` and `Options::parse`, each refusal `InvalidConfig` |

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use fb_basis::molecule::atom::Element;
use fb_basis::{BasisStamp, ShellStamp};
use fb_core::error_handling::{Error, Result, Status};
use fb_io::basis::resolve_basis;
use fb_stamps::accd::{
    CONTRACTION_THRESHOLD, MAX_L, PRIMITIVE_CANDIDATE_THRESHOLD, contracted_shells,
};
use serde::Serialize;

/// The usage line every refusal of the command line ends with.
const USAGE: &str = "usage: fbf-accd <orbital> <name> [-o <path>] [--max-l <l>] \
                     [--primitive-candidate-threshold <tau>] [--contraction-threshold <eps>]";

/// The command line, read.
struct Options {
    orbital: String,
    name: String,
    out: PathBuf,
    max_l: Option<i32>,
    primitive_candidate_threshold: f64,
    contraction_threshold: f64,
}

impl Options {
    /// `args` without the program name; every refusal names the option.
    fn parse(args: &[String]) -> Result<Self> {
        let mut positional = Vec::new();
        let mut out = None;
        let mut max_l = None;
        let mut primitive_candidate_threshold = PRIMITIVE_CANDIDATE_THRESHOLD;
        let mut contraction_threshold = CONTRACTION_THRESHOLD;
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            if !arg.starts_with('-') {
                positional.push(arg.clone());
                continue;
            }
            let value = rest
                .next()
                .ok_or_else(|| Error::config(format!("{arg} takes a value; {USAGE}")))?;
            match arg.as_str() {
                "-o" => out = Some(PathBuf::from(value)),
                "--max-l" => {
                    let l = value.parse::<i32>().ok().filter(|l| *l >= 0);
                    max_l = Some(l.ok_or_else(|| {
                        Error::config(format!("--max-l must be an integer >= 0, got {value}"))
                    })?);
                }
                "--primitive-candidate-threshold" => {
                    primitive_candidate_threshold = threshold(arg, value)?;
                }
                "--contraction-threshold" => contraction_threshold = threshold(arg, value)?,
                _ => return Err(Error::config(format!("unknown option {arg}; {USAGE}"))),
            }
        }
        let [orbital, name] = <[String; 2]>::try_from(positional)
            .map_err(|_| Error::config(format!("expected <orbital> <name>; {USAGE}")))?;
        let out = out.unwrap_or_else(|| PathBuf::from(format!("{name}.json")));
        Ok(Self {
            orbital,
            name,
            out,
            max_l,
            primitive_candidate_threshold,
            contraction_threshold,
        })
    }

    /// The settings, as `revision_description` records them.
    fn settings(&self) -> String {
        let max_l = self.max_l.map_or_else(
            || format!("max l 2 l_obs capped at {MAX_L}"),
            |l| format!("max l {l}"),
        );
        format!(
            "primitive candidate threshold {:e}, contraction threshold {:e}, {max_l}",
            self.primitive_candidate_threshold, self.contraction_threshold
        )
    }
}

/// `value` of option `flag` as a threshold, which must be positive.
fn threshold(flag: &str, value: &str) -> Result<f64> {
    value
        .parse::<f64>()
        .ok()
        .filter(|t| *t > 0.0)
        .ok_or_else(|| Error::config(format!("{flag} must be > 0, got {value}")))
}

/// A BSE complete-schema document of one auxiliary set, its fields in the
/// order `tools/atomic_cd/aux_set.py` wrote them.
#[derive(Serialize)]
struct Document {
    molssi_bse_schema: Schema,
    revision_description: String,
    elements: BTreeMap<u32, ElementEntry>,
    version: &'static str,
    function_types: Vec<&'static str>,
    names: Vec<String>,
    tags: Vec<String>,
    family: &'static str,
    description: String,
    role: &'static str,
    auxiliaries: BTreeMap<String, String>,
    name: String,
}

/// BSE's `molssi_bse_schema`.
#[derive(Serialize)]
struct Schema {
    schema_type: &'static str,
    schema_version: &'static str,
}

/// One element's shells and the reference they cite.
#[derive(Serialize)]
struct ElementEntry {
    electron_shells: Vec<BseShell>,
    references: [Reference; 1],
}

/// The method's citation, on every element.
#[derive(Serialize)]
struct Reference {
    reference_description: &'static str,
    reference_keys: [&'static str; 0],
}

/// One BSE `electron_shells` entry: one l, its functions the coefficient
/// columns.
#[derive(Serialize)]
struct BseShell {
    function_type: &'static str,
    region: &'static str,
    angular_momentum: [i32; 1],
    exponents: Vec<String>,
    coefficients: Vec<Vec<String>>,
}

/// The citation every element carries.
const REFERENCE: &str = "Automatic acCD auxiliary set with SVD contraction (S. Lehtola, J. \
                         Chem. Theory Comput. 17, 6886 (2021), arXiv:2106.11081; J. Chem. \
                         Theory Comput. 19, 6242 (2023), arXiv:2306.11039), generated by \
                         tools/stamps' fbf-accd";

/// `x` as its shortest round-trip decimal, which `fb_io::basis` and Python's
/// `float` both read back exactly.
fn decimal(x: f64) -> String {
    format!("{x:?}")
}

/// `shells`, one [`contracted_shells`] function each, as BSE shells: the
/// functions of one l, which share their exponents, gathered as the columns
/// of one general contraction.
fn element_shells(shells: &[ShellStamp]) -> Vec<BseShell> {
    let mut out: Vec<BseShell> = Vec::new();
    for shell in shells {
        let l = shell.angular_momentum();
        let column: Vec<String> = shell
            .primitives()
            .iter()
            .map(|p| decimal(p.coefficient))
            .collect();
        match out.last_mut() {
            Some(last) if last.angular_momentum == [l] => last.coefficients.push(column),
            _ => out.push(BseShell {
                function_type: if l <= 1 { "gto" } else { "gto_spherical" },
                region: "",
                angular_momentum: [l],
                exponents: shell
                    .primitives()
                    .iter()
                    .map(|p| decimal(p.exponent))
                    .collect(),
                coefficients: vec![column],
            }),
        }
    }
    out
}

/// The acCD set of every element of `orbital` at `options`, as a document
/// named `options.name`.
#[expect(clippy::print_stdout, reason = "the binary's own report on stdout")]
fn document(orbital: &BasisStamp, options: &Options) -> Result<Document> {
    let source = if orbital.name().is_empty() {
        options.orbital.clone()
    } else {
        format!("the compiled-in {}", orbital.name())
    };
    let mut elements = BTreeMap::new();
    for (&z, shells) in orbital.element_shells() {
        let symbol = u8::try_from(z)
            .ok()
            .and_then(Element::from_z)
            .ok_or_else(|| Error::config(format!("{source}: no element has Z={z}")))?
            .symbol();
        let aux = contracted_shells(
            z,
            shells,
            options.primitive_candidate_threshold,
            options.contraction_threshold,
            options.max_l,
            None,
        );
        let functions: usize = aux.iter().map(|s| s.function_count_sphe() as usize).sum();
        println!("{symbol}: {} shells, {functions} functions", aux.len());
        elements.insert(
            z.unsigned_abs(),
            ElementEntry {
                electron_shells: element_shells(&aux),
                references: [Reference {
                    reference_description: REFERENCE,
                    reference_keys: [],
                }],
            },
        );
    }
    let mut function_types: Vec<&'static str> = elements
        .values()
        .flat_map(|e| e.electron_shells.iter().map(|s| s.function_type))
        .collect();
    function_types.sort_unstable();
    function_types.dedup();
    Ok(Document {
        molssi_bse_schema: Schema {
            schema_type: "complete",
            schema_version: "0.1",
        },
        revision_description: format!(
            "Generated from {source} by tools/stamps' fbf-accd ({})",
            options.settings()
        ),
        elements,
        version: "1",
        function_types,
        names: vec![options.name.clone()],
        tags: Vec::new(),
        family: "accd",
        description: format!(
            "{}, an automatic acCD fitting set for {source}",
            options.name
        ),
        role: "jkfit",
        auxiliaries: BTreeMap::new(),
        name: options.name.clone(),
    })
}

#[expect(clippy::print_stdout, reason = "the binary's own report on stdout")]
fn run(args: &[String]) -> Status {
    let options = Options::parse(args.get(1..).unwrap_or_default())?;
    let orbital = resolve_basis(&options.orbital)?;
    let document = document(&orbital, &options)?;
    let mut text = serde_json::to_string_pretty(&document)
        .map_err(|e| Error::io(format!("cannot write the document: {e}")))?;
    text.push('\n');
    std::fs::write(&options.out, text)
        .map_err(|e| Error::io(format!("cannot write {}: {e}", options.out.display())))?;
    println!("wrote {}", options.out.display());
    Ok(())
}

#[expect(
    clippy::print_stderr,
    reason = "the binary's entry point reports its error on stderr"
)]
fn main() -> ExitCode {
    // The panic hook, and the info lines the cap writes.
    fb_core::log::init();
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            // The codes are 1 to 8.
            ExitCode::from(u8::try_from(error.kind.exit_code()).unwrap_or(1))
        }
    }
}
