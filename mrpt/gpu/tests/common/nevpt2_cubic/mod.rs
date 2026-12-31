//! The NEVPT2 cubic's physical-point harness (`docs/nevpt2_cubic.md`,
//! "The decisions", its References row; "The bars"): per-part arrays at
//! one physical point, each a Richardson difference of an existing forward
//! function, generated once and committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed").
//!
//! The point is [`point`]'s, which every set reads. Each set is a module
//! of its own here, its generator `writes_the_difference_references` in
//! the device binary's `nevpt2_cubic_<set>_device` ([`command`]), its files
//! `tests/data/nevpt2_cubic_point/<set>.json`, the set's [`Manifest`], and
//! `<set>_*.npy` ([`path`]). A later set lists `point.json` among its
//! inputs, so writing the point again stales every set. The QD points and
//! their sets are [`qd`]'s; the one-root assembly and the probes it sums,
//! which more than one device binary runs, are [`assembly`]'s.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::fd;

pub(crate) mod assembly;
pub(crate) mod b;
pub(crate) mod b_shares;
pub(crate) mod multiplier;
pub(crate) mod point;
pub(crate) mod qd;
pub(crate) mod responses;
pub(crate) mod skeleton;
pub(crate) mod straight;
pub(crate) mod third;
pub(crate) mod total;
pub(crate) mod zc;

/// `file` under the sets' directory, `tests/data/nevpt2_cubic_point/`.
pub(crate) fn path(file: &str) -> PathBuf {
    crate::common::mcscf_data_dir()
        .join("nevpt2_cubic_point")
        .join(file)
}

/// The directory a manifest's input paths start from: the crate whose
/// `tests/data` the fixtures are under.
pub(crate) fn root() -> PathBuf {
    let data = crate::common::mcscf_data_dir();
    let root = data.ancestors().nth(2);
    root.expect("tests/data is two levels under its crate")
        .to_path_buf()
}

/// The command that writes `set`: its generator case ([`fd::command`]),
/// the assembly's in the binary of that name.
pub(crate) fn command(set: &str) -> String {
    let command = fd::command(&format!("nevpt2_cubic_{set}_device"));
    match set {
        assembly::stored::SET => command.replace("--test device", "--test nevpt2_cubic_assembly"),
        _ => command,
    }
}

/// The committed `file`, its shape and its values in C order, a missing
/// file's message naming the multiplier set's command.
pub(crate) fn read(file: &str) -> (Vec<usize>, Vec<f64>) {
    read_in("multiplier", file)
}

/// [`read`], a missing file's message naming `set`'s command.
pub(crate) fn read_in(set: &str, file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!("{}: {e}; write it with `{}`", at.display(), command(set))
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// A set's manifest, `<set>.json`: its provenance (the command, the
/// revision, the card), each input's SHA-256 by its path under the crate,
/// and its guard, named values the tree is held to.
pub(crate) struct Manifest {
    pub set: String,
    pub doc: Value,
}

/// `path` relative to the crate, as a manifest names it.
pub(crate) fn relative(path: &Path) -> String {
    let root = root();
    let canonical = |p: &Path| {
        p.canonicalize()
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    };
    let (root, path) = (canonical(&root), canonical(path));
    let mut up = root.as_path();
    let mut prefix = String::new();
    while !path.starts_with(up) {
        up = up.parent().expect("a common ancestor");
        prefix.push_str("../");
    }
    format!(
        "{prefix}{}",
        path.strip_prefix(up).expect("under it").display()
    )
}

impl Manifest {
    /// Writes `set`'s manifest: the provenance, the digests of `inputs`,
    /// the `guard` and the set's own `record` beside them.
    pub(crate) fn write(
        set: &str,
        inputs: &[PathBuf],
        guard: &BTreeMap<String, Vec<f64>>,
        record: Value,
    ) {
        let digests: serde_json::Map<String, Value> = (inputs.iter())
            .map(|p| {
                let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                (relative(p), json!(fd::sha256(&bytes)))
            })
            .collect();
        let doc = json!({
            "provenance": {
                "command": command(set),
                "revision": fd::revision(),
                "card": fb_core_gpu::device::name(0).unwrap(),
            },
            "inputs": digests,
            "guard": guard,
            "record": record,
        });
        let at = path(&format!("{set}.json"));
        std::fs::write(&at, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        println!("wrote {}", at.display());
    }

    /// `set`'s committed manifest.
    ///
    /// # Panics
    /// If it is missing or unreadable, naming the command that writes it.
    pub(crate) fn read(set: &str) -> Self {
        let at = path(&format!("{set}.json"));
        let text = std::fs::read_to_string(&at)
            .unwrap_or_else(|e| panic!("{}: {e}; write it with `{}`", at.display(), command(set)));
        Self {
            set: set.to_owned(),
            doc: serde_json::from_str(&text).unwrap(),
        }
    }

    /// Whether every input is the file it was written from.
    ///
    /// # Errors
    /// The first input whose digest moved or which is gone, with the
    /// command that writes the set again.
    pub(crate) fn stale(&self) -> Result<(), String> {
        let root = root();
        let inputs = self.doc["inputs"].as_object().ok_or("no inputs")?;
        for (file, recorded) in inputs {
            let now = std::fs::read(root.join(file)).map(|b| fd::sha256(&b));
            if now.as_deref().ok() != recorded.as_str() {
                return Err(format!(
                    "{}'s input {file} is not the file it was written from; write it again \
                     with `{}`",
                    self.set,
                    command(&self.set)
                ));
            }
        }
        Ok(())
    }

    /// The largest move of `got` from the recorded guard, each value
    /// within its name's bar in `bars`.
    ///
    /// # Errors
    /// A name missing from either side or without a bar, a length that
    /// differs, or the first value past its bar, with the command that
    /// writes the set again.
    pub(crate) fn moved(
        &self,
        got: &BTreeMap<String, Vec<f64>>,
        bars: &[(&str, f64)],
    ) -> Result<f64, String> {
        let again = command(&self.set);
        let recorded = self.doc["guard"].as_object().ok_or("no guard")?;
        let names = |m: Vec<&String>| m.into_iter().cloned().collect::<Vec<String>>();
        if names(recorded.keys().collect()) != names(got.keys().collect()) {
            return Err(format!(
                "{}'s guard names {:?}, the run {:?}; write it again with `{again}`",
                self.set,
                recorded.keys().collect::<Vec<_>>(),
                got.keys().collect::<Vec<_>>()
            ));
        }
        let mut worst = 0.0_f64;
        for (name, values) in got {
            let bar = (bars.iter().find(|(n, _)| n == name))
                .ok_or_else(|| format!("no bar for {name}"))?
                .1;
            let want: Vec<f64> = (recorded[name].as_array().ok_or("an array")?.iter())
                .map(|x| x.as_f64().unwrap_or(f64::NAN))
                .collect();
            if want.len() != values.len() {
                return Err(format!(
                    "{}'s {name} holds {} values, the run {}; write it again with `{again}`",
                    self.set,
                    want.len(),
                    values.len()
                ));
            }
            for (w, v) in want.iter().zip(values) {
                let off = (w - v).abs();
                if off.is_nan() || off > bar {
                    return Err(format!(
                        "{}'s {name} moved by {off:e} (bar {bar:e}) since it was written: {v} \
                         against {w}; write it again with `{again}`",
                        self.set
                    ));
                }
                worst = worst.max(off);
            }
        }
        Ok(worst)
    }

    /// The guard: the inputs unchanged and `got` within `bars` of the
    /// recorded values ([`Manifest::stale`], [`Manifest::moved`]); the
    /// largest move.
    ///
    /// # Panics
    /// If either fails, with its message.
    pub(crate) fn hold(&self, got: &BTreeMap<String, Vec<f64>>, bars: &[(&str, f64)]) -> f64 {
        if let Err(e) = self.stale() {
            panic!("{e}");
        }
        self.moved(got, bars).unwrap_or_else(|e| panic!("{e}"))
    }
}
