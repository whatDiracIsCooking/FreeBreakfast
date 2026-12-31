//! A config of `examples/` through the binary, as the end-to-end cases
//! and the cubics' checks on an example's files run one: in a copy of
//! `examples/`, a directory of its own under cargo's
//! `CARGO_TARGET_TMPDIR`, its products in the copy's `fbf_output`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `examples/<file>`.
pub(crate) fn example(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../examples")
        .join(file)
}

/// A fresh, empty working directory named `name`.
pub(crate) fn workdir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fresh copy of `examples/`' files in a working directory named `name`.
pub(crate) fn examples_copy(name: &str) -> PathBuf {
    let cwd = workdir(name);
    for entry in std::fs::read_dir(example("")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), cwd.join(entry.file_name())).unwrap();
    }
    cwd
}

/// `fbf <config>` run in `cwd`, its output printed.
pub(crate) fn free_breakfast(cwd: &Path, config: &Path) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_fbf"))
        .arg(config)
        .current_dir(cwd)
        .output()
        .expect("fbf starts");
    println!("{}", String::from_utf8_lossy(&out.stdout));
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    out
}

/// The example `file` through the binary in a fresh copy of `examples/`
/// named `name`: [`ran_in`].
pub(crate) fn ran(name: &str, file: &str) -> PathBuf {
    let cwd = examples_copy(name);
    ran_in(name, &cwd, &cwd.join(file)).0
}

/// `config` through the binary in `cwd`: exit 0, no error logged, the
/// record written into `fbf_output` beside it, `budget.txt`'s unbudgeted
/// row the execute's heap growth, measured by the binary's allocation
/// record, and `timing.json`'s `cards` the runtime's names of the cards,
/// gpu0's among them (`fb_core_gpu::device::name`). Returns that
/// directory and the run's output.
pub(crate) fn ran_in(name: &str, cwd: &Path, config: &Path) -> (PathBuf, Output) {
    let out = free_breakfast(cwd, config);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{name} exits 0");
    assert!(stdout.contains("completed: 0 errors"), "{name}: {stdout}");
    let dir = config.parent().unwrap().join("fbf_output");
    for file in ["budget.txt", "timing.json", "config.toml"] {
        assert!(dir.join(file).exists(), "{name}: {file} is written");
    }
    let table = std::fs::read_to_string(dir.join("budget.txt")).unwrap();
    assert!(
        table.contains("heap, unbudgeted: the last execute's peak growth"),
        "{name}: {table}"
    );
    let timing: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("timing.json")).unwrap()).unwrap();
    let cards: Vec<&str> = timing["cards"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: timing.json has no cards"))
        .iter()
        .map(|c| c.as_str().unwrap_or_default())
        .collect();
    let gpu0 = fb_core_gpu::device::name(0).unwrap();
    assert!(
        cards.iter().all(|c| !c.is_empty()) && cards.contains(&gpu0.as_str()),
        "{name}: timing.json's cards {cards:?}, and gpu0 is {gpu0}"
    );
    (dir, out)
}

/// `nac.json` of a QD-NEVPT2 coupling's run in `dir`, printed: its
/// `eigenvectors`, H_eff's R over the roots, `nevpt2_response.json`'s
/// bitwise, one run's numbers in both.
pub(crate) fn qd_nac_json(dir: &Path) -> String {
    let read = |file: &str| {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        let json: serde_json::Value = serde_json::from_str(&text).expect(file);
        (text, json)
    };
    let ((_, response), (text, nac)) = (read("nevpt2_response.json"), read("nac.json"));
    let count = |key: &str| nac[key].as_array().expect(key).len();
    assert_eq!(count("eigenvectors"), count("eigenvalues").pow(2), "{text}");
    assert_eq!(
        response["quasi_degenerate"]["eigenvectors"], nac["eigenvectors"],
        "H_eff's eigenvectors"
    );
    text
}
