//! Holds the finite-difference references (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed").
//!
//! They are each test file's directional differences, taken once by its
//! generator case and committed under `tests/data/`, with the command that
//! writes them, the card and the revision, and a guard value the checks hold
//! the tree to, so a change to the code the differences were taken from
//! fails the check naming the command.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::testing::Seeded;
use serde_json::{Value, json};

/// The variable that makes a generator case write its file; without it the
/// case returns at once, so no gate recomputes a difference.
pub const WRITE: &str = "FB_WRITE_FD_REFERENCES";

/// Whether this run writes the references: only in a build with the debug
/// contracts on, [`command`]'s `--profile fd`, so a case that breaks a
/// callee's `#[debug_requires]` panics before its reference is written.
///
/// # Panics
/// If [`WRITE`] is set in a build without debug assertions (`--release`),
/// naming the profile.
pub fn writing() -> bool {
    let on = std::env::var(WRITE).is_ok_and(|v| v == "1");
    assert!(
        !on || cfg!(debug_assertions),
        "{WRITE}=1 in a build without debug assertions: a generator runs under \
         `cargo test --profile fd`, so its callees' debug contracts hold"
    );
    on
}

/// Returns the command that writes `test`'s references.
///
/// It runs its generator case, `writes_the_difference_references` of the
/// module `test` of the device binary, alone, under the `fd` profile
/// (release's code, its debug contracts on) and [`WRITE`]. `package` is the
/// caller's own, the crate its device binary is built in (its
/// `CARGO_PKG_NAME`).
pub fn command(package: &str, test: &str) -> String {
    format!(
        "{WRITE}=1 cargo test --profile fd --locked -p {package} --test device -- \
         --include-ignored --exact {test}::writes_the_difference_references --test-threads=1"
    )
}

/// `test`'s reference file, `<test>_fd.json` under `data`, the `tests/data`
/// of the crate whose case writes it.
pub fn path(data: &Path, test: &str) -> PathBuf {
    data.join(format!("{test}_fd.json"))
}

/// One case's reference: the guard value at the undisplaced geometry and
/// the difference along each direction.
pub struct Case {
    /// The guard value at the undisplaced geometry.
    pub value: Vec<f64>,
    /// The difference along each direction.
    pub difference: Vec<Vec<f64>>,
}

/// The step, the seed of `Γ` (0 where the quantity is contracted with no
/// random one) and the directions' seeds a reference was taken at, which a
/// check must share.
pub struct Taken {
    /// The step.
    pub h: f64,
    /// Γ's seed, 0 where the quantity is contracted with no random one.
    pub seed: u64,
    /// The directions' seeds.
    pub directions: [u64; 2],
}

/// A unit direction in `n` coordinates from `seed`: uniform entries in
/// [-1, 1) (splitmix64), normalized, so every atom moves along a skew line.
pub fn direction(seed: u64, n: usize) -> Vec<f64> {
    let v = Seeded::splitmix64(seed).uniform(n);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// `Σ_x m[x n + y] v[x]` for each `y`: the derivative of the differenced
/// vector along `v`, `m` the `n × n` derivative with the coordinate moved
/// first.
pub fn along(m: &[f64], v: &[f64]) -> Vec<f64> {
    let n = v.len();
    (0..n)
        .map(|y| (0..n).map(|x| m[x * n + y] * v[x]).sum())
        .collect()
}

/// The largest `|a_i - b_i|`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the lengths");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `test`'s committed reference for `key` under `data` ([`path`]), taken
/// at `taken`.
///
/// # Panics
/// If the file, the case or its parameters are missing or differ, naming
/// the command that writes it again.
pub fn read(package: &str, data: &Path, test: &str, taken: &Taken, key: &str) -> Case {
    let again = command(package, test);
    let path = path(data, test);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; write it with `{again}`", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert!(
        doc["h"].as_f64() == Some(taken.h)
            && doc["seed"].as_u64() == Some(taken.seed)
            && doc["directions"] == json!(taken.directions),
        "{} was taken at another step, seed or direction; write it again with `{again}`",
        path.display()
    );
    let case = &doc["cases"][key];
    assert!(
        case.is_object(),
        "{} has no case {key}; write it again with `{again}`",
        path.display()
    );
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    Case {
        value: floats(&case["value"]),
        difference: case["difference"]
            .as_array()
            .unwrap()
            .iter()
            .map(floats)
            .collect(),
    }
}

/// The guard: `got`, the differenced quantity at the undisplaced geometry,
/// against the reference's `value` within `bar`.
///
/// # Panics
/// If it moved past `bar`, naming the command that writes the reference
/// again.
pub fn guard(package: &str, test: &str, reference: &Case, got: &[f64], bar: f64) -> f64 {
    guard_each(package, test, reference, got, &vec![bar; got.len()])
}

/// [`guard`] with a bar of its own per value, where one of them carries the
/// point's conditioning ([`conditioned`]).
///
/// # Panics
/// If a value moved past its bar, naming the command that writes the
/// reference again.
pub fn guard_each(package: &str, test: &str, reference: &Case, got: &[f64], bars: &[f64]) -> f64 {
    let moved_by = worst(got, &reference.value);
    for ((x, y), bar) in got.iter().zip(&reference.value).zip(bars) {
        let moved = (x - y).abs();
        assert!(
            moved <= *bar,
            "the differenced quantity moved by {moved:e} (bar {bar:e}) since the reference was \
             taken: write it again with `{}`",
            command(package, test)
        );
    }
    moved_by
}

/// Returns each input's share x_i ∂f/∂x_i of the contracted first tangent
/// f(x) = ⟨w, Ė(x; ẋ)⟩, the bars E's gradient.
///
/// The shares are taken from their second tangents `plus` and `minus` along
/// the straight lines ẋ + w and ẋ − w: ∂f/∂x is ∇³E[ẋ, w, ·], and ∇³E is
/// symmetric, so it is a quarter of their difference.
#[debug_requires(
    eq!(x.len(), plus.len()) && eq!(x.len(), minus.len()),
    "a tangent an input"
)]
pub fn shares(x: &[f64], plus: &[f64], minus: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(plus.iter().zip(minus))
        .map(|(x, (p, m))| 0.25 * x * (p - m))
        .collect()
}

/// [`conditioned`]'s norms: 2 m √ln(2 / p) at m = 4 and p = 1e-9.
const NORMS: f64 = 37.0;

/// The bar of a guard whose value f is ill-conditioned at the point:
/// `path`, the bar of its own arithmetic, plus what two cards' rounding of
/// the inputs moves it by, `shares` the a_i = x_i ∂f/∂x_i ([`shares`]).
///
/// A card's f is the exact one at inputs each moved by at most m = 4 ulp,
/// x_i (1 + δ_i), |δ_i| ≤ m ε, the δ independent and of mean zero. So two
/// cards differ, to first order, by Σ_i a_i (δ_i − δ′_i), and Hoeffding's
/// inequality bounds the chance that this passes t by
/// 2 exp(−t² / (2 m ε ‖a‖)²), which is p = 1e-9 at t = 2 m √ln(2 / p) ε ‖a‖,
/// 37 ε ‖a‖. Nothing in it is sampled or fitted: ‖a‖ is computed at the
/// point, whatever the card.
pub fn conditioned(path: f64, shares: &[f64]) -> f64 {
    path + NORMS * f64::EPSILON * norm(shares)
}

/// ‖a‖.
fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// How many bars a [`Stale`] input moves the value by, root mean square.
const STALE: f64 = 1e3;

/// A guard's control: every input changed by a seeded random fraction
/// within `by` of itself, chosen so the value should move by about
/// a thousand of the guard's `bar`.
pub struct Stale {
    /// The changed inputs.
    pub x: Vec<f64>,
    /// The bound of each input's fraction.
    pub by: f64,
    /// The move the shares predict.
    predicted: f64,
    bar: f64,
}

impl Stale {
    /// `x` with every input changed from `seed`, `shares` the value's
    /// derivative to each input's relative change ([`shares`]) and `bar` the
    /// guard's.
    pub fn new(seed: u64, x: &[f64], shares: &[f64], bar: f64) -> Stale {
        let turn = Seeded::splitmix64(seed).uniform(x.len());
        let by = STALE * 3.0_f64.sqrt() * bar / norm(shares);
        Stale {
            x: x.iter().zip(&turn).map(|(x, d)| x + by * d * x).collect(),
            by,
            predicted: by * shares.iter().zip(&turn).map(|(a, d)| a * d).sum::<f64>(),
            bar,
        }
    }

    /// Holds the control: `got`, the value at the changed inputs, is past
    /// the bar of the reference's, so [`guard_each`] would fail it, and off
    /// `value`, the point's, by what the shares predict to a hundredth of
    /// its size, so the bar is made of the guarded value's own derivative.
    ///
    /// # Panics
    /// If either does not hold.
    pub fn caught(&self, what: &str, got: f64, value: f64, reference: f64) {
        let (moved, off) = ((got - reference).abs(), got - value - self.predicted);
        eprintln!(
            "{what}: the guard's bar {:.1e}; every input changed within {:.1e} of itself moves \
             the value by {moved:.1e}, {:.0} bars, {off:.1e} off the predicted {:.1e}",
            self.bar,
            self.by,
            moved / self.bar,
            self.predicted
        );
        assert!(
            moved > self.bar,
            "{what}: a stale reference passes, {moved:e} within {:e}",
            self.bar
        );
        assert!(
            off.abs() <= 1e-2 * STALE * self.bar,
            "{what}: the value moved {off:e} off the {:e} its shares predict",
            self.predicted
        );
    }
}

/// Writes `test`'s reference file under `data` ([`path`]).
///
/// It holds `cases` by key, taken at `taken`, with the command, the card
/// (GPU 0 as the runtime names it, the card the run used:
/// `fb_core_gpu::device::name`) and the revision.
///
/// # Panics
/// If GPU 0's name cannot be read or the file cannot be written.
pub fn write(
    package: &str,
    data: &Path,
    test: &str,
    taken: &Taken,
    cases: &BTreeMap<String, Case>,
) {
    let doc = json!({
        "provenance": {
            "command": command(package, test),
            "revision": revision(),
            "card": fb_core_gpu::device::name(0).unwrap(),
        },
        "h": taken.h,
        "seed": taken.seed,
        "directions": taken.directions,
        "cases": cases
            .iter()
            .map(|(k, c)| (k.clone(), json!({"value": c.value, "difference": c.difference})))
            .collect::<serde_json::Map<String, Value>>(),
    });
    let path = path(data, test);
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

/// The checkout's revision, `-dirty` when its tree differs from it.
pub fn revision() -> String {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .unwrap_or_default()
    };
    let rev = git(&["rev-parse", "--short=12", "HEAD"]);
    if git(&["status", "--porcelain", "--untracked-files=no"]).is_empty() {
        rev
    } else {
        format!("{rev}-dirty")
    }
}

/// The SHA-256 of `bytes` (FIPS 180-4), lower-case hex: a committed
/// input's digest, which a reference's manifest records.
#[expect(
    clippy::too_many_lines,
    reason = "FIPS 180-4's constants, padding and rounds, as the standard lists them"
)]
pub fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut message = bytes.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((bytes.len() as u64) * 8).to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}
