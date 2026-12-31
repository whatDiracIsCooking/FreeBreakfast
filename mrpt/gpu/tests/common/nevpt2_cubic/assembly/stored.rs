//! The one-root assembly's parts, committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed", its
//! second analytic path): the set `assembly`, [`NAMES`] under SC and PC,
//! which the one-root body's cases compare against, with the point they
//! were computed at.
//!
//! - **The point is stored with the parts.** A part is a function of the
//!   orbitals, the root, the CP columns, the tangents and the multipliers,
//!   and two solves of those differ by their tolerances: the columns by
//!   ‖A⁻¹‖ τ, 66 × 1.1e-10 of columns of order 1 (`responses.json`'s
//!   `inverse_norm`; τ `total`'s), and κ_oo, a quotient by an inactive
//!   gap, by that over the smallest one, 3.0e-3 Eh. That is past the
//!   cases' 1e-10 of a part's largest element. So [`stored`] is the
//!   harness's point with every solved quantity and every array over it
//!   the generator's own bytes, among them the orbitals' signs, the root's
//!   phase and the active orbitals' rotation among themselves, which the
//!   solve leaves where its start had it. A plan that needs the CASSCF's
//!   own operators, H̃ and the Fock among them, builds them at those
//!   orbitals and that root (`Sa::taken_at`), never at a solve's: one from
//!   the stored orbitals turns two virtuals 3.0e-3 Eh apart by what its
//!   ‖g‖ leaves over that gap. The parts and what a case compares with
//!   them then take one point, one (Z, z) and one set of columns, and
//!   differ by their arithmetic, the metric's factor and PC's kept span
//!   included, which the bars hold.
//! - **The files**: `assembly_parts_<sc|pc>.npy`, `[8][3 n_atom]³` in
//!   [`NAMES`]' order, over the assembly's coordinates;
//!   `assembly_point.npy`, one after the other C, the root, h_MO, B_MO,
//!   the CP columns (z_o, z_c), ḣ, κ and ċ; `assembly_point_b_dot.npy`,
//!   Ḃ's pairs q ≤ p, `[3 n_atom][n_mo (n_mo + 1) / 2][n_aux]`;
//!   `assembly_point_<sc|pc>.npy`, z^c, Z, z and X_N. The tangents and
//!   the columns are the state average's, so SC and PC share them.
//! - **The guards.** [`stored`] solves the point again and holds it to the
//!   manifest's energies and projections ([`BARS`]) before a case reads a
//!   part. `nevpt2_cubic_assembly_device` computes every part at the
//!   stored point and holds it to the committed one ([`Parts::miss`]), so
//!   a change of what the probes compute fails there.
//! - **Some parts alone.** Under [`ONLY`], a comma-separated list of
//!   [`NAMES`], the generator keeps the committed point, its guard and the
//!   record, computes those parts at that point and replaces their rows,
//!   the provenance's `parts_written` naming them and their run.
//! - **A part's bar** ([`Parts::bar`]), two evaluations at one point:
//!   1e-10 of its largest element, the same terms through the device's
//!   reductions; `z_terms`' ε (N + κ(M)) times the largest of its k = 2
//!   stencil's magnitudes, `nevpt2_cubic_one_root_casscf_device`'s
//!   ("`z_terms`' bar") without the groups' own, which are small beside
//!   them, computed by the generator over `cas_probe`'s columns, under SC
//!   through |P| on every index, into the record;
//!   under PC plus ε / kept of its largest.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use common::fd;
use common::nevpt2_cubic::point::{self, Point, WATER};
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, command, path, read_in, relative};
use common::nevpt2_reference_point::Inputs;
use common::nevpt2_water::Contraction;
use fb_core::primitives::triangle_len;
use serde_json::json;

use super::{Assembly, PARTS, assembly_parts, cas_probe, plane_projector, projected, scheme};
use crate::common;

/// The set.
pub(crate) const SET: &str = "assembly";
/// The variable naming the parts the generator writes alone, at the
/// committed point.
const ONLY: &str = "FB_ASSEMBLY_PARTS";
/// The committed parts, in their array's order; k = 3's two are the
/// `skeleton` set's.
pub(crate) const NAMES: [&str; 8] = [
    "cas",
    "z_terms",
    "skeleton_second",
    "rotation",
    "product",
    "koo_rows",
    "multiplier_z",
    "multiplier_zc",
];
/// The same terms in another order, of a part's largest element.
const SAME: f64 = 1e-10;
/// The projections' seeds: the tangents' four, then the multipliers'.
const TANGENTS: u64 = 52_082;
const MULTIPLIERS: u64 = 76_750;
/// The guard's bars by name, a fresh solve's against the generator's: the
/// energies' and the tangents' are `point.json`'s, for the same values at
/// the same seeds. The multipliers are projected on unit vectors: (Z, z)
/// move by ‖A⁻¹‖ times two solves' τ, 1.5e-8, and z^c and X_N by the
/// orbitals' ‖A⁻¹‖ ‖g‖, 7e-10, over the smallest gap, 2.2e-7 of
/// themselves, |z^c| under 2e-3.
const BARS: [(&str, f64); 4] = [
    ("e_cas", 1e-9),
    ("e_corr", 1e-9),
    ("multipliers", 1e-7),
    ("tangents", 1e-7),
];
/// Ḃ's asymmetry in (p, q), of its largest element, the generator refuses
/// past: rounding, which the stored pairs drop.
const SYMMETRIC: f64 = 1e-12;

const SCHEMES: [Contraction; 2] = [Contraction::Sc, Contraction::Pc];

/// The committed parts of one contraction.
pub(crate) struct Parts {
    contraction: Contraction,
    parts: Vec<Vec<f64>>,
    /// `z_terms`' summation bound ([`Parts::bar`]).
    z_bar: f64,
    /// ε / kept, 0 under SC.
    kept: f64,
}

/// The committed parts and the point they were computed at.
pub(crate) struct Stored {
    pub point: Point,
    pub parts: Parts,
}

/// The largest |element|.
fn largest(t: &[f64]) -> f64 {
    t.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

impl Parts {
    /// `contraction`'s, from the set's files alone.
    ///
    /// # Panics
    /// If a file is missing or misshapen, naming the command that writes it.
    pub(crate) fn read(contraction: Contraction) -> Self {
        let tag = scheme(contraction);
        let file = format!("assembly_parts_{tag}.npy");
        let (shape, v) = read_in(SET, &file);
        assert!(
            shape.len() == 4 && shape[0] == NAMES.len(),
            "{file}'s shape {shape:?}"
        );
        let z_bar = &Manifest::read(SET).doc["record"]["z_terms_bar"][tag]["bar"];
        Self {
            contraction,
            parts: v
                .chunks(v.len() / NAMES.len())
                .map(<[f64]>::to_vec)
                .collect(),
            z_bar: z_bar.as_f64().expect("the record's z_terms bar"),
            kept: (Reference::read(contraction).least_kept).map_or(0.0, |k| f64::EPSILON / k),
        }
    }

    /// The part `name`, one of [`NAMES`].
    ///
    /// # Panics
    /// If it is none of them.
    pub(crate) fn part(&self, name: &str) -> &[f64] {
        let at = NAMES.iter().position(|n| *n == name);
        &self.parts[at.unwrap_or_else(|| panic!("{name} is no committed part"))]
    }

    /// The bar two evaluations of the part `name` at the stored point are
    /// held to (the module's "A part's bar").
    ///
    /// # Panics
    /// If `name` is none of [`NAMES`].
    pub(crate) fn bar(&self, name: &str) -> f64 {
        let largest = largest(self.part(name));
        match name {
            "z_terms" => self.z_bar + self.kept * largest,
            _ => (SAME + self.kept) * largest,
        }
    }

    /// The largest |`got` − the committed part `name`|.
    ///
    /// # Errors
    /// If it is past [`Parts::bar`] or no number, with the command that
    /// writes the set again.
    pub(crate) fn miss(&self, name: &str, got: &[f64]) -> Result<f64, String> {
        let (want, bar) = (self.part(name), self.bar(name));
        assert_eq!(got.len(), want.len(), "{name}'s extent");
        let miss = (got.iter().zip(want)).fold(0.0_f64, |l, (u, v)| match (u - v).abs() {
            off if off.is_nan() => f64::INFINITY,
            off => l.max(off),
        });
        if miss > bar {
            return Err(format!(
                "{:?} {name} moved by {miss:e} (bar {bar:e}) since it was committed; if the \
                 assembly was meant to change, write it again with `{}`",
                self.contraction,
                command(SET)
            ));
        }
        Ok(miss)
    }
}

impl Stored {
    /// The assembly summed from the committed parts and k = 3's.
    pub(crate) fn summed(&self) -> Assembly {
        let mut parts = assembly_parts(&self.point, &PARTS[..2]);
        parts.extend(NAMES.iter().map(|name| self.parts.part(name).to_vec()));
        super::summed(&self.point, parts)
    }
}

/// `p`'s arrays in `assembly_point.npy`, in its order.
fn shared(p: &mut Point) -> [&mut Vec<f64>; 9] {
    [
        &mut p.water.c,
        &mut p.root,
        &mut p.h_mo,
        &mut p.b_mo,
        &mut p.responses.z_o,
        &mut p.responses.z_c,
        &mut p.tangents.h_dot,
        &mut p.tangents.kappa,
        &mut p.tangents.c_dot,
    ]
}

/// `p`'s arrays in `assembly_point_<scheme>.npy`, in its order.
fn multipliers(p: &mut Point) -> [&mut Vec<f64>; 4] {
    let m = &mut p.multipliers;
    [&mut m.zc, &mut m.z_o, &mut m.z_c, &mut m.x]
}

/// Fills `into`, one after the other, from `file`.
fn fill<const N: usize>(file: &str, into: [&mut Vec<f64>; N]) {
    let (_, v) = read_in(SET, file);
    let mut rest = &v[..];
    for to in into {
        assert!(rest.len() >= to.len(), "{file} is not the point's extent");
        let (head, tail) = rest.split_at(to.len());
        to.copy_from_slice(head);
        rest = tail;
    }
    assert!(rest.is_empty(), "{file} is not the point's extent");
}

/// The (p, q) pairs q ≤ p of `n_mo` orbitals, in Ḃ's stored order.
fn lower_pairs(m: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m).flat_map(|p| (0..=p).map(move |q| (p, q)))
}

/// `fresh`, a solve of the harness's point, with the generator's arrays in
/// place of its own. What no part reads is emptied, so a case that came to
/// read it would not take another solve's.
///
/// # Panics
/// If a file is missing or not the point's extent.
fn restored(mut fresh: Point) -> Point {
    let tag = scheme(fresh.contraction);
    fill("assembly_point.npy", shared(&mut fresh));
    fill(
        &format!("assembly_point_{tag}.npy"),
        multipliers(&mut fresh),
    );
    let (n, m) = (fresh.coordinates(), fresh.water.n_mo);
    let q = fresh.b_mo.len() / (m * m);
    let (shape, v) = read_in(SET, "assembly_point_b_dot.npy");
    assert_eq!(shape, [n, triangle_len(m), q], "assembly_point_b_dot.npy");
    let mut rows = v.chunks(q);
    for block in fresh.tangents.b_dot.chunks_mut(q * m * m) {
        for (i, j) in lower_pairs(m) {
            let row = rows.next().expect("the shape's rows");
            for at in [i * m + j, j * m + i] {
                block[at * q..(at + 1) * q].copy_from_slice(row);
            }
        }
    }
    let record = Manifest::read(SET).doc["record"]["gradient_norm"].as_f64();
    fresh.gradient_norm = record.expect("the record's ‖g‖");
    fresh.responses = Inputs {
        z_o: std::mem::take(&mut fresh.responses.z_o),
        z_c: std::mem::take(&mut fresh.responses.z_c),
        ..Inputs::default()
    };
    fresh.multipliers.h_bar = Vec::new();
    fresh.multipliers.lambda = Vec::new();
    fresh.nuclear_gradient = Vec::new();
    fresh.f_sa = Vec::new();
    fresh
}

/// The guard's values at the two points (the module's "The guards"): each
/// coordinate's tangent on seeded weights, and each contraction's
/// multipliers.
fn guard([sc, pc]: [&mut Point; 2]) -> BTreeMap<String, Vec<f64>> {
    let on = |seed: u64, v: &[f64]| -> f64 {
        let unit = fd::direction(seed, v.len());
        v.iter().zip(&unit).map(|(v, u)| v * u).sum()
    };
    let energies = vec![
        sc.multipliers.report.energies.total,
        pc.multipliers.report.energies.total,
    ];
    let n = sc.coordinates();
    let t = &sc.tangents;
    let tangents = (TANGENTS..)
        .zip([&t.h_dot, &t.b_dot, &t.kappa, &t.c_dot])
        .flat_map(|(seed, of)| of.chunks(of.len() / n).map(move |v| on(seed, v)))
        .collect();
    let e_cas = vec![sc.e_cas];
    let multipliers = [sc, pc]
        .into_iter()
        .flat_map(|p| {
            let of = (MULTIPLIERS..).zip(multipliers(p));
            of.map(|(seed, v)| on(seed, v)).collect::<Vec<f64>>()
        })
        .collect();
    [
        ("e_cas", e_cas),
        ("e_corr", energies),
        ("multipliers", multipliers),
        ("tangents", tangents),
    ]
    .map(|(name, v)| (name.to_owned(), v))
    .into()
}

/// A solve of the harness's point under each contraction, the caller's own.
fn solved() -> [Point; 2] {
    SCHEMES.map(|c| Point::on(&WATER, c, &[]).0)
}

/// The committed parts under `contraction` and their point, read once a
/// process, the guard held first (the module's "The guards").
///
/// # Panics
/// If a file is missing or the set is stale, naming the command that writes
/// it again, or a plan of the point fails.
pub(crate) fn stored(contraction: Contraction) -> &'static Stored {
    static STORED: OnceLock<[Stored; 2]> = OnceLock::new();
    let both = STORED.get_or_init(|| {
        let start = std::time::Instant::now();
        let mut fresh = solved();
        let moved = Manifest::read(SET).hold(&guard(fresh.each_mut()), &BARS);
        println!(
            "{SET}: the point's guard moved {moved:.2e}, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        fresh.map(|p| Stored {
            parts: Parts::read(p.contraction),
            point: restored(p),
        })
    });
    &both[usize::from(contraction == Contraction::Pc)]
}

/// Writes `v` as `file`; its path, an input of the manifest.
fn write_file(file: &str, shape: &[usize], v: &[f64]) -> PathBuf {
    let at = path(file);
    fb_io::npy::write_npy_c(&at, shape, v).unwrap();
    println!("wrote {}", at.display());
    at
}

/// The manifest's `text` with `doc`'s inputs and provenance in place of its
/// own, the guard's and the record's numbers left as they are written: read
/// and printed again, a number moves by its last bit.
fn resourced(text: &str, doc: &serde_json::Value) -> String {
    let (head, rest) = text.split_once("  \"inputs\": ").expect("the inputs");
    let (_, tail) = rest.split_once("  \"record\": ").expect("the record");
    let between = json!({"inputs": doc["inputs"], "provenance": doc["provenance"]});
    let between = serde_json::to_string_pretty(&between).unwrap();
    let between = between.trim_start_matches("{\n").trim_end_matches("\n}");
    format!("{head}{between},\n  \"record\": {tail}")
}

/// The generator's body under [`ONLY`]: the parts `names` at the committed
/// point, their rows of the parts' files, and those files' digests.
///
/// # Panics
/// If a name is none of [`NAMES`], a plan fails or a file cannot be written.
fn write_parts(names: &[&str]) {
    let of = |name: &str| NAMES.iter().position(|n| *n == name);
    let rows: Vec<usize> = (names.iter())
        .map(|name| of(name).unwrap_or_else(|| panic!("{name} is no committed part")))
        .collect();
    let mut manifest = Manifest::read(SET);
    for contraction in SCHEMES {
        let committed = stored(contraction);
        let n = committed.point.coordinates();
        let mut parts = committed.parts.parts.clone();
        for (&row, part) in rows.iter().zip(assembly_parts(&committed.point, names)) {
            parts[row] = part;
        }
        let file = format!("assembly_parts_{}.npy", scheme(contraction));
        let at = write_file(&file, &[NAMES.len(), n, n, n], &parts.concat());
        let digest = fd::sha256(&std::fs::read(&at).unwrap());
        manifest.doc["inputs"][relative(&at)] = json!(digest);
    }
    manifest.doc["provenance"]["parts_written"] = json!({
        "parts": names,
        "command": format!("{ONLY}={} {}", names.join(","), command(SET)),
        "revision": fd::revision(),
        "card": fb_core_gpu::device::name(0).unwrap(),
    });
    let at = path(&format!("{SET}.json"));
    let text = resourced(&std::fs::read_to_string(&at).unwrap(), &manifest.doc);
    std::fs::write(at, text).unwrap();
}

/// The generator's body: the point under each contraction and its files,
/// then each part at the point read back from them, and the manifest; under
/// [`ONLY`], those parts at the committed point.
///
/// # Panics
/// If a plan fails, Ḃ is not symmetric to rounding or a file cannot be
/// written.
pub(crate) fn write() {
    if let Ok(names) = std::env::var(ONLY) {
        return write_parts(&names.split(',').collect::<Vec<_>>());
    }
    let start = std::time::Instant::now();
    let mut fresh = solved();
    let values = guard(fresh.each_mut());
    let gradient_norm = fresh.iter().fold(0.0_f64, |l, p| l.max(p.gradient_norm));

    let flat = |of: &[&mut Vec<f64>]| {
        of.iter()
            .flat_map(|v| v.iter().copied())
            .collect::<Vec<f64>>()
    };
    let all = flat(&shared(&mut fresh[0]));
    let mut files = vec![write_file("assembly_point.npy", &[all.len()], &all)];
    let p = &fresh[0];
    let (n, m) = (p.coordinates(), p.water.n_mo);
    let q = p.b_mo.len() / (m * m);
    let (mut rows, mut asymmetry) = (Vec::new(), 0.0_f64);
    for block in p.tangents.b_dot.chunks(q * m * m) {
        for (i, j) in lower_pairs(m) {
            let row = |at: usize| &block[at * q..(at + 1) * q];
            let (lower, upper) = (row(i * m + j), row(j * m + i));
            asymmetry = (lower.iter().zip(upper)).fold(asymmetry, |l, (u, v)| l.max((u - v).abs()));
            rows.extend_from_slice(lower);
        }
    }
    let of = largest(&p.tangents.b_dot);
    println!("Ḃ's asymmetry {asymmetry:.2e} of {of:.2e}");
    assert!(asymmetry <= SYMMETRIC * of, "Ḃ is not symmetric in (p, q)");
    files.push(write_file(
        "assembly_point_b_dot.npy",
        &[n, triangle_len(m), q],
        &rows,
    ));
    for p in &mut fresh {
        let file = format!("assembly_point_{}.npy", scheme(p.contraction));
        let all = flat(&multipliers(p));
        files.push(write_file(&file, &[all.len()], &all));
    }
    // `restored` reads ‖g‖ from the record: the manifest first, the parts'
    // own entries after.
    let mut record = json!({
        "gradient_norm": gradient_norm,
        "layout": {
            "parts": NAMES,
            "point": ["c", "root", "h_mo", "b_mo", "z_o", "z_c", "h_dot", "kappa", "c_dot"],
            "point_<scheme>": ["zc", "Z", "z", "X_N"],
            "tangents": {"seed": TANGENTS, "of": ["h_dot", "b_dot", "kappa", "c_dot"]},
            "multipliers": {"seed": MULTIPLIERS, "of": ["zc", "Z", "z", "X_N"]},
        },
        "pc_floor": point::PC_FLOOR,
        "z_terms_bar": {},
    });
    Manifest::write(SET, &files, &values, record.clone());

    for p in fresh.map(restored) {
        let tag = scheme(p.contraction);
        let begun = std::time::Instant::now();
        let parts = assembly_parts(&p, &NAMES);
        println!("{tag}: the parts, {:.1} s", begun.elapsed().as_secs_f64());
        files.push(write_file(
            &format!("assembly_parts_{tag}.npy"),
            &[NAMES.len(), n, n, n],
            &parts.concat(),
        ));
        let (mut stencil, condition) =
            (cas_probe::probe_with(&p, true).magnitudes).expect("the magnitudes were asked for");
        if p.contraction == Contraction::Sc {
            // |P| on every index bounds the projected sum's magnitudes.
            let abs: Vec<f64> = plane_projector(&p).iter().map(|x| x.abs()).collect();
            stencil = projected(&stencil, &abs, n);
        }
        let reduction = ((p.water.c.len() / m).pow(2) * q) as f64;
        let bar = f64::EPSILON * (reduction + condition) * largest(&stencil);
        println!(
            "{tag}: z_terms' bar {bar:.3e}, {:.1} s",
            begun.elapsed().as_secs_f64()
        );
        record["z_terms_bar"][tag] = json!({
            "bar": bar,
            "reduction": reduction,
            "condition": condition,
            "stencil": largest(&stencil),
        });
    }
    files.extend(point::inputs());
    files.push(path("point.json"));
    for tag in SCHEMES.map(scheme) {
        for of in ["responses_zx", "zcx", "b_shares"] {
            files.push(path(&format!("{of}_{tag}.npy")));
        }
    }
    Manifest::write(SET, &files, &values, record);
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

/// The fast check of the committed set: its inputs are unchanged, and a
/// changed input, a changed guard value and a changed part each fail,
/// naming the command; and [`resourced`] keeps the rest of the manifest.
///
/// # Panics
/// If one does not hold.
pub(crate) fn the_guard_fails_on_a_changed_part() {
    let again = command(SET);
    let mut manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let text = std::fs::read_to_string(path(&format!("{SET}.json"))).unwrap();
    assert_eq!(resourced(&text, &manifest.doc), text);
    let recorded: BTreeMap<String, Vec<f64>> =
        serde_json::from_value(manifest.doc["guard"].clone()).unwrap();
    assert_eq!(manifest.moved(&recorded, &BARS), Ok(0.0));
    for (name, bar) in BARS {
        let mut changed = recorded.clone();
        changed.get_mut(name).unwrap()[0] += 2.0 * bar;
        let e = manifest.moved(&changed, &BARS).expect_err(name);
        assert!(e.contains(name) && e.contains(&again), "{name}: {e}");
    }
    for contraction in SCHEMES {
        let parts = Parts::read(contraction);
        for name in NAMES {
            let mut changed = parts.part(name).to_vec();
            assert_eq!(parts.miss(name, &changed), Ok(0.0));
            let at = changed.len() / 2;
            changed[at] += 2.0 * parts.bar(name);
            let e = parts.miss(name, &changed).expect_err(name);
            assert!(e.contains(name) && e.contains(&again), "{name}: {e}");
        }
    }
    let inputs = manifest.doc["inputs"].as_object_mut().unwrap();
    let part = "tests/data/nevpt2_cubic_point/assembly_parts_sc.npy";
    assert!(inputs.contains_key(part), "the parts are inputs");
    inputs[part] = json!("0".repeat(64));
    let e = manifest.stale().unwrap_err();
    assert!(e.contains(part) && e.contains(&again), "{e}");
}
