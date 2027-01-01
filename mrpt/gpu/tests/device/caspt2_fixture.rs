//! The oracle's cases of `tests/data/caspt2/` on the host and on GPU 0,
//! shared by the `caspt2_*_device.rs` modules: the closed- and
//! open-shell manifests (`manifest_of`), the RAS goldens' (`raspt2/`,
//! [`RAS_CASES`], each with its spec) and the core-excited ones' (`hexs/`,
//! [`HEXS_CASES`]), each case's h, B, f, E0, B
//! blocks, F^I, CI vector and dm1 to dm3 on the host, dm4f by
//! `fb_ci::rdm::rdm4_f` over the state's f_tu, the [`Inputs`] over them,
//! the oracle's labels as PC's (`relabel`), a reference's roots on the host
//! ([`Raw`]) and the state body over them (`state`), and the pieces'
//! common steps: a manifest's shifts (`runs`), its arrays (`numbers`), a
//! device copy of an array or a string set (`device`, `strings`) and the
//! coupled solve (`solved`).

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::{Parity, rdm4_f, rdm4_f_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, syevd_lwork};
use fb_core_gpu::testing;
use fb_mcscf::{casci, ras};
use fb_mrpt::caspt2::state::{Reference, Results, Spans};
use fb_mrpt::caspt2::{
    Canonical, Inputs, Options, Refilling, Shift, Solution, Space, solve, solve_scratch,
};
use fb_mrpt::class::Class;
use fb_mrpt::integrals::{Counts, MoBlocks};

use crate::nevpt2_reference::npy;

/// Every case of the oracle's.
pub(crate) const CASES: [&str; 7] = [
    "h2o_631g_cas00_rhf",
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas22_random",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_random",
    "h2o_631g_cas44_casci",
    "h2o_631g_cas44_casscf_fc",
];

/// The oracle's open-shell cases (`caspt2_open_shell.json`): a doublet
/// and a triplet.
pub(crate) const OPEN_SHELLS: [&str; 2] = ["nh2_631g_cas33_casscf", "ch2_631g_cas44_casscf"];

/// The RAS goldens' cases (`raspt2/raspt2.json`), state-specific: the
/// RASSCF, its average's first root over the average's Fock, the doublet,
/// the RASCI, the seeded random vector and the control at limits that do
/// not bind, which has no spec.
pub(crate) const RAS_CASES: [&str; 6] = [
    "nh3_str2_631g_ras121",
    "nh3_str2_631g_ras121_sa2",
    "nh3_cation_631g_ras112",
    "h2o_631g_ras222",
    "nh3_str2_631g_ras121_random",
    "nh3_str2_631g_cas44",
];
/// The RAS goldens' manifest, under `tests/data/caspt2/`.
pub(crate) const RAS_MANIFEST: &str = "raspt2/raspt2.json";

/// The core-excited goldens' RASPT2 cases with arrays
/// (`hexs/hexs.json`): each molecule's lowest root at its own minimum, and
/// the second root of its four-root average.
pub(crate) const HEXS_CASES: [&str; 4] = [
    "h2o_631g_hexs114_ss_pt2",
    "nh3_str2_631g_hexs114_ss_pt2",
    "h2o_631g_hexs114_sa4_pt2",
    "nh3_str2_631g_hexs114_sa4_pt2",
];
/// The core-excited goldens' manifest, under `tests/data/caspt2/`.
pub(crate) const HEXS_MANIFEST: &str = "hexs/hexs.json";

/// The PT2 transition density's goldens, under `tests/data/`.
pub(crate) const DENSITY: &str = "caspt2_nac/pt2_transition_density/";

/// The oracle's manifest.
pub(crate) fn manifest() -> serde_json::Value {
    manifest_of("caspt2_cases.json")
}

/// The oracle's manifest `document` under `tests/data/caspt2/`.
pub(crate) fn manifest_of(document: &str) -> serde_json::Value {
    let path = crate::common::mcscf_data_dir()
        .join("caspt2")
        .join(document);
    let text = std::fs::read_to_string(path).expect("the manifest");
    serde_json::from_str(&text).expect("the manifest")
}

/// `E_pq v` over the CI vector `v` (`n_α × n_β`, Fortran order).
pub(crate) fn apply(
    n: usize,
    (alpha, beta): (&StringSet, &StringSet),
    (p, q): (usize, usize),
    v: &[f64],
) -> Vec<f64> {
    let (na, nb) = (alpha.count(), beta.count());
    let mut w = vec![0.0; v.len()];
    for ia in 0..na {
        for link in alpha.replacements(ia) {
            if link.target == u32::MAX || (link.p as usize, link.q as usize) != (p, q) {
                continue;
            }
            let (j, sign) = (link.target as usize, f64::from(link.sign));
            for ib in 0..nb {
                w[j + na * ib] += sign * v[ia + na * ib];
            }
        }
    }
    for ib in 0..nb {
        for link in beta.replacements(ib) {
            if link.target == u32::MAX || (link.p as usize, link.q as usize) != (p, q) {
                continue;
            }
            let (j, sign) = (link.target as usize, f64::from(link.sign));
            for ia in 0..na {
                w[ia + na * j] += sign * v[ia + na * ib];
            }
        }
    }
    let _ = n;
    w
}

/// dm1, dm2 and dm3 of `ci`, `⟨E_pq⟩`, `⟨E_pq E_rs⟩` and
/// `⟨E_pq E_rs E_tu⟩` row-major: `⟨c| E_pq = (E_qp |c⟩)ᵀ` against
/// `E_rs E_tu |c⟩`.
pub(crate) fn rdms(n: usize, electrons: (usize, usize), ci: &[f64]) -> [Vec<f64>; 3] {
    if n == 0 {
        return [vec![], vec![], vec![]];
    }
    let sets = (
        &StringSet::new(n, electrons.0).unwrap(),
        &StringSet::new(n, electrons.1).unwrap(),
    );
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let one: Vec<Vec<f64>> = (0..n * n)
        .map(|k| apply(n, sets, (k / n, k % n), ci))
        .collect();
    let two: Vec<Vec<f64>> = (0..n.pow(4))
        .map(|k| {
            apply(
                n,
                sets,
                (k / n.pow(3), (k / (n * n)) % n),
                &one[k % (n * n)],
            )
        })
        .collect();
    let bra = |pq: usize| &one[(pq % n) * n + pq / n];
    let dm1 = (0..n * n).map(|pq| dot(bra(pq), ci)).collect();
    let dm2 = (0..n.pow(4))
        .map(|k| dot(bra(k / (n * n)), &one[k % (n * n)]))
        .collect();
    let dm3 = (0..n.pow(6))
        .map(|k| dot(bra(k / n.pow(4)), &two[k % n.pow(4)]))
        .collect();
    [dm1, dm2, dm3]
}

/// dm1 of `ci` (`n_α × n_β`, Fortran) over `n` orbitals holding
/// `electrons`, `⟨E_pq⟩` row-major.
pub(crate) fn dm1_of(n: usize, electrons: (usize, usize), ci: &[f64]) -> Vec<f64> {
    let [dm1, ..] = rdms(n, electrons, ci);
    dm1
}

/// One case's oracle arrays on the host.
pub(crate) struct Case {
    pub(crate) name: &'static str,
    /// Its arrays' directory under `tests/data/`.
    pub(crate) dir: String,
    /// A RAS case's spec; none over a CAS, the RAS control's among them.
    pub(crate) ras: Option<ras::Spec>,
    /// What its [`Inputs`] do with the core-refilling functions.
    pub(crate) refilling: Refilling,
    pub(crate) space: Space,
    pub(crate) canonical: Canonical,
    pub(crate) e0: f64,
    fock: Vec<f64>,
    /// F^I = h + Σ_i [2 (pq|ii) − (pi|iq)] over the whole core, `n_mo²`.
    inactive: Vec<f64>,
    /// The CI vector in `fb_ci`'s full layout, `[α][β]`, and its strings.
    pub(crate) ci: Vec<f64>,
    pub(crate) electrons: (usize, usize),
    /// h in the oracle's orbitals, `n_mo²` row-major.
    pub(crate) h: Vec<f64>,
    /// B there, `[p][q][Q]` over every orbital.
    pub(crate) b: Vec<f64>,
    /// B_aa, B_ca, B_va, B_cv and B_vc, `[x][y][Q]`, the correlated core's.
    blocks: [Vec<f64>; 5],
    rdms: [Vec<f64>; 3],
    pub(crate) record: serde_json::Value,
}

impl Case {
    /// The closed-shell manifest's case `name`.
    pub(crate) fn read(name: &'static str) -> Self {
        Self::read_in("caspt2_cases.json", name)
    }

    /// The open-shell manifest's case `name` ([`OPEN_SHELLS`]).
    pub(crate) fn open_shell(name: &'static str) -> Self {
        Self::read_in("caspt2_open_shell.json", name)
    }

    /// The RAS goldens' case `name` ([`RAS_CASES`]).
    pub(crate) fn ras(name: &'static str) -> Self {
        Self::read_in(RAS_MANIFEST, name)
    }

    /// The core-excited goldens' case `name` ([`HEXS_CASES`]), its record
    /// the case's with the root's its arrays are of.
    pub(crate) fn hexs(name: &'static str) -> Self {
        let manifest = manifest_of(HEXS_MANIFEST);
        let mut c = manifest["cases"][name].clone();
        let at = c["arrays_root"].as_u64().expect("arrays_root") as usize;
        let root = c["roots"][at].as_object().expect("the root").clone();
        let record = c.as_object_mut().expect("a record");
        record.extend(root);
        record.insert("shifts".into(), manifest["shifts"].clone());
        let dir = format!("caspt2/hexs/{name}");
        let e0 = c["e0"].as_f64();
        Self::of(
            (name, "caspt2/hexs/"),
            &c,
            npy(&dir, "fock"),
            npy(&dir, "ci"),
            e0,
            None,
        )
    }

    /// 1 for each of the `d` functions of `class`'s PC basis the oracle
    /// keeps, 0 for one it strikes, whose row of its metric is zero; every
    /// one where the case strikes none.
    pub(crate) fn kept(&self, class: Class, d: usize) -> Vec<f64> {
        if self.record["struck"].is_null() || class == Class::Sijrs {
            return vec![1.0; d];
        }
        let metric = npy(&self.dir, &format!("metric_{class:?}"));
        assert_eq!(metric.len(), d * d, "{}: {class:?}'s metric", self.name);
        let mut kept = vec![0.0; d];
        for (k, row) in metric.chunks(d).enumerate() {
            let at = relabel(class, self.space.counts.act, k);
            kept[at] = f64::from(u8::from(row.iter().any(|&x| x != 0.0)));
        }
        kept
    }

    /// Manifest `document`'s case `name`, its arrays beside the manifest.
    fn read_in(document: &str, name: &'static str) -> Self {
        let manifest = manifest_of(document);
        let c = &manifest["cases"][name];
        let under = prefix(document);
        let inputs = format!("caspt2/{under}{}", c["inputs_of"].as_str().unwrap_or(name));
        let fock = npy(&format!("caspt2/{under}{name}"), "fock");
        let e0 = c["e0"].as_f64().expect("e0");
        Self::of(
            (name, &format!("caspt2/{under}")),
            c,
            fock,
            npy(&inputs, "ci"),
            Some(e0),
            None,
        )
    }

    /// A multistate case's rotated state, `ci` its vector in the npy's
    /// order (`n_α × n_β`, Fortran), over the XMS Fock `fock_xms`, its E0
    /// ⟨Ĩ|F̂|Ĩ⟩: the inputs of `caspt2_multistate.json`'s case `name`,
    /// whose record is `c`.
    pub(crate) fn rotated(name: &'static str, c: &serde_json::Value, ci: Vec<f64>) -> Self {
        let (roots, m) = (
            c["nroots"].as_u64().expect("nroots") as usize,
            (c["ncore"].as_u64().expect("ncore")
                + c["nact"].as_u64().expect("nact")
                + c["nvirt"].as_u64().expect("nvirt")) as usize,
        );
        // fock_xms is (root, p, q) in Fortran order, the one average's.
        let all = npy(&format!("caspt2/{name}"), "fock_xms");
        let fock = (0..m * m).map(|pq| all[roots * pq]).collect();
        Self::of((name, "caspt2/"), c, fock, ci, None, None)
    }

    /// A multistate case's rotated state in its own frame (XDW's, RMS's):
    /// `ci` as [`Case::rotated`]'s, `turn` (`n_mo²` row-major, its column
    /// k orbital k over the case's) the orbitals over which the state's
    /// Fock is `fock` (`n_mo²`, canonical blocks), h and B turned with
    /// them, its E0 ⟨Ĩ|F̂|Ĩ⟩ over that Fock.
    pub(crate) fn framed(
        name: &'static str,
        c: &serde_json::Value,
        ci: Vec<f64>,
        fock: Vec<f64>,
        turn: &[f64],
    ) -> Self {
        Self::of((name, "caspt2/"), c, fock, ci, None, Some(turn))
    }

    /// The transition density's case `name` ([`DENSITY`]) of record `c`, a
    /// rotated state's vector `ci` in the npy's order over the Fock
    /// `fock`, its E0 ⟨Ĩ|F̂|Ĩ⟩.
    pub(crate) fn density(
        name: &'static str,
        c: &serde_json::Value,
        ci: Vec<f64>,
        fock: Vec<f64>,
    ) -> Self {
        Self::of((name, DENSITY), c, fock, ci, None, None)
    }

    /// A case `name` of record `c`, its arrays under `under`
    /// of `tests/data/`, over the Fock `fock` (`n_mo²`, canonical
    /// blocks) and the CI vector `ci_npy` in the npy's order, its E0 `e0`
    /// or, with none, Σ f D of its own dm1, h and B over the orbitals
    /// `turn` makes of the case's ([`Case::framed`]) or the case's own.
    fn of(
        (name, under): (&'static str, &str),
        c: &serde_json::Value,
        fock: Vec<f64>,
        ci_npy: Vec<f64>,
        e0: Option<f64>,
        turn: Option<&[f64]>,
    ) -> Self {
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (n_core, frozen, act, virt, aux) = (
            size("ncore"),
            size("nfrozen"),
            size("nact"),
            size("nvirt"),
            size("naux"),
        );
        let core = n_core - frozen;
        let space = Space {
            counts: Counts {
                aux,
                core,
                act,
                virt,
            },
            frozen,
        };
        let m = space.n_mo();
        let inputs = format!("{under}{}", c["inputs_of"].as_str().unwrap_or(name));
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let diagonal = |p: usize| fock[p * (m + 1)];
        // A RAS record's spec, none at one subspace (the control's).
        let ras = c["subspaces"]
            .as_array()
            .is_some_and(|s| s.len() > 1)
            .then(|| spec_of(c));
        let canonical = Canonical {
            e_core: (0..n_core).map(diagonal).collect(),
            f_act: (0..act * act)
                .map(|k| fock[(n_core + k / act) * m + n_core + k % act])
                .collect(),
            e_virt: (n_core + act..m).map(diagonal).collect(),
        };
        // B's npy is (Q, p, q) in Fortran order: `[p][q][Q]` for a
        // symmetric B_Q.
        let (b, h1) = turned(npy(&inputs, "b"), npy(&inputs, "h1"), (m, aux), turn);
        let (c0, a0, v0) = (frozen, n_core, n_core + act);
        let block = |(x0, nx): (usize, usize), (y0, ny): (usize, usize)| -> Vec<f64> {
            let mut out = Vec::with_capacity(nx * ny * aux);
            for x in x0..x0 + nx {
                for y in y0..y0 + ny {
                    out.extend((0..aux).map(|q| b[q + aux * (x * m + y)]));
                }
            }
            out
        };
        let (cs, as_, vs) = ((c0, core), (a0, act), (v0, virt));
        let eri = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            (0..aux)
                .map(|x| b[x + aux * (p * m + q)] * b[x + aux * (r * m + s)])
                .sum()
        };
        let inactive = (0..m * m)
            .map(|k| {
                let (p, q) = (k / m, k % m);
                h1[p + m * q]
                    + (0..n_core)
                        .map(|i| 2.0 * eri(p, q, i, i) - eri(p, i, i, q))
                        .sum::<f64>()
            })
            .collect();
        let (na, nb) = (ci_count(act, electrons[0]), ci_count(act, electrons[1]));
        let ci = (0..na * nb)
            .map(|k| ci_npy[k / nb + na * (k % nb)])
            .collect();
        let rdms = rdms(act, (electrons[0], electrons[1]), &ci_npy);
        let e0 = e0.unwrap_or_else(|| canonical.e0(&rdms[0]));
        Self {
            name,
            dir: format!("{under}{name}"),
            ras,
            refilling: Refilling::default(),
            space,
            canonical,
            e0,
            fock,
            blocks: [
                block(as_, as_),
                block(cs, as_),
                block(vs, as_),
                block(cs, vs),
                block(vs, cs),
            ],
            rdms,
            inactive,
            h: h1,
            b,
            ci,
            electrons: (electrons[0], electrons[1]),
            record: c.clone(),
        }
    }
}

impl Case {
    /// The state's dm1 on the host, row-major `n_act²`.
    pub(crate) fn dm1(&self) -> &[f64] {
        &self.rdms[0]
    }

    /// The case with f's couplings zeroed, f_it, f_ta and f_ia and their
    /// transposes over the whole core: the classes, which read f_tu and
    /// the canonical energies alone, are unmoved.
    pub(crate) fn without_couplings(mut self) -> Self {
        let m = self.space.n_mo();
        let (core, act) = (self.space.n_core(), self.space.counts.act);
        let block = |p: usize| match p {
            p if p < core => 0,
            p if p < core + act => 1,
            _ => 2,
        };
        for p in 0..m {
            for q in 0..m {
                if block(p) != block(q) {
                    self.fock[p * m + q] = 0.0;
                }
            }
        }
        self
    }
}

/// The directory part of manifest `document`, `raspt2/` or none.
fn prefix(document: &str) -> &str {
    document
        .rsplit_once('/')
        .map_or("", |(dir, _)| &document[..=dir.len()])
}

/// The RAS spec of record `c`: its `ras`, `nelecas`, `min_holes` where it
/// has one, `max_holes` and `max_electrons`, an upper limit given for a
/// non-empty subspace alone.
pub(crate) fn spec_of(c: &serde_json::Value) -> ras::Spec {
    let size = |key: &str| c[key].as_u64().expect(key) as usize;
    let at = |v: &serde_json::Value, k: usize| v[k].as_u64().expect("a count") as usize;
    let ras = [0, 1, 2].map(|k| at(&c["ras"], k));
    let nelec = (at(&c["nelecas"], 0), at(&c["nelecas"], 1));
    let holes = (ras[0] > 0).then(|| size("max_holes"));
    let electrons = (ras[2] > 0).then(|| size("max_electrons"));
    let least = c["min_holes"].as_u64().unwrap_or(0) as usize;
    ras::Spec::new(ras, nelec, (least, holes), electrons).expect("the record's spec")
}

/// B (`(Q, p, q)` Fortran) and h (`m × m` Fortran) of `m` orbitals and
/// `aux` functions over the orbitals `turn` makes of theirs, `Rᵀ X R`
/// with `R[p m + k]` orbital k's component on orbital p; unturned at
/// none.
fn turned(
    b: Vec<f64>,
    h: Vec<f64>,
    (m, aux): (usize, usize),
    turn: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let Some(r) = turn else {
        return (b, h);
    };
    // Each `(p, q)` slab of `x` stride `s` apart: Rᵀ X R.
    let both = |x: &[f64], s: usize| -> Vec<f64> {
        let mut half = vec![0.0; x.len()];
        for a in 0..m {
            for q in 0..m {
                for bb in 0..m {
                    let w = r[bb * m + q];
                    for k in 0..s {
                        half[k + s * (a + m * q)] += x[k + s * (a + m * bb)] * w;
                    }
                }
            }
        }
        let mut out = vec![0.0; x.len()];
        for p in 0..m {
            for q in 0..m {
                for a in 0..m {
                    let w = r[a * m + p];
                    for k in 0..s {
                        out[k + s * (p + m * q)] += w * half[k + s * (a + m * q)];
                    }
                }
            }
        }
        out
    };
    (both(&b, aux), both(&h, 1))
}

/// The strings of `electrons` over `n` orbitals, one at none.
fn ci_count(n: usize, electrons: usize) -> usize {
    if n == 0 {
        1
    } else {
        StringSet::new(n, electrons).unwrap().count()
    }
}

/// `data` uploaded into a device buffer, at least one double long.
// Stays: at least one double, where `testing::upload` gives an empty slice an empty buffer.
pub(crate) fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
pub(crate) fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    testing::download(budget, 0, stream, d).unwrap()
}

/// A case's arrays on GPU 0.
pub(crate) struct OnCard {
    fock: DeviceBuf<f64>,
    inactive: DeviceBuf<f64>,
    blocks: [DeviceBuf<f64>; 5],
    rdms: [DeviceBuf<f64>; 3],
    /// dm4f, at least one double: `None` at no active orbital.
    dm4f: Option<DeviceBuf<f64>>,
}

impl OnCard {
    pub(crate) fn new(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> Self {
        let stream = gpu.stream();
        Self {
            fock: device(budget, stream, &case.fock),
            inactive: device(budget, stream, &case.inactive),
            blocks: case.blocks.each_ref().map(|b| device(budget, stream, b)),
            rdms: case.rdms.each_ref().map(|r| device(budget, stream, r)),
            dm4f: (case.space.counts.act > 0).then(|| dm4f(budget, gpu, case)),
        }
    }

    /// The state's [`Inputs`], each array its own length.
    pub(crate) fn inputs<'a>(&'a self, case: &'a Case) -> Inputs<'a> {
        let whole = |d: &'a DeviceBuf<f64>, len: usize| -> Part<'a, f64> { part(d, 0, len) };
        let [aa, ca, va, cv, vc] = &self.blocks;
        let [dm1, dm2, dm3] = &self.rdms;
        let lens = case.blocks.each_ref().map(Vec::len);
        Inputs {
            space: case.space,
            blocks: MoBlocks {
                aa: whole(aa, lens[0]),
                ca: whole(ca, lens[1]),
                va: whole(va, lens[2]),
                cv: whole(cv, lens[3]),
                vc: whole(vc, lens[4]),
            },
            fock: whole(&self.fock, case.fock.len()),
            canonical: &case.canonical,
            inactive: whole(&self.inactive, case.inactive.len()),
            e0: case.e0,
            dm1: whole(dm1, case.rdms[0].len()),
            dm2: whole(dm2, case.rdms[1].len()),
            dm3: whole(dm3, case.rdms[2].len()),
            dm4f: self.dm4f.as_ref().map(|d| whole(d, d.len())),
            ras: case.ras,
            refilling: case.refilling,
        }
    }
}

/// dm4f of the case's CI vector over its f_tu, `fb_ci::rdm::rdm4_f`'s
/// at one tile: the call a state makes to fill its inputs' slot.
fn dm4f(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> DeviceBuf<f64> {
    let stream = gpu.stream();
    let n = case.space.counts.act;
    let (alpha, beta) = (
        StringSet::new(n, case.electrons.0).unwrap(),
        StringSet::new(n, case.electrons.1).unwrap(),
    );
    let mut at = Scratch::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    let tables = ledger();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let sets = (
        strings(budget, stream, lease.device(0, spans.0), &alpha),
        strings(budget, stream, lease.device(0, spans.1), &beta),
    );
    let (c, f) = (
        device(budget, stream, &case.ci),
        device(budget, stream, &case.canonical.f_act),
    );
    let mut out = budget.device::<f64>(0, n.pow(6));
    let len = rdm4_f_scratch_len(n, case.ci.len(), case.ci.len(), Parity::None);
    let mut work = budget.device::<f64>(0, len);
    rdm4_f(
        gpu,
        (&sets.0, &sets.1),
        (&part(&c, 0, case.ci.len()), Parity::None),
        &f,
        &mut out,
        &mut work,
    )
    .unwrap();
    stream.sync().unwrap();
    out
}

/// PC's basis index of the oracle's label index `k` of `class`, its basis
/// over `n` active orbitals: Sr's and Si's oracle (t, u, v) is PC's
/// (u, t, v); every other class's, Sir's (k, t, u) among them, is its own.
pub(crate) fn relabel(class: Class, n: usize, k: usize) -> usize {
    match class {
        Class::Sr | Class::Si => {
            let (t, u, v) = (k / (n * n), (k / n) % n, k % n);
            (u * n + t) * n + v
        }
        _ => k,
    }
}

pub(crate) fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    testing::ledger(&[0]).unwrap()
}

/// A manifest array of numbers, nested lists flattened row by row.
pub(crate) fn numbers(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(numbers).collect(),
        x => vec![x.as_f64().expect("a number")],
    }
}

/// The shifts of a case's record: `(key, shift, ipea)`, unshifted, at the
/// real and the imaginary shift and at the IPEA shift.
pub(crate) fn runs(c: &serde_json::Value) -> [(&'static str, Shift, f64); 4] {
    let value = |key: &str| c["shifts"][key].as_f64().expect("a shift");
    [
        ("none", Shift::None, 0.0),
        ("real", Shift::new(value("real"), 0.0).unwrap(), 0.0),
        (
            "imaginary",
            Shift::new(0.0, value("imaginary")).unwrap(),
            0.0,
        ),
        ("ipea", Shift::None, value("ipea")),
    ]
}

/// The device copy of `set` in `table` on GPU 0, synced.
pub(crate) fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    copy.upload(stream, set, staging).unwrap().sync().unwrap();
    copy
}

/// The largest class basis over `n` active orbitals, at least 1.
pub(crate) fn largest_basis(n: usize) -> usize {
    n.pow(3).max(2 * n * n).max(1)
}

/// The coupled solve of `inputs` at `at`, stopping at `tolerance`, which
/// it reaches.
pub(crate) fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    at: (Shift, f64),
    tolerance: f64,
) -> Solution {
    let n = inputs.space.counts.act;
    let lwork = syevd_lwork(1..=largest_basis(n), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = solve_scratch(&inputs.space, lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let options = Options {
        tolerance,
        ..Options::default()
    };
    let got = solve(
        gpu,
        inputs,
        at,
        &options,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    assert!(
        got.residual <= tolerance,
        "a residual of {:e}",
        got.residual
    );
    got
}

/// A reference on the host: its space, `(h, B)` in its orbitals, its
/// roots side by side in the full layout (a RAS reference's in its
/// space's block order), their energies and electrons, and a RAS
/// reference's spec.
pub(crate) struct Raw {
    pub(crate) space: Space,
    pub(crate) h: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) ci: Vec<f64>,
    pub(crate) energies: Vec<f64>,
    pub(crate) electrons: (usize, usize),
    pub(crate) ras: Option<ras::Spec>,
}

impl Raw {
    /// `case`'s one root, its reference energy the record's `e_ref`; a RAS
    /// case's its `ci_ras`, in block order.
    pub(crate) fn of(case: &Case) -> Self {
        Self {
            space: case.space,
            h: case.h.clone(),
            b: case.b.clone(),
            ci: match case.ras {
                Some(_) => npy(&case.dir, "ci_ras"),
                None => case.ci.clone(),
            },
            energies: vec![case.record["e_ref"].as_f64().expect("e_ref")],
            electrons: case.electrons,
            ras: case.ras,
        }
    }

    /// Multistate manifest `document`'s case `name`, its roots and their
    /// CASSCF energies, its inputs `inputs_of`'s where it names one.
    pub(crate) fn multistate(document: &str, name: &str) -> Self {
        let c = &manifest_of(document)["cases"][name];
        let dir = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
        Self::averaged(c, &dir)
    }

    /// Record `c`'s state average over the inputs of `dir`.
    pub(crate) fn averaged(c: &serde_json::Value, dir: &str) -> Self {
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (frozen, n_core) = (size("nfrozen"), size("ncore"));
        let space = Space {
            counts: Counts {
                aux: size("naux"),
                core: n_core - frozen,
                act: size("nact"),
                virt: size("nvirt"),
            },
            frozen,
        };
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let energies: Vec<f64> = numbers(&c["casscf_energies"]);
        let (n, a) = (energies.len(), space.counts.act);
        let (na, nb) = (ci_count(a, electrons[0]), ci_count(a, electrons[1]));
        let rows = na * nb;
        let ci = npy(dir, "ci");
        assert_eq!(ci.len(), n * rows, "{dir}: one vector a root");
        // ci's npy is (r, I_α, I_β) in Fortran order.
        let ci = (0..n * rows)
            .map(|k| {
                let (r, ia, ib) = (k / rows, (k % rows) / nb, k % nb);
                ci[r + n * (ia + na * ib)]
            })
            .collect();
        // h1 is symmetric and B's npy is (Q, p, q) in Fortran order: both
        // row-major as they stand, B `[p][q][Q]`.
        Self {
            space,
            h: npy(dir, "h1"),
            b: npy(dir, "b"),
            ci,
            energies,
            electrons: (electrons[0], electrons[1]),
            ras: None,
        }
    }

    /// The core-excited goldens' reference `name`, its roots in block
    /// order and their energies.
    pub(crate) fn hexs(name: &str) -> Self {
        let c = &manifest_of(HEXS_MANIFEST)["cases"][name];
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let frozen = size("nfrozen");
        let spec = spec_of(c);
        let dir = format!("caspt2/hexs/{name}");
        let energies = numbers(&c["energies"]);
        // ci_ras's npy is (r, k) in Fortran order.
        let ci = npy(&dir, "ci_ras");
        let n = energies.len();
        let rows = ci.len() / n;
        Self {
            space: Space {
                counts: Counts {
                    aux: size("naux"),
                    core: size("ncore") - frozen,
                    act: size("nact"),
                    virt: size("nvirt"),
                },
                frozen,
            },
            h: npy(&dir, "h1"),
            b: npy(&dir, "b"),
            ci: (0..n * rows)
                .map(|k| ci[k / rows + n * (k % rows)])
                .collect(),
            energies,
            electrons: spec.nelec(),
            ras: Some(spec),
        }
    }

    /// The reference with root `k` alone.
    pub(crate) fn root(&self, k: usize) -> Self {
        let rows = self.ci.len() / self.energies.len();
        Self {
            ci: self.ci[k * rows..(k + 1) * rows].to_vec(),
            energies: vec![self.energies[k]],
            h: self.h.clone(),
            b: self.b.clone(),
            ..*self
        }
    }

    /// The reference in the orbitals turned by `w` (`n_mo²` row-major,
    /// orthogonal): h and every B_Q to Wᵀ X W.
    pub(crate) fn turned(&self, w: &[f64]) -> Self {
        let (m, q) = (self.space.n_mo(), self.space.counts.aux);
        let turn = |x: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            let mut t = vec![0.0; m * m];
            for p in 0..m {
                for s in 0..m {
                    t[p * m + s] = (0..m).map(|r| x(p, r) * w[r * m + s]).sum();
                }
            }
            let mut out = vec![0.0; m * m];
            for p in 0..m {
                for s in 0..m {
                    out[p * m + s] = (0..m).map(|r| w[r * m + p] * t[r * m + s]).sum();
                }
            }
            out
        };
        let h = turn(&|p, s| self.h[p * m + s]);
        let mut b = vec![0.0; m * m * q];
        for big_q in 0..q {
            let bq = turn(&|p, s| self.b[(p * m + s) * q + big_q]);
            for (k, x) in bq.into_iter().enumerate() {
                b[k * q + big_q] = x;
            }
        }
        Self {
            h,
            b,
            ci: self.ci.clone(),
            energies: self.energies.clone(),
            ..*self
        }
    }

    /// The one-root CAS(2,2) reference with its two active orbitals turned
    /// by `theta`, h, B and the CI vector together: the same state.
    pub(crate) fn active_turn(&self, theta: f64) -> Self {
        let (m, nc) = (self.space.n_mo(), self.space.n_core());
        assert_eq!(self.space.counts.act, 2, "two active orbitals");
        // W: a turn by θ of the two active orbitals; one electron of each spin
        // over two orbitals, so the CI matrix c[α][β] turns as Wᵀ c W.
        let (cos, sin) = (theta.cos(), theta.sin());
        let mut w = vec![0.0; m * m];
        for k in 0..m {
            w[k * m + k] = 1.0;
        }
        let (t, u) = (nc, nc + 1);
        (w[t * m + t], w[t * m + u], w[u * m + t], w[u * m + u]) = (cos, -sin, sin, cos);
        let mut turned = self.turned(&w);
        let small = [[cos, -sin], [sin, cos]];
        let c = &self.ci;
        turned.ci = (0..4)
            .map(|k| {
                let (p, s) = (k / 2, k % 2);
                (0..2)
                    .flat_map(|x| (0..2).map(move |y| (x, y)))
                    .map(|(x, y)| small[x][p] * c[x * 2 + y] * small[y][s])
                    .sum()
            })
            .collect();
        turned
    }
}

/// A seeded orthogonal W (`n_mo²` row-major) turning within the core and
/// within the virtuals, the active orbitals fixed: Gram–Schmidt over a
/// seeded block.
pub(crate) fn core_and_virtual_turn(space: &Space, seed: u64) -> Vec<f64> {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let mut state = Seeded::lcg64(seed);
    let mut next = || 0.5 * state.next_f64();
    let mut w = vec![0.0; m * m];
    for k in nc..nc + a {
        w[k * m + k] = 1.0;
    }
    for (at, len) in [(0, nc), (nc + a, m - nc - a)] {
        // Columns of I + a seeded block, made orthonormal in turn.
        let mut columns: Vec<Vec<f64>> = (0..len)
            .map(|j| {
                (0..len)
                    .map(|i| f64::from(u8::from(i == j)) + next())
                    .collect()
            })
            .collect();
        for j in 0..len {
            let (done, rest) = columns.split_at_mut(j);
            let column = &mut rest[0];
            for k in done.iter() {
                let dot: f64 = column.iter().zip(k).map(|(x, y)| x * y).sum();
                column.iter_mut().zip(k).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = columns[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            columns[j].iter_mut().for_each(|x| *x /= norm);
        }
        for (j, column) in columns.iter().enumerate() {
            for (i, x) in column.iter().enumerate() {
                w[(at + i) * m + at + j] = *x;
            }
        }
    }
    w
}

/// `fb_mrpt::caspt2::state`'s body over `raw`'s committed `(h, B)` and
/// roots at `shift` and `ipea`, each root's solve stopped at `tolerance`:
/// over a RAS reference its spans [`Spans::restricted`]'s and its α copy
/// carrying the space's tables.
pub(crate) fn state(
    gpu: &GpuResources,
    raw: &Raw,
    at: (Shift, f64),
    tolerance: f64,
) -> Result<Vec<Results>> {
    state_with(gpu, raw, Refilling::default(), at, tolerance)
}

/// [`state`] with the core-refilling functions as `refilling` says.
pub(crate) fn state_with(
    gpu: &GpuResources,
    raw: &Raw,
    refilling: Refilling,
    (shift, ipea): (Shift, f64),
    tolerance: f64,
) -> Result<Vec<Results>> {
    let space = raw.space;
    let a = space.counts.act;
    let roots = raw.energies.len();
    let ((alpha, beta), spaces) = casci::determinants(a, raw.electrons, raw.ras.as_ref())?;
    let dim = spaces
        .as_ref()
        .map_or(alpha.count() * beta.count(), |(over, _)| over.dimension());
    assert_eq!(raw.ci.len(), roots * dim, "one vector a root");
    let (mut at, mut pinned) = (Scratch::new(), Scratch::new());
    let strings = [&alpha, &beta].map(|set| at.span(DeviceStringSet::staging_len(set)));
    let inputs = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| at.span::<f64>(len));
    let staging = [&alpha, &beta].map(|set| pinned.span::<u64>(DeviceStringSet::staging_len(set)));
    let ups = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| pinned.span::<f64>(len));
    let lwork = |k| gpu.syevd_lwork(k);
    let spans = match &raw.ras {
        Some(spec) => Spans::restricted(
            &mut at,
            &mut pinned,
            space,
            spec,
            (roots, usize::MAX),
            lwork,
        )?,
        None => Spans::new(&mut at, &mut pinned, space, (dim, roots, dim), lwork)?,
    };
    let ledger = ledger();
    let budget = ledger.budget("caspt2");
    budget.scratch(0, Kind::Device, at.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    ledger.finish(&["caspt2"], &[vec![]]).unwrap();
    let lease = ledger.lease("caspt2");
    let stream = gpu.stream();
    let ([sa, sb], [ta, tb]) = (strings, staging);
    let sets =
        [(sa, &alpha, ta, true), (sb, &beta, tb, false)].map(|(span, set, staging, first)| {
            let mut copy = DeviceStringSet::new(lease.device(0, span), set);
            let host = lease.pinned(0, staging);
            match (&spaces, first) {
                (Some((over, extended)), true) => {
                    copy.upload_space(stream, set, (over, extended), host)
                        .unwrap()
                        .sync()
                        .unwrap();
                }
                _ => {
                    copy.upload(stream, set, host).unwrap().sync().unwrap();
                }
            }
            copy
        });
    let [mut h, mut b, mut c] = inputs.map(|span| lease.device(0, span));
    for ((to, from), up) in [(&mut h, &raw.h), (&mut b, &raw.b), (&mut c, &raw.ci)]
        .into_iter()
        .zip(ups)
    {
        let mut host = lease.pinned(0, up);
        host[..from.len()].copy_from_slice(from);
        stream.upload(to, host).unwrap().sync().unwrap();
    }
    let reference = Reference {
        h: part(&h, 0, h.len()),
        b: part(&b, 0, b.len()),
        vectors: part(&c, 0, c.len()),
        parity: Parity::None,
        energies: &raw.energies,
    };
    let options = Options {
        tolerance,
        ..Options::default()
    };
    let mut results = vec![Results::default(); roots];
    spans.refilling(refilling).carve(&lease).roots(
        gpu,
        &reference,
        (&sets[0], &sets[1]),
        (shift, ipea),
        &options,
        &mut results,
    )?;
    stream.sync()?;
    Ok(results)
}
