//! The NEVPT2 Hessian's carried references, `tests/data/nevpt2_hessian/`
//! (its section of `tests/data/README.md` has every case and key): the
//! `cpp-final` semi-numerical Hessians of the one-root SC and PC energies,
//! of the fixed-weight QD states, and of the degenerate-pair cases, read
//! from their three layouts into one [`Case`].

use std::path::PathBuf;

use serde_json::Value;

/// Every carried case, by file stem: the one-root ladders, the QD
/// ladders, then the degenerate-pair ones.
pub(crate) const CASES: [&str; 19] = [
    "h2co_skew_sto3g",
    "nh3_cs_sto3g",
    "h2co_neardeg_sto3g",
    "hcn_sto3g",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_weighted",
    "h2co_skew_ccpvdz_sa3_w424",
    "nh3_c3v_631g_sa2_degenerate",
    "h4_631g_sa2",
    "h2nb_sto3g_sa2",
    "h2nb_sto3g_sa2_hessian",
    "nh3_c3v_631g",
    "nh3_near_631g",
    "nh3_split_631g",
    "ch4_td_631g",
    "ch4_split_631g",
    "hexatriene_sto3g",
    "qd_nh3_c3v_631g_sa2",
    "qd_nh3_near_631g_sa2",
];

/// The energy a Hessian is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scheme {
    Casscf,
    Sc,
    Pc,
}

/// Which quantity of a scheme a Hessian is: the one root's energy, a QD
/// state's E_K (G at W = u_K u_Kᵀ), a pair's sum (W = W^P + W^Q), or a
/// seam's fixed non-projector W ([`Hessian::w`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quantity {
    Root,
    State(usize),
    Pair(usize, usize),
    Seam(usize, usize),
}

/// One recorded Hessian, `b × b` row-major over its [`Hessian::block`]
/// of the case's [`Case::coordinates`], hartree/bohr².
#[derive(Debug)]
pub(crate) struct Hessian {
    pub scheme: Scheme,
    pub quantity: Quantity,
    /// The coordinates the ladder differenced, indices of the case's
    /// rows: every one but where its `steps.<scheme>.coordinates` names
    /// fewer (`h2nb_sto3g_sa2_hessian`'s, along whose others the surface
    /// crosses over and does not ladder).
    pub block: Vec<usize>,
    /// The finest rung's, symmetrized.
    pub hessian: Vec<f64>,
    /// Per element, the tolerance an analytic Hessian is held to.
    pub bar: Vec<f64>,
    /// The coordinate pairs whose bilinearity failed (`nh3_cs_sto3g`'s SC
    /// alone): no Hessian is defined on their block.
    pub failing_pairs: Vec<(usize, usize)>,
    /// A seam's W, `n × n` row-major in the record's root basis.
    pub w: Option<Vec<f64>>,
}

/// One carried case.
#[derive(Debug)]
pub(crate) struct Case {
    pub name: String,
    /// The orbital basis's name, as the file spells it.
    pub basis: String,
    pub aux_basis: String,
    /// Each atom's symbol and position in bohr.
    pub atoms: Vec<(String, [f64; 3])>,
    pub ncas: usize,
    pub nelecas: usize,
    /// The RHF orbitals the active space starts from, 0-based; `None` for
    /// the frontier ones.
    pub active: Option<Vec<usize>>,
    /// The state-average weights, `[1.0]` for one root.
    pub weights: Vec<f64>,
    /// The QD state a degenerate-pair case's single Hessian is of.
    pub state: Option<usize>,
    /// PC's conditioning floor the ladder was taken at, where it is not
    /// the round-off cut.
    pub pc_floor: Option<f64>,
    /// The coordinates the Hessians are in, `k × k` row-major, row j the
    /// Cartesian vector of coordinate j; the identity where none is
    /// recorded.
    pub coordinates: Vec<f64>,
    /// Each coordinate's irrep, where they are symmetry-adapted.
    pub irreps: Vec<String>,
    /// The quantities held on the totally symmetric block only.
    pub symmetric_block_only: Vec<Scheme>,
    pub hessians: Vec<Hessian>,
}

impl Case {
    /// The number of coordinates, `3 n_atom`.
    pub(crate) fn k(&self) -> usize {
        3 * self.atoms.len()
    }

    /// The Hessian of `quantity` under `scheme`, if the case records one.
    pub(crate) fn hessian(&self, scheme: Scheme, quantity: Quantity) -> Option<&Hessian> {
        self.hessians
            .iter()
            .find(|h| h.scheme == scheme && h.quantity == quantity)
    }
}

/// `tests/data/nevpt2_hessian/<name>.json`.
pub(crate) fn path(name: &str) -> PathBuf {
    fb_mcscf::testing::data_dir()
        .join("nevpt2_hessian")
        .join(format!("{name}.json"))
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("a count")).expect("a count fits")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// A `k × k` nested array, row-major.
fn square(v: &Value, k: usize) -> Vec<f64> {
    let rows = v.as_array().expect("rows");
    assert_eq!(rows.len(), k, "{k} rows");
    rows.iter()
        .flat_map(|row| {
            let row = floats(row);
            assert_eq!(row.len(), k, "{k} columns");
            row
        })
        .collect()
}

fn pair(v: &Value) -> (usize, usize) {
    let p = v.as_array().expect("a pair");
    (usize_of(&p[0]), usize_of(&p[1]))
}

fn hessian(entry: &Value, scheme: Scheme, quantity: Quantity, block: &[usize]) -> Hessian {
    let b = block.len();
    Hessian {
        scheme,
        quantity,
        block: block.to_vec(),
        hessian: square(&entry["hessian"], b),
        bar: square(&entry["bar"], b),
        failing_pairs: entry["failing_pairs"]
            .as_array()
            .map(|p| p.iter().map(pair).collect())
            .unwrap_or_default(),
        w: entry.get("w").map(floats),
    }
}

/// The case `name`, read from [`path`].
#[expect(
    clippy::too_many_lines,
    reason = "one manifest's fields read into one record, in the file's order"
)]
pub(crate) fn read(name: &str) -> Case {
    let text = std::fs::read_to_string(path(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
    let atoms: Vec<(String, [f64; 3])> = doc["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            // The one-root and degenerate-pair layouts write
            // `{symbol, coord}`, the QD one `[symbol, coord]`.
            let (symbol, coord) = match a {
                Value::Array(a) => (&a[0], &a[1]),
                _ => (&a["symbol"], &a["coord"]),
            };
            let c = floats(coord);
            (
                symbol.as_str().expect("a symbol").to_owned(),
                [c[0], c[1], c[2]],
            )
        })
        .collect();
    let k = 3 * atoms.len();
    let coordinates = match doc.get("coordinates") {
        Some(c) => square(&c["vectors"], k),
        None => (0..k * k)
            .map(|at| if at % k == at / k { 1.0 } else { 0.0 })
            .collect(),
    };
    let irreps = doc["coordinates"]["irreps"]
        .as_array()
        .map(|i| {
            i.iter()
                .map(|s| s.as_str().expect("an irrep").to_owned())
                .collect()
        })
        .unwrap_or_default();
    let schemes = [
        ("casscf", Scheme::Casscf),
        ("sc", Scheme::Sc),
        ("pc", Scheme::Pc),
    ];
    let labels: Vec<&str> = doc["coordinates"]["labels"]
        .as_array()
        .map(|l| l.iter().map(|s| s.as_str().expect("a label")).collect())
        .unwrap_or_default();
    let mut hessians = Vec::new();
    for (key, scheme) in schemes {
        let Some(entry) = doc.get(key).filter(|e| e.is_object()) else {
            continue;
        };
        let block: Vec<usize> = match doc["steps"][key]["coordinates"].as_array() {
            Some(rows) => rows
                .iter()
                .map(|r| {
                    let r = r.as_str().expect("a label");
                    let at = labels.iter().position(|l| *l == r);
                    at.unwrap_or_else(|| panic!("{name}: no coordinate {r}"))
                })
                .collect(),
            None => (0..k).collect(),
        };
        if entry.get("hessian").is_some() {
            hessians.push(hessian(entry, scheme, Quantity::Root, &block));
            continue;
        }
        for (list, of) in [("states", "state"), ("pairs", "pair"), ("seams", "seam")] {
            for e in entry[list].as_array().into_iter().flatten() {
                let quantity = match of {
                    "state" => Quantity::State(usize_of(&e["state"])),
                    "pair" => {
                        let (p, q) = pair(&e["pair"]);
                        Quantity::Pair(p, q)
                    }
                    _ => {
                        let (p, q) = pair(&e["seam"]);
                        Quantity::Seam(p, q)
                    }
                };
                hessians.push(hessian(e, scheme, quantity, &block));
            }
        }
    }
    let scheme_of = |s: &Value| match s.as_str().expect("a scheme") {
        "casscf" => Scheme::Casscf,
        "sc" => Scheme::Sc,
        "pc" => Scheme::Pc,
        other => panic!("{name}: no scheme {other}"),
    };
    Case {
        name: doc["name"].as_str().expect("a name").to_owned(),
        basis: doc["basis"]["name"].as_str().expect("a basis").to_owned(),
        aux_basis: doc["aux_basis"]["name"]
            .as_str()
            .expect("an aux basis")
            .to_owned(),
        atoms,
        ncas: usize_of(&doc["ncas"]),
        nelecas: usize_of(&doc["nelecas"]),
        active: doc["active"]
            .as_array()
            .map(|a| a.iter().map(usize_of).collect()),
        weights: doc.get("weights").map_or_else(|| [1.0].to_vec(), floats),
        state: doc
            .get("state")
            .and_then(Value::as_u64)
            .map(|s| usize::try_from(s).expect("a state fits")),
        pc_floor: doc.get("pc_floor").and_then(Value::as_f64),
        coordinates,
        irreps,
        symmetric_block_only: doc["may_fail"]
            .as_array()
            .map(|m| m.iter().map(scheme_of).collect())
            .unwrap_or_default(),
        hessians,
    }
}
