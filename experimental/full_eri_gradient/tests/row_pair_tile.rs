//! `rxsxeri_pass` on the device: layout B's tiles of water in cc-pVTZ
//! (`reference/README.md`, "What it writes"), the basis placed on the
//! reference's own atoms. Three tiles: an H p shell's rows by O's f
//! shell's columns, below the diagonal (`f_b`); its transpose above the
//! diagonal, whose `M^m, M^n` are `f_a`'s `T^l, T^s` transposed, since
//! `G` is symmetric; and the f shell's diagonal tile, both halves. Each is
//! zeroed, every pass of `G` launched over every class pair's layout B
//! tasks of the tile, read back, and compared with the reference at 1e-10
//! of the tile's largest value, the slabs' path bar
//! (`docs/conventional_eri.md`, "The bars"). The guard rows on each side
//! of the tile still hold their fill.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{Stream, part_mut};
use fb_full_eri_gradient::cuts::{Layout, Tile, tri};
use fb_full_eri_gradient::launch::{pair_index, rxsxeri_pass};
use fb_full_eri_gradient::records::{PAIR_FIELDS, PairTables};
use fb_full_eri_gradient::tasks::tile_tasks;
use fb_integrals_sys::{
    G_PASSES, RECORD_F64_FIELDS, RECORD_I32_FIELDS, centre_at, check_library, mmd_records,
    shells_len,
};

/// The fill of the guard rows, which nothing may write.
const GUARD: f64 = -1.0e300;

fn reference(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference/data")
        .join(name)
}

/// Water in cc-pVTZ on the reference's atoms (bohr), primitive-normalized
/// as the pipeline does.
fn water() -> BasisSet {
    let text = std::fs::read_to_string(reference("h2o_ccpvtz.json")).expect("the reference");
    let json: serde_json::Value = serde_json::from_str(&text).expect("the reference parses");
    let atoms = json["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let z = u8::try_from(a["z"].as_u64().expect("z")).expect("a Z");
            let c = |k: usize| a["coord"][k].as_f64().expect("a coordinate");
            Atom {
                position: Double3 {
                    x: c(0),
                    y: c(1),
                    z: c(2),
                },
                element: Element::from_z(z).expect("an element"),
            }
        })
        .collect();
    fb_io::basis::resolve_basis("cc-pvtz")
        .expect("a carried basis")
        .primitive_normalized()
        .place(&Molecule::new(atoms, 0, 1))
        .expect("the basis covers the molecule")
}

/// `data` in pinned memory.
fn pinned<T: Plain>(budget: &Budget<'_>, data: &[T]) -> PinnedBuf<T> {
    let mut p = budget.pinned::<T>(0, data.len());
    p.copy_from_slice(data);
    p
}

/// `data` uploaded into a device buffer.
fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    let mut d = budget.device::<T>(0, data.len());
    drop(
        stream
            .upload(&mut d, pinned(budget, data))
            .unwrap()
            .sync()
            .unwrap(),
    );
    d
}

/// Each class's records on the device, formed by `mmd_records` from the
/// tables' host half.
fn records(
    budget: &Budget<'_>,
    stream: &Stream,
    basis: &BasisSet,
    tables: &PairTables,
) -> Vec<DeviceBuf<f64>> {
    let shells = basis.shells();
    let n_shell = shells.len();
    let n_prim: usize = shells.iter().map(|s| s.nprimitives() as usize).sum();
    let mut doubles = vec![0.0; shells_len(n_shell, n_prim)];
    let mut prim = 0;
    for (s, shell) in shells.iter().enumerate() {
        for p in shell.primitives() {
            doubles[prim] = p.exponent;
            doubles[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        let c = shell.center();
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            doubles[centre_at(n_shell, n_prim, axis) + s] = x;
        }
    }
    let d_shells = device(budget, stream, &doubles);
    tables
        .classes
        .iter()
        .zip(&tables.records.tables)
        .map(|(c, t)| {
            let mut f64s = budget.device::<f64>(0, RECORD_F64_FIELDS * c.n_rec);
            let mut i32s = budget.device::<i32>(0, RECORD_I32_FIELDS * c.n_rec);
            let mut t_dev = budget.device::<i32>(0, t.len());
            mmd_records(
                stream,
                (n_shell, n_prim),
                &d_shells,
                (c.n_pair, c.n_rec),
                pinned(budget, t),
                &mut t_dev,
                &mut f64s,
                &mut i32s,
            )
            .expect("the records")
            .sync()
            .expect("the sync");
            f64s
        })
        .collect()
}

/// The reference's tile `name`, its packed rows and columns and its
/// `[slot][direction][row][col]` values, from the tiles' JSON.
fn reference_tile(name: &str) -> (Tile, Vec<usize>, Vec<f64>) {
    let text = std::fs::read_to_string(reference("h2o_ccpvtz_tiles.json")).expect("the tiles");
    let json: serde_json::Value = serde_json::from_str(&text).expect("the tiles parse");
    let entry = json["tiles"]
        .as_array()
        .expect("tiles")
        .iter()
        .find(|t| t["file"] == name)
        .expect("the tile is listed");
    let range = |key: &str| {
        let r = entry[key].as_array().expect("a range");
        r[0].as_u64().unwrap() as usize..r[1].as_u64().unwrap() as usize
    };
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .expect("a shape")
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let mut data = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&reference(name), &shape, &mut data).expect("the tile reads");
    let tile = Tile {
        rows: range("rows"),
        cols: range("cols"),
    };
    (tile, shape, data)
}

/// The tile above the diagonal: `f_a`'s columns by its rows, its `M^m`
/// and `M^n` at `((ls), (mn))` being `f_a`'s `T^l` and `T^s` at
/// `((mn), (ls))`.
fn above_diagonal() -> (Tile, Vec<f64>) {
    let (below, shape, a) = reference_tile("h2o_ccpvtz_tile_f_a.npy");
    assert_eq!(shape[..2], [4, 3], "f_a's slots and directions");
    let (n_row, n_col) = (below.rows.len(), below.cols.len());
    let mut want = vec![0.0; 2 * 3 * n_row * n_col];
    for x in 0..2 {
        for k in 0..3 {
            for i in 0..n_row {
                for j in 0..n_col {
                    want[((3 * x + k) * n_col + j) * n_row + i] =
                        a[((3 * (2 + x) + k) * n_row + i) * n_col + j];
                }
            }
        }
    }
    let tile = Tile {
        rows: below.cols,
        cols: below.rows,
    };
    (tile, want)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn layout_b_tiles_of_water_in_cc_pvtz_match_the_reference() {
    check_library().expect("the library is the bindings'");
    let basis = water();
    let n_ao = basis.nao_sphe() as usize;
    assert_eq!(n_ao, 58, "water's spherical AOs in cc-pVTZ");
    let tables = PairTables::new(&basis);
    assert_eq!(
        tables.classes.iter().map(|c| (c.la, c.lb)).max(),
        Some((3, 3)),
        "every class through (ff|ff)"
    );
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, up) = pair_index(
        &stream,
        n_ao,
        budget.pinned::<i32>(0, n_ao * n_ao),
        budget.device::<i32>(0, n_ao * n_ao),
    )
    .expect("the pair index");
    drop(up.sync().expect("the sync"));
    assert_eq!(pidx.n_pp(), tri(n_ao));
    let records = records(&budget, &stream, &basis, &tables);
    let values = Layout::Square.values();

    let mut cases = Vec::new();
    for name in ["h2o_ccpvtz_tile_f_b.npy", "h2o_ccpvtz_tile_diagonal.npy"] {
        let (tile, shape, want) = reference_tile(name);
        assert_eq!(
            shape,
            [2, 3, tile.rows.len(), tile.cols.len()],
            "{name}: the shape"
        );
        cases.push((name, tile, want));
    }
    let (tile, want) = above_diagonal();
    assert!(
        tile.rows.end <= tile.cols.start,
        "the tile is above the diagonal"
    );
    cases.push(("f_a's transpose, above the diagonal", tile, want));

    for (name, tile, want) in cases {
        let (n_row, n_col) = (tile.rows.len(), tile.cols.len());
        // The tile's 6 rectangles, zeroed, between a guard row on each side.
        let len = values * n_row * n_col;
        assert_eq!(want.len(), len, "{name}: the reference fills the tile");
        let mut host = vec![GUARD; n_col];
        host.resize(n_col + len, 0.0);
        host.resize(2 * n_col + len, GUARD);
        let mut out = device(&budget, &stream, &host);
        let mut pending = Vec::new();
        let mut launches = 0;
        for pass in G_PASSES {
            for c in tile_tasks(&tables, pass.term, Layout::Square, &tile) {
                let (x, y) = (&tables.classes[c.x], &tables.classes[c.y]);
                let mut t = tables.pairs[c.x].clone();
                t.extend_from_slice(&tables.pairs[c.y]);
                t.extend(c.fields());
                let mut t_dev = budget.device::<i32>(0, t.len());
                let up = rxsxeri_pass(
                    &pidx,
                    pass,
                    (x.la, x.lb, y.la, y.lb),
                    (x.n_rec, &records[c.x]),
                    (y.n_rec, &records[c.y]),
                    (
                        tables.pairs[c.x].len() / PAIR_FIELDS,
                        tables.pairs[c.y].len() / PAIR_FIELDS,
                        c.tasks.len(),
                    ),
                    pinned(&budget, &t),
                    &mut t_dev,
                    &tile,
                    &mut part_mut(&mut out, n_col, len),
                )
                .expect("the launch");
                pending.push((up, t_dev));
                launches += 1;
            }
        }
        for (up, t_dev) in pending {
            drop(up.sync().expect("the sync"));
            drop(t_dev);
        }
        let host_out = budget.pinned::<f64>(0, host.len());
        let got = stream
            .download(host_out, &out)
            .unwrap()
            .sync()
            .unwrap()
            .to_vec();

        let (head, rest) = got.split_at(n_col);
        let (window, tail) = rest.split_at(len);
        for (side, guard) in [("before", head), ("after", tail)] {
            assert!(
                guard.iter().all(|v| v.to_bits() == GUARD.to_bits()),
                "{name}: the guard row {side} the tile was written"
            );
        }
        let max = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let (mut worst, mut at) = (0.0f64, 0);
        for (k, (g, w)) in window.iter().zip(&want).enumerate() {
            let err = (g - w).abs();
            if err > worst || err.is_nan() {
                (worst, at) = (err, k);
            }
        }
        let (slot, rem) = (at / (3 * n_row * n_col), at % (3 * n_row * n_col));
        let (axis, r, col) = (rem / (n_row * n_col), rem / n_col % n_row, rem % n_col);
        println!(
            "{name}: rows {:?} cols {:?}, {launches} launches, largest difference {worst:e} at \
             slot {slot} axis {axis} ({}, {}), max |reference| = {max:e}",
            tile.rows,
            tile.cols,
            tile.rows.start + r,
            tile.cols.start + col
        );
        assert!(max > 0.1, "{name}: the reference is not empty: max {max:e}");
        assert!(
            worst <= 1e-10 * max,
            "{name}: largest difference {worst:e} over 1e-10 of max |reference| = {max:e}"
        );
    }
}
