//! `conventional_eri_class`, one class of the packed, fully spherical
//! (mn|ls) into a row batch, over `fb_core_gpu::device`'s stream and slices
//! (tier 4), the A pass of `docs/conventional_eri.md`: every class launched
//! into each batch on the tasks `row_tasks` stages, the records formed by
//! `mmd_records`, and the batch's rectangle read back.
//!
//! - Water in cc-pVDZ, through d, the whole triangle in three batches of
//!   whole shell row blocks, and hydrogen fluoride in def2-TZVP (hydrogen
//!   first, so fluorine's f shell is the last), the f shell's row block,
//!   every task whose last shell is that f, against PySCF's `int2e_sph`
//!   over the same basis JSON (`integrals/sys/tests/data/README.md`, "The conventional
//!   ERI"). The bar is the path bar, 1e-10 of the largest element
//!   (`docs/testing.md`, "Acceptance criteria"). The rectangle is filled
//!   with a sentinel first: every element of the triangle must be written
//!   (one owner each), and the upper half of the diagonal square must still
//!   hold the sentinel.
//! - A stray table entry, or a batch one element short, is refused before
//!   anything is enqueued, naming the kernel: the batch still holds its
//!   fill.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

mod common;

use std::path::{Path, PathBuf};

use common::{SENTINEL, device, filled, ledger, pinned, read, refusal};
use fb_basis::BasisSet;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::Stream;
use fb_integrals_sys::{
    FB_CONVENTIONAL_PAIR_FIELDS, FB_CONVENTIONAL_TASK_FIELDS, PairIndex, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, conventional_eri_class,
    ket_at, mmd_records, pair_index, rank_at, rec_begin_at, row_tasks, shells_len, tables_len,
};

const PAIR: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;
const TASK: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

/// `basis` placed on the molecule at `xyz`, primitive-normalized as the
/// pipeline does.
fn basis(xyz: &Path, basis: &str) -> BasisSet {
    let molecule = fb_io::xyz::read_xyz(xyz, 0, 1).expect("the molecule reads");
    fb_io::basis::resolve_basis(basis)
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule")
}

/// The workspace's shared water.
fn water_xyz() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz")
}

const fn tri(n: usize) -> usize {
    n * (n + 1) / 2
}

/// One pair class: its momenta, its records on the device, and its pair
/// table as the launch takes it.
struct Class {
    l: (i32, i32),
    n_rec: usize,
    records: DeviceBuf<f64>,
    pairs: Vec<i32>,
}

/// Every pair class of `basis`, `(la, lb)` ascending, each unordered shell
/// pair once with the shell of `la` first, and each class's records formed
/// by `mmd_records`.
fn classes(budget: &Budget<'_>, stream: &Stream, basis: &BasisSet) -> Vec<Class> {
    let shells = basis.shells();
    let n_shell = shells.len();
    let n_prim: usize = shells.iter().map(|s| s.nprimitives() as usize).sum();
    let mut doubles = vec![0.0; shells_len(n_shell, n_prim)];
    let mut prim_begin = vec![0i32];
    let mut prim = 0;
    for (s, shell) in shells.iter().enumerate() {
        for p in shell.primitives() {
            doubles[prim] = p.exponent;
            doubles[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        prim_begin.push(prim as i32);
        let c = shell.center();
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            doubles[centre_at(n_shell, n_prim, axis) + s] = x;
        }
    }
    let d_shells = device(budget, stream, &doubles);
    type Pairs = Vec<(usize, usize)>;
    let mut by_class: Vec<((i32, i32), Pairs)> = Vec::new();
    for i in 0..n_shell {
        for j in i..n_shell {
            let (li, lj) = (shells[i].angular_momentum(), shells[j].angular_momentum());
            let (l, pair) = if li > lj {
                ((lj, li), (j, i))
            } else {
                ((li, lj), (i, j))
            };
            match by_class.iter_mut().find(|(c, _)| *c == l) {
                Some((_, pairs)) => pairs.push(pair),
                None => by_class.push((l, vec![pair])),
            }
        }
    }
    by_class.sort_by_key(|(l, _)| *l);
    let mut rank_of_l = [0i32; 8];
    let mut rank = Vec::new();
    for shell in shells {
        let l = shell.angular_momentum() as usize;
        rank.push(rank_of_l[l]);
        rank_of_l[l] += 1;
    }
    by_class
        .into_iter()
        .map(|(l, pairs)| {
            let n_pairs = pairs.len();
            let mut tables = vec![0i32; tables_len(n_shell, n_pairs)];
            tables[..=n_shell].copy_from_slice(&prim_begin);
            for s in 0..n_shell {
                tables[ao_offset_at(n_shell) + s] = basis.ao_offset_cart(s as u32) as i32;
                tables[rank_at(n_shell) + s] = rank[s];
            }
            let mut table = vec![0i32; PAIR * n_pairs];
            let mut n_rec = 0;
            for (k, &(a, b)) in pairs.iter().enumerate() {
                tables[rec_begin_at(n_shell) + k] = n_rec as i32;
                table[k] = n_rec as i32;
                n_rec += (shells[a].nprimitives() * shells[b].nprimitives()) as usize;
                tables[rec_begin_at(n_shell) + k + 1] = n_rec as i32;
                table[n_pairs + k] = n_rec as i32;
                tables[bra_at(n_shell, n_pairs) + k] = a as i32;
                tables[ket_at(n_shell, n_pairs) + k] = b as i32;
                table[2 * n_pairs + k] = basis.ao_offset_sphe(a as u32) as i32;
                table[3 * n_pairs + k] = basis.ao_offset_sphe(b as u32) as i32;
            }
            let mut records = budget.device::<f64>(0, RECORD_F64_FIELDS * n_rec);
            let mut ints = budget.device::<i32>(0, RECORD_I32_FIELDS * n_rec);
            let mut t_dev = budget.device::<i32>(0, tables.len());
            mmd_records(
                stream,
                (n_shell, n_prim),
                &d_shells,
                (n_pairs, n_rec),
                pinned(budget, &tables),
                &mut t_dev,
                &mut records,
                &mut ints,
            )
            .expect("the records")
            .sync()
            .expect("the sync");
            Class {
                l,
                n_rec,
                records,
                pairs: table,
            }
        })
        .collect()
}

/// The batch `[start, end)` of every class pair launched into a rectangle
/// filled with the sentinel, read back.
fn batch<D: fb_core_gpu::device::DeviceSlice<i32>>(
    budget: &Budget<'_>,
    stream: &Stream,
    pidx: &PairIndex<'_, D>,
    classes: &[Class],
    (start, end): (usize, usize),
) -> Vec<f64> {
    let mut eri = filled::<f64>(budget, stream, (end - start) * end);
    let mut pending = Vec::new();
    for (i, x) in classes.iter().enumerate() {
        for y in &classes[i..] {
            let l = (x.l.0, x.l.1, y.l.0, y.l.1);
            let (n_b, n_k) = (x.pairs.len() / PAIR, y.pairs.len() / PAIR);
            let mut tasks = vec![0i32; TASK * n_b * n_k];
            let n_task = row_tasks(l, &x.pairs, &y.pairs, (start, end), &mut tasks);
            if n_task == 0 {
                continue;
            }
            let mut tables = x.pairs.clone();
            tables.extend_from_slice(&y.pairs);
            tables.extend_from_slice(&tasks[..n_task]);
            tables.extend_from_slice(&tasks[n_task..2 * n_task]);
            let mut t_dev = budget.device::<i32>(0, tables.len());
            pending.push(
                conventional_eri_class(
                    pidx,
                    l,
                    (x.n_rec, &x.records),
                    (y.n_rec, &y.records),
                    (n_b, n_k, n_task),
                    pinned(budget, &tables),
                    &mut t_dev,
                    (start, end),
                    &mut eri,
                )
                .expect("the launch"),
            );
        }
    }
    for p in pending {
        drop(p.sync().expect("the sync"));
    }
    read(budget, stream, &eri)
}

/// `rect`, the batch `[start, end)`'s rectangle, checked against
/// `reference`, its packed rows, at 1e-10 of the largest element, and
/// the upper half of its diagonal square still the sentinel.
fn compare(what: &str, rect: &[f64], reference: &[f64], (start, end): (usize, usize)) {
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    let max = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (mut worst, mut at, mut k) = (0.0f64, 0, 0);
    for r in start..end {
        for c in 0..end {
            let got = rect[(r - start) * end + c];
            if c > r {
                assert_eq!(got.to_bits(), sentinel, "{what}: ({r}, {c}) was written");
                continue;
            }
            let err = (got - reference[k]).abs();
            assert!(err.is_finite(), "{what}: ({r}, {c}) is {got}, unwritten");
            if err > worst {
                (worst, at) = (err, k);
            }
            k += 1;
        }
    }
    assert_eq!(k, reference.len(), "{what}: the batch's elements");
    println!("{what}: largest difference {worst:e}, max |(mn|ls)| = {max:e}");
    assert!(max > 0.5, "{what}: the reference is not empty: max {max:e}");
    assert!(
        worst <= 1e-10 * max,
        "{what}: largest difference {worst:e} (element {at}) over 1e-10 of max |(mn|ls)| = {max:e}"
    );
}

/// The packed pair index of `basis` and its classes, on device 0.
fn setup<'b>(
    budget: &'b Budget<'_>,
    stream: &'b Stream,
    basis: &BasisSet,
) -> (PairIndex<'b, DeviceBuf<i32>>, Vec<Class>) {
    let n_ao = basis.nao_sphe() as usize;
    let (pidx, up) = pair_index(
        stream,
        n_ao,
        budget.pinned::<i32>(0, n_ao * n_ao),
        budget.device::<i32>(0, n_ao * n_ao),
    )
    .expect("the pair index");
    drop(up.sync().expect("the sync"));
    (pidx, classes(budget, stream, basis))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_pyscf_in_three_batches() {
    check_library().expect("the library is the bindings'");
    let water = basis(&water_xyz(), "cc-pvdz");
    let n_ao = water.nao_sphe() as usize;
    assert_eq!(n_ao, 24, "water's spherical AOs in cc-pVDZ");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &water);
    let reference = fb_io::npy::read_npy(&data("h2o_cc-pvdz_eri.npy"))
        .expect("the reference reads")
        .data;
    // Three runs of whole shells, cut at a third and two thirds of them.
    let n_shell = water.nshells();
    let cuts = [
        0,
        water.ao_offset_sphe(n_shell / 3) as usize,
        water.ao_offset_sphe(2 * n_shell / 3) as usize,
        n_ao,
    ];
    for w in cuts.windows(2) {
        let rows = (tri(w[0]), tri(w[1]));
        let rect = batch(&budget, &stream, &pidx, &classes, rows);
        // The packed rows of the batch: row r's r + 1 elements at
        // r (r + 1) / 2.
        compare(
            &format!("water, AOs [{}, {})", w[0], w[1]),
            &rect,
            &reference[tri(rows.0)..tri(rows.1)],
            rows,
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn hydrogen_fluoride_in_def2_tzvp_matches_pyscf_in_the_f_shells_rows() {
    check_library().expect("the library is the bindings'");
    let hf = basis(&data("hf.xyz"), "def2-tzvp");
    let n_ao = hf.nao_sphe() as usize;
    let last = hf.nshells() - 1;
    assert_eq!(
        (
            hf.shells()[last as usize].angular_momentum(),
            hf.ao_offset_sphe(last),
            n_ao
        ),
        (3, 30, 37),
        "fluorine's f shell is the last, AOs [30, 37)"
    );
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &hf);
    let reference = fb_io::npy::read_npy(&data("hf_def2-tzvp_eri.npy"))
        .expect("the reference reads")
        .data;
    let rows = (tri(30), tri(37));
    let rect = batch(&budget, &stream, &pidx, &classes, rows);
    compare(
        "hydrogen fluoride, the f shell's rows",
        &rect,
        &reference,
        rows,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stray_entry_or_a_short_batch_is_refused_before_anything_is_enqueued() {
    let water = basis(&water_xyz(), "cc-pvdz");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &water);
    // The (ss|ss) class, the whole triangle.
    let x = &classes[0];
    let n = x.pairs.len() / PAIR;
    let rows = (0, pidx.n_pp());
    let mut tasks = vec![0i32; TASK * n * n];
    let n_task = row_tasks((0, 0, 0, 0), &x.pairs, &x.pairs, rows, &mut tasks);
    let mut good = x.pairs.clone();
    good.extend_from_slice(&x.pairs);
    good.extend_from_slice(&tasks[..TASK * n_task]);
    let len = rows.1 * rows.1;
    let mut eri = filled::<f64>(&budget, &stream, len);
    let mut short = filled::<f64>(&budget, &stream, len - 1);
    let mut t_dev = budget.device::<i32>(0, good.len());
    stream.sync().expect("the sync");
    let launch = |tables: &[i32], eri: &mut DeviceBuf<f64>, t_dev: &mut DeviceBuf<i32>| {
        drop(conventional_eri_class(
            &pidx,
            (0, 0, 0, 0),
            (x.n_rec, &x.records),
            (x.n_rec, &x.records),
            (n, n, n_task),
            pinned(&budget, tables),
            t_dev,
            rows,
            eri,
        ));
    };
    let mut stray_records = good.clone();
    stray_records[n] = x.n_rec as i32 + 1; // the first pair's rec1
    let mut stray_shell = good.clone();
    stray_shell[PAIR * n + 2 * n] = 24; // the ket's first pair's off_a
    let mut stray_task = good.clone();
    stray_task[2 * PAIR * n] = n as i32; // the first task's bra pair
    let mut messages = Vec::new();
    for tables in [&stray_records, &stray_shell, &stray_task] {
        messages.push(refusal(|| launch(tables, &mut eri, &mut t_dev)));
    }
    messages.push(refusal(|| launch(&good, &mut short, &mut t_dev)));
    for m in &messages {
        assert!(
            m.contains("fb_conventional_eri_class"),
            "a refusal that does not name the kernel: {m}"
        );
    }
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    for (what, d) in [("eri", &eri), ("the short eri", &short)] {
        assert!(
            read(&budget, &stream, d)
                .iter()
                .all(|v| v.to_bits() == sentinel),
            "{what} was written"
        );
    }
}
