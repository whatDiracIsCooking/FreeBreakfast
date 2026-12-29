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
//!   (`docs/testing.md`, "Acceptance criteria"). The kernels add into the
//!   rectangle, so its lower triangle is zeroed first and the upper half of
//!   its diagonal square filled with a sentinel, which it must still hold.
//! - A stray table entry, or a batch one element short, is refused before
//!   anything is enqueued, naming the kernel: the batch still holds its
//!   fill.
//!
//! And `conventional_eri_pass`, the scatter passes of `G` and `X`
//! (`docs/conventional_eri.md`, "The build"):
//!
//! - `pass_tasks`' staging, on the host: in hydrogen fluoride's def2-TZVP,
//!   for each term and batch, every element of the batch's lower triangle
//!   is written by exactly one element of one task, with the term's
//!   integral, and nothing above the diagonal.
//! - Hydrogen fluoride's `X` and `G` (every class through (ff|ff)), built
//!   by their passes into the whole triangle and into three batches,
//!   against a host gather of the A pass's whole triangle,
//!   `X = ½ ((ml|ns) + (ms|nl))` and `G = A − ½ X`, at 1e-10 of each
//!   slab's largest element; the upper half of each diagonal square still
//!   the sentinel.
//! - Water's `G` in a cc-pVQZ read from a path (every class through
//!   (gg|gg)), built by its passes into oxygen's g shell's row block,
//!   against PySCF's `int2e_sph` combination `A − ½ X` over the same basis
//!   JSON, every fifth element of the batch, at 1e-10 of the largest of
//!   them; the upper half of the diagonal square still the sentinel.
//! - A stray role is refused before anything is enqueued, naming the
//!   kernel.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use std::path::{Path, PathBuf};

use common::{SENTINEL, device, filled, pinned, read, refusal};
use fb_basis::BasisSet;
use fb_core::primitives::{lower_index, max_abs, triangle_len};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::Stream;
use fb_core_gpu::testing;
use fb_integrals_sys::{
    FB_CONVENTIONAL_PAIR_FIELDS, FB_CONVENTIONAL_ROLE_FIELDS, FB_CONVENTIONAL_TASK_FIELDS,
    G_PASSES, PairIndex, Pass, RECORD_F64_FIELDS, RECORD_I32_FIELDS, Term, X_PASSES, ao_offset_at,
    bra_at, centre_at, check_library, conventional_eri_class, conventional_eri_pass, ket_at,
    mmd_records, pair_index, pass_tasks, rank_at, rec_begin_at, row_tasks, shells_len, tables_len,
};

const PAIR: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;
const TASK: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;
const ROLE: usize = FB_CONVENTIONAL_ROLE_FIELDS as usize;
/// The most target blocks a quartet holds for one term.
const BLOCKS: usize = 4;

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

/// One pair class: its momenta, its records on the device, and its pair
/// table as the launch takes it.
struct Class {
    l: (i32, i32),
    n_rec: usize,
    records: DeviceBuf<f64>,
    pairs: Vec<i32>,
}

/// A pair class's shell pairs, the shell of `la` first.
type Pairs = Vec<(usize, usize)>;

/// The shell pairs of `basis` by pair class, `(la, lb)` ascending, each
/// unordered shell pair once with the shell of `la` first.
fn by_class(basis: &BasisSet) -> Vec<((i32, i32), Pairs)> {
    let shells = basis.shells();
    let mut by_class: Vec<((i32, i32), Pairs)> = Vec::new();
    for i in 0..shells.len() {
        for j in i..shells.len() {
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
    by_class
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
    let mut rank_of_l = [0i32; 8];
    let mut rank = Vec::new();
    for shell in shells {
        let l = shell.angular_momentum() as usize;
        rank.push(rank_of_l[l]);
        rank_of_l[l] += 1;
    }
    by_class(basis)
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

/// The rectangle of the batch `[start, end)` as a build hands it to the
/// kernels, which add into it: its lower triangle zeroed, and the upper
/// half of its diagonal square the sentinel, which nothing may write.
fn lower_zeroed(
    budget: &Budget<'_>,
    stream: &Stream,
    (start, end): (usize, usize),
) -> DeviceBuf<f64> {
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]);
    let rect: Vec<f64> = (start..end)
        .flat_map(|r| (0..end).map(move |c| if c > r { sentinel } else { 0.0 }))
        .collect();
    device(budget, stream, &rect)
}

/// The batch `[start, end)` of every class pair launched into its
/// [`lower_zeroed`] rectangle, read back.
fn batch<D: fb_core_gpu::device::DeviceSlice<i32>>(
    budget: &Budget<'_>,
    stream: &Stream,
    pidx: &PairIndex<'_, D>,
    classes: &[Class],
    (start, end): (usize, usize),
) -> Vec<f64> {
    let mut eri = lower_zeroed(budget, stream, (start, end));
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
/// `reference`, every `stride`-th element of its packed rows from the
/// first, at 1e-10 of the largest of them; every lower element written,
/// and the upper half of its diagonal square still the sentinel.
fn compare(
    what: &str,
    rect: &[f64],
    (reference, stride): (&[f64], usize),
    (start, end): (usize, usize),
) {
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    let max = max_abs(reference);
    let (mut worst, mut at, mut k) = (0.0f64, 0, 0);
    for r in start..end {
        for c in 0..end {
            let got = rect[(r - start) * end + c];
            if c > r {
                assert_eq!(got.to_bits(), sentinel, "{what}: ({r}, {c}) was written");
                continue;
            }
            assert!(got.is_finite(), "{what}: ({r}, {c}) is {got}, unwritten");
            if k % stride == 0 {
                let err = (got - reference[k / stride]).abs();
                if err > worst {
                    (worst, at) = (err, k);
                }
            }
            k += 1;
        }
    }
    assert_eq!(
        k.div_ceil(stride),
        reference.len(),
        "{what}: the batch's elements"
    );
    println!("{what}: largest difference {worst:e}, max |reference| = {max:e}");
    assert!(max > 0.5, "{what}: the reference is not empty: max {max:e}");
    assert!(
        worst <= 1e-10 * max,
        "{what}: largest difference {worst:e} (element {at}) over 1e-10 of max |reference| = {max:e}"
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
    let ledger = testing::ledger(&[0]).unwrap();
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
        let rows = (triangle_len(w[0]), triangle_len(w[1]));
        let rect = batch(&budget, &stream, &pidx, &classes, rows);
        // The packed rows of the batch: row r's r + 1 elements at
        // r (r + 1) / 2.
        compare(
            &format!("water, AOs [{}, {})", w[0], w[1]),
            &rect,
            (&reference[triangle_len(rows.0)..triangle_len(rows.1)], 1),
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
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &hf);
    let reference = fb_io::npy::read_npy(&data("hf_def2-tzvp_eri.npy"))
        .expect("the reference reads")
        .data;
    let rows = (triangle_len(30), triangle_len(37));
    let rect = batch(&budget, &stream, &pidx, &classes, rows);
    compare(
        "hydrogen fluoride, the f shell's rows",
        &rect,
        (&reference, 1),
        rows,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stray_entry_or_a_short_batch_is_refused_before_anything_is_enqueued() {
    let water = basis(&water_xyz(), "cc-pvdz");
    let ledger = testing::ledger(&[0]).unwrap();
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

/// The shell pairs of `basis` as `classes` groups them, `(la, lb)`
/// ascending, each class's pair table with its two shells' first
/// spherical AOs (the record ranges, which the staging does not read,
/// left 0): the host's half of `classes`.
fn pair_tables(basis: &BasisSet) -> Vec<((i32, i32), Vec<i32>)> {
    by_class(basis)
        .into_iter()
        .map(|(l, pairs)| {
            let n = pairs.len();
            let mut table = vec![0i32; PAIR * n];
            for (k, &(a, b)) in pairs.iter().enumerate() {
                table[2 * n + k] = basis.ao_offset_sphe(a as u32) as i32;
                table[3 * n + k] = basis.ao_offset_sphe(b as u32) as i32;
            }
            (l, table)
        })
        .collect()
}

/// `pidx(m, n)` for any order.
fn pidx(m: usize, n: usize) -> usize {
    lower_index(m.max(n), m.min(n))
}

/// The packed pair `r` as `(m, n)`, `m >= n`.
fn unpair(r: usize) -> (usize, usize) {
    let m = ((8 * r + 1).isqrt() - 1) / 2;
    (m, r - triangle_len(m))
}

/// The integral `(p q|r t)` up to its eight-fold symmetry.
fn label([p, q, r, t]: [usize; 4]) -> [usize; 4] {
    let (x, y) = ((p.max(q), p.min(q)), (r.max(t), r.min(t)));
    let (hi, lo) = (x.max(y), x.min(y));
    [hi.0, hi.1, lo.0, lo.1]
}

/// The integral `term` gives the target `((m n), (l s))`.
fn term_label(term: Term, [m, n, l, s]: [usize; 4]) -> [usize; 4] {
    label(match term {
        Term::Coulomb => [m, n, l, s],
        Term::ExchangeL => [m, l, n, s],
        Term::ExchangeS => [m, s, n, l],
    })
}

/// The shell run cuts of `basis`: the whole triangle, then three runs cut at
/// a third and two thirds of the shells, as AO bounds.
fn batches(basis: &BasisSet) -> Vec<(usize, usize)> {
    let n_ao = basis.nao_sphe() as usize;
    let n_shell = basis.nshells();
    let cuts = [
        0,
        basis.ao_offset_sphe(n_shell / 3) as usize,
        basis.ao_offset_sphe(2 * n_shell / 3) as usize,
        n_ao,
    ];
    let mut out = vec![(0, triangle_len(n_ao))];
    out.extend(
        cuts.windows(2)
            .map(|w| (triangle_len(w[0]), triangle_len(w[1]))),
    );
    out
}

/// Hydrogen fluoride in def2-TZVP: an s, p, d and f on fluorine, hydrogen
/// first.
fn hydrogen_fluoride() -> BasisSet {
    basis(&data("hf.xyz"), "def2-tzvp")
}

#[test]
fn each_pass_stages_one_owner_for_every_element_of_a_batch() {
    let hf = hydrogen_fluoride();
    let n_ao = hf.nao_sphe() as usize;
    let width: Vec<usize> = (0..n_ao)
        .map(|ao| {
            let s = (0..hf.nshells())
                .rev()
                .find(|&s| hf.ao_offset_sphe(s) as usize <= ao)
                .expect("a shell");
            2 * hf.shells()[s as usize].angular_momentum() as usize + 1
        })
        .collect();
    let first: Vec<usize> = (0..n_ao)
        .map(|ao| {
            (0..hf.nshells())
                .map(|s| hf.ao_offset_sphe(s) as usize)
                .filter(|&o| o <= ao)
                .max()
                .expect("a shell")
        })
        .collect();
    let tables = pair_tables(&hf);
    for term in [Term::Coulomb, Term::ExchangeL, Term::ExchangeS] {
        for (start, end) in batches(&hf) {
            // Each element's writes and the integral each wrote.
            let mut wrote: Vec<Vec<[usize; 4]>> = vec![Vec::new(); (end - start) * end];
            for (i, (lx, x)) in tables.iter().enumerate() {
                for (ly, y) in &tables[i..] {
                    let l = (lx.0, lx.1, ly.0, ly.1);
                    let (n_b, n_k) = (x.len() / PAIR, y.len() / PAIR);
                    let mut out = vec![0i32; (TASK + ROLE) * BLOCKS * n_b * n_k];
                    let n_task = pass_tasks(term, l, x, y, (start, end), &mut out);
                    for t in 0..n_task {
                        let (b, k) = (out[t] as usize, out[n_task + t] as usize);
                        let role = &out[TASK * n_task + ROLE * t..][..ROLE];
                        let off = [
                            x[2 * n_b + b],
                            x[3 * n_b + b],
                            y[2 * n_k + k],
                            y[3 * n_k + k],
                        ]
                        .map(|o| o as usize);
                        let w = off.map(|o| width[o]);
                        assert_eq!(
                            off.map(|o| first[o]),
                            off,
                            "a pair's shells start their blocks"
                        );
                        for fa in off[0]..off[0] + w[0] {
                            for fb in off[1]..off[1] + w[1] {
                                for fc in off[2]..off[2] + w[2] {
                                    for fd in off[3]..off[3] + w[3] {
                                        let f = [fa, fb, fc, fd];
                                        let [m, n, l, s] =
                                            [0, 1, 2, 3].map(|r| f[role[r] as usize]);
                                        if n > m || s > l {
                                            continue;
                                        }
                                        let (pr, pc) = (pidx(m, n), pidx(l, s));
                                        if role[4] == 1 && pc > pr {
                                            continue;
                                        }
                                        let (r, c) = (pr.max(pc), pr.min(pc));
                                        if r < start || r >= end {
                                            continue;
                                        }
                                        wrote[(r - start) * end + c].push(label(f));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for r in start..end {
                for c in 0..end {
                    let got = &wrote[(r - start) * end + c];
                    if c > r {
                        assert!(got.is_empty(), "{term:?}: ({r}, {c}) above the diagonal");
                        continue;
                    }
                    let ((m, n), (l, s)) = (unpair(r), unpair(c));
                    assert_eq!(
                        got,
                        &vec![term_label(term, [m, n, l, s])],
                        "{term:?}, batch [{start}, {end}): ({r}, {c}) is written once with its term"
                    );
                }
            }
        }
    }
}

/// `passes` of the slab built into the batch `[start, end)` of its
/// [`lower_zeroed`] rectangle, in order on one stream, every class pair of
/// each, and read back.
fn slab<D: fb_core_gpu::device::DeviceSlice<i32>>(
    budget: &Budget<'_>,
    stream: &Stream,
    pidx: &PairIndex<'_, D>,
    classes: &[Class],
    passes: &[Pass],
    (start, end): (usize, usize),
) -> Vec<f64> {
    let mut eri = lower_zeroed(budget, stream, (start, end));
    let mut pending = Vec::new();
    for &pass in passes {
        for (i, x) in classes.iter().enumerate() {
            for y in &classes[i..] {
                let l = (x.l.0, x.l.1, y.l.0, y.l.1);
                let (n_b, n_k) = (x.pairs.len() / PAIR, y.pairs.len() / PAIR);
                let mut tasks = vec![0i32; (TASK + ROLE) * BLOCKS * n_b * n_k];
                let n_task = pass_tasks(pass.term, l, &x.pairs, &y.pairs, (start, end), &mut tasks);
                if n_task == 0 {
                    continue;
                }
                let mut tables = x.pairs.clone();
                tables.extend_from_slice(&y.pairs);
                tables.extend_from_slice(&tasks[..(TASK + ROLE) * n_task]);
                let mut t_dev = budget.device::<i32>(0, tables.len());
                pending.push((
                    conventional_eri_pass(
                        pidx,
                        pass,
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
                    t_dev,
                ));
            }
        }
    }
    for (p, t_dev) in pending {
        drop(p.sync().expect("the sync"));
        drop(t_dev);
    }
    read(budget, stream, &eri)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_passes_build_x_and_g_of_hydrogen_fluoride_in_one_batch_and_several() {
    check_library().expect("the library is the bindings'");
    let hf = hydrogen_fluoride();
    let n_ao = hf.nao_sphe() as usize;
    let n_pp = triangle_len(n_ao);
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx_dev, classes) = setup(&budget, &stream, &hf);
    assert_eq!(
        classes.iter().map(|c| c.l).max(),
        Some((3, 3)),
        "every class through (ff|ff)"
    );
    // The A pass's whole triangle, gathered on the host.
    let whole = batch(&budget, &stream, &pidx_dev, &classes, (0, n_pp));
    let a = |r: usize, c: usize| whole[r.max(c) * n_pp + r.min(c)];
    let x = |r: usize, c: usize| {
        let ((m, n), (l, s)) = (unpair(r), unpair(c));
        0.5 * (a(pidx(m, l), pidx(n, s)) + a(pidx(m, s), pidx(n, l)))
    };
    let g = |r: usize, c: usize| a(r, c) - 0.5 * x(r, c);
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    type Host<'f> = &'f dyn Fn(usize, usize) -> f64;
    for (what, passes, host) in [
        ("X", &X_PASSES[..], &x as Host<'_>),
        ("G", &G_PASSES[..], &g as Host<'_>),
    ] {
        let max = (0..n_pp)
            .flat_map(|r| (0..=r).map(move |c| (r, c)))
            .fold(0.0f64, |m, (r, c)| m.max(host(r, c).abs()));
        assert!(max > 0.5, "{what}: the reference is not empty: max {max:e}");
        for (start, end) in batches(&hf) {
            let rect = slab(&budget, &stream, &pidx_dev, &classes, passes, (start, end));
            let mut worst = 0.0f64;
            for r in start..end {
                for c in 0..end {
                    let got = rect[(r - start) * end + c];
                    if c > r {
                        assert_eq!(got.to_bits(), sentinel, "{what}: ({r}, {c}) was written");
                        continue;
                    }
                    let err = (got - host(r, c)).abs();
                    assert!(err.is_finite(), "{what}: ({r}, {c}) is {got}, unwritten");
                    worst = worst.max(err);
                }
            }
            println!(
                "{what}, rows [{start}, {end}): largest difference {worst:e}, max |{what}| = {max:e}"
            );
            assert!(
                worst <= 1e-10 * max,
                "{what}, rows [{start}, {end}): largest difference {worst:e} over 1e-10 of {max:e}"
            );
        }
    }
}

/// The stride of `h2o_cc-pvqz_g_rows.npy`'s sample of its batch
/// (`integrals/sys/tests/data/README.md`, "The conventional ERI").
const G_ROWS_STRIDE: usize = 5;

/// Slow (`docs/testing.md`, "Slow cases"): water's g rows in cc-pVQZ against
/// PySCF;
/// `the_passes_build_x_and_g_of_hydrogen_fluoride_in_one_batch_and_several` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_passes_build_g_of_water_in_cc_pvqz_in_the_g_shells_rows() {
    if fast_tests() {
        return;
    }
    check_library().expect("the library is the bindings'");
    let water = basis(&water_xyz(), data("cc-pvqz_h_o.json").to_str().unwrap());
    let g: Vec<u32> = (0..water.nshells())
        .filter(|&s| water.shells()[s as usize].angular_momentum() == 4)
        .collect();
    assert_eq!(
        (
            g.iter()
                .map(|&s| water.ao_offset_sphe(s))
                .collect::<Vec<_>>(),
            water.nao_sphe()
        ),
        (vec![46], 115),
        "oxygen's g shell is the one, AOs [46, 55) of 115"
    );
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &water);
    assert_eq!(
        classes.iter().map(|c| c.l).max(),
        Some((4, 4)),
        "every class through (gg|gg)"
    );
    let reference = fb_io::npy::read_npy(&data("h2o_cc-pvqz_g_rows.npy"))
        .expect("the reference reads")
        .data;
    let rows = (triangle_len(46), triangle_len(55));
    let rect = slab(&budget, &stream, &pidx, &classes, &G_PASSES, rows);
    compare(
        "water in cc-pVQZ, G in the g shell's rows",
        &rect,
        (&reference, G_ROWS_STRIDE),
        rows,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stray_role_is_refused_before_anything_is_enqueued() {
    let water = basis(&water_xyz(), "cc-pvdz");
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (pidx, classes) = setup(&budget, &stream, &water);
    let x = &classes[0];
    let n = x.pairs.len() / PAIR;
    let rows = (0, pidx.n_pp());
    let mut tasks = vec![0i32; (TASK + ROLE) * BLOCKS * n * n];
    let n_task = pass_tasks(
        Term::ExchangeL,
        (0, 0, 0, 0),
        &x.pairs,
        &x.pairs,
        rows,
        &mut tasks,
    );
    let mut tables = x.pairs.clone();
    tables.extend_from_slice(&x.pairs);
    tables.extend_from_slice(&tasks[..(TASK + ROLE) * n_task]);
    let role0 = 2 * PAIR * n + TASK * n_task;
    let mut eri = filled::<f64>(&budget, &stream, rows.1 * rows.1);
    let mut t_dev = budget.device::<i32>(0, tables.len());
    stream.sync().expect("the sync");
    let mut messages = Vec::new();
    for (at, value) in [(role0, 4), (role0 + 4, 2)] {
        let mut stray = tables.clone();
        stray[at] = value;
        messages.push(refusal(|| {
            drop(conventional_eri_pass(
                &pidx,
                X_PASSES[0],
                (0, 0, 0, 0),
                (x.n_rec, &x.records),
                (x.n_rec, &x.records),
                (n, n, n_task),
                pinned(&budget, &stray),
                &mut t_dev,
                rows,
                &mut eri,
            ));
        }));
    }
    for m in &messages {
        assert!(
            m.contains("fb_conventional_eri_pass") && m.contains("roles"),
            "a refusal that does not name the kernel and the roles: {m}"
        );
    }
    let sentinel = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    assert!(
        read(&budget, &stream, &eri)
            .iter()
            .all(|v| v.to_bits() == sentinel),
        "eri was written"
    );
}
