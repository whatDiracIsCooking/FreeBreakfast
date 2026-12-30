//! `three_center_spherical_class`, the fully spherical packed (μν|P) over
//! `fb_core_gpu::device`'s stream and slices (tier 4).
//!
//! - One class, (p d | d), of water in cc-pVDZ against cc-pVDZ-JKFIT,
//!   launched on the inputs a since-removed prototype
//!   launched its own `ssperi3` library on, and compared with what it wrote
//!   (`integrals/sys/tests/data/README.md`, "The fully spherical class"). The kernel units are
//!   the same text and the inputs the same bits, so the bar, 1e-12 of the
//!   largest element, admits only a different code generation or store
//!   order.
//! - A slice one element short, or a cell outside the slices it indexes, is
//!   refused before anything is enqueued, naming the kernel: the batch and
//!   the device cells still hold the bytes they were filled with.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::path::{Path, PathBuf};

use common::{SENTINEL, device, filled, pinned, read, refusal};
use fb_core::primitives::max_abs;
use fb_core_gpu::device::Stream;
use fb_core_gpu::testing;
use fb_integrals_sys::{check_library, three_center_spherical_class};

use crate::common;

/// The class the reference holds.
const CLASS: (i32, i32, i32) = (1, 2, 2);

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn npy(name: &str) -> fb_io::npy::NpyArray {
    fb_io::npy::read_npy(&data(name)).expect("the reference reads")
}

/// The reference's inputs and its output.
struct Reference {
    records: Vec<f64>,
    aux: Vec<f64>,
    cells: Vec<i32>,
    n_col: usize,
    n_aux: usize,
    eri3: Vec<f64>,
}

fn reference() -> Reference {
    let eri3 = npy("spherical_eri3.npy");
    let cells = npy("spherical_cells.npy")
        .data
        .iter()
        .map(|&v| v as i32)
        .collect();
    Reference {
        records: npy("spherical_records.npy").data,
        aux: npy("spherical_aux.npy").data,
        cells,
        n_aux: eri3.shape[0],
        n_col: eri3.shape[1],
        eri3: eri3.data,
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn equals_the_experiments_output_on_water() {
    check_library().expect("the library is the bindings'");
    let r = reference();
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let d_records = device(&budget, &stream, &r.records);
    let d_aux = device(&budget, &stream, &r.aux);
    let cells = pinned(&budget, &r.cells);
    let mut d_cells = budget.device::<i32>(0, r.cells.len());
    let mut eri3 = budget.device::<f64>(0, r.n_col * r.n_aux);
    stream.zero(&mut eri3).expect("the zero");
    let cells = three_center_spherical_class(
        &stream,
        CLASS,
        r.records.len() / 11,
        &d_records,
        r.aux.len() / 5,
        &d_aux,
        r.cells.len() / 6,
        cells,
        &mut d_cells,
        (r.n_col, r.n_aux),
        &mut eri3,
    )
    .expect("the launch");
    let cells = cells.sync().expect("the sync");
    assert_eq!(cells[..], r.cells[..], "the cells come back as they went");
    let got = read(&budget, &stream, &eri3);
    let max = max_abs(&r.eri3);
    let worst = got
        .iter()
        .zip(&r.eri3)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max > 0.1, "the reference is not empty: max {max:e}");
    assert!(
        worst <= 1e-12 * max,
        "largest difference {worst:e} over 1e-12 of max |(μν|P)| = {max:e}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one good call's arguments, then each refusal as that call with one of them broken"
)]
fn a_short_slice_or_a_stray_cell_is_refused_before_anything_is_enqueued() {
    let r = reference();
    let (n_rec, n_aux_rec, n_cell) = (r.records.len() / 11, r.aux.len() / 5, r.cells.len() / 6);
    let (n_col, n_aux) = (r.n_col, r.n_aux);
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let records = device(&budget, &stream, &r.records);
    let short_records = device(&budget, &stream, &r.records[1..]);
    let aux = device(&budget, &stream, &r.aux);
    let short_aux = device(&budget, &stream, &r.aux[1..]);
    let cells = || pinned(&budget, &r.cells);
    let short_cells = pinned(&budget, &r.cells[1..]);
    // The last cell's destination one element further than the batch.
    let mut stray = r.cells.clone();
    let dst = 4 * n_cell + n_cell - 1;
    stray[dst] += i32::try_from(n_col * n_aux).unwrap();
    let stray = pinned(&budget, &stray);
    let mut d_cells = filled::<i32>(&budget, &stream, r.cells.len());
    let mut short_d_cells = filled::<i32>(&budget, &stream, r.cells.len() - 1);
    let mut eri3 = filled::<f64>(&budget, &stream, n_col * n_aux);
    let mut short_eri3 = filled::<f64>(&budget, &stream, n_col * n_aux - 1);
    stream.sync().expect("the sync");

    let mut messages = Vec::new();
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &short_records,
            n_aux_rec,
            &aux,
            n_cell,
            cells(),
            &mut d_cells,
            (n_col, n_aux),
            &mut eri3,
        );
    }));
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &records,
            n_aux_rec,
            &short_aux,
            n_cell,
            cells(),
            &mut d_cells,
            (n_col, n_aux),
            &mut eri3,
        );
    }));
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &records,
            n_aux_rec,
            &aux,
            n_cell,
            short_cells,
            &mut d_cells,
            (n_col, n_aux),
            &mut eri3,
        );
    }));
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &records,
            n_aux_rec,
            &aux,
            n_cell,
            cells(),
            &mut short_d_cells,
            (n_col, n_aux),
            &mut eri3,
        );
    }));
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &records,
            n_aux_rec,
            &aux,
            n_cell,
            cells(),
            &mut d_cells,
            (n_col, n_aux),
            &mut short_eri3,
        );
    }));
    messages.push(refusal(|| {
        let _ = three_center_spherical_class(
            &stream,
            CLASS,
            n_rec,
            &records,
            n_aux_rec,
            &aux,
            n_cell,
            stray,
            &mut d_cells,
            (n_col, n_aux),
            &mut eri3,
        );
    }));
    for m in &messages {
        assert!(
            m.contains("fb_three_center_spherical_class"),
            "a refusal that does not name the kernel: {m}"
        );
    }
    assert!(
        messages[5].contains(&format!("cell {}", n_cell - 1)),
        "the stray cell is named: {}",
        messages[5]
    );

    // Nothing was enqueued: every buffer a call could write holds its fill.
    let untouched = |bytes: Vec<u8>, what: &str| {
        assert!(
            bytes.iter().all(|&b| b == SENTINEL),
            "{what} was written by a refused call"
        );
    };
    let as_bytes_f64 = |v: Vec<f64>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let as_bytes_i32 = |v: Vec<i32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    untouched(as_bytes_f64(read(&budget, &stream, &eri3)), "eri3");
    untouched(
        as_bytes_f64(read(&budget, &stream, &short_eri3)),
        "the short eri3",
    );
    untouched(
        as_bytes_i32(read(&budget, &stream, &d_cells)),
        "the device cells",
    );
    untouched(
        as_bytes_i32(read(&budget, &stream, &short_d_cells)),
        "the short device cells",
    );
}
