//! The ring's EDIIS half for an open shell on GPU 0: both spins'
//! densities and Fock matrices filed beside each pair and their traces
//! summed over the spins, and the open shell's pair refused at a half that
//! holds no spin Fock matrices.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::fault::inject;
use fb_core_gpu::device::{GpuResources, Stream};
use fb_recipes::diis::{Diis, DiisRing, EnergyRing, Spins};
use wwr_sys::wwr_blas_status;

/// The AOs: each matrix `N²` doubles.
const N: usize = 2;
/// The ring's pairs.
const CAP: usize = 3;
/// The turns filed: two, so the solves run over a history of two.
const TURNS: usize = 2;

/// `data` uploaded into a device buffer of `budget`.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// A symmetric `N × N` matrix with no short binary form, seeded by `s`.
fn symmetric(s: usize) -> Vec<f64> {
    let r = |k: usize| ((k * 7919 + s * 104_729) % 1013) as f64 / 1013.0 - 0.5;
    let mut m = vec![0.0; N * N];
    for i in 0..N {
        for j in 0..=i {
            let v = r(i * N + j);
            (m[i + j * N], m[j + i * N]) = (v, v);
        }
    }
    m
}

/// `tr(F D)` of two symmetric matrices: the dot of their elements.
fn trace(f: &[f64], d: &[f64]) -> f64 {
    f.iter().zip(d).map(|(a, b)| a * b).sum()
}

/// Two open-shell turns through `DiisRing::extrapolate`, each filing
/// `[Dα, Dβ]` and `[Fα, Fβ]` beside its pair: the energy half's
/// `tr(F_i D_j)` is `tr(Fα_i Dα_j) + tr(Fβ_i Dβ_j)` for every held `i, j`,
/// within a few ulps of a dot of eight terms of order one (1e-14). A
/// third turn whose first trace fails is the caller's `Err` naming the
/// call. Then the same pair at a half with no spin Fock matrices is
/// `Unsupported`.
/// Catches an open shell's traces taken over the pairs' iterates, which
/// are ROHF's Roothaan matrix and not a gradient of its energy, or over
/// one spin alone, or a spin filed at the other's offset: no closed-shell
/// case reaches the [`Spins::Open`] arm, and fb-steps' ROHF EDIIS run is a
/// slow case; and a failed trace dropped by the energy half.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one ring filed turn by turn, then every trace of what it holds"
)]
fn an_open_shells_traces_sum_both_spins() {
    fb_recipes::check_library().unwrap();
    let n2 = N * N;
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("diis");
    let mut layout = Layout::new();
    let spans = (
        layout.span::<f64>(CAP * n2),
        layout.span::<f64>(CAP * n2),
        layout.span::<f64>(CAP * CAP),
        layout.span::<f64>(CAP),
        layout.span::<i32>(1),
    );
    let energy_spans = (
        layout.span::<f64>(CAP * 2 * n2),
        layout.span::<f64>(CAP * 2 * n2),
        layout.span::<f64>(CAP),
        layout.span::<f64>(CAP * CAP),
        layout.span::<f64>(CAP),
        layout.span::<f64>(1),
    );
    let star = layout.span::<f64>(n2);
    budget.scratch(0, Kind::Device, layout.bytes());

    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    // Per turn t: F (the pair's), its residual, Dα, Dβ, Fα, Fβ, E.
    let host: Vec<[Vec<f64>; 6]> = (0..TURNS)
        .map(|t| std::array::from_fn(|k| symmetric(10 * t + k)))
        .collect();
    let inputs: Vec<[DeviceBuf<f64>; 6]> = host
        .iter()
        .map(|m| std::array::from_fn(|k| device(&budget, stream, &m[k])))
        .collect();
    let energies: Vec<DeviceBuf<f64>> = (0..TURNS)
        .map(|t| device(&budget, stream, &[-1.0 - t as f64]))
        .collect();
    let readback = budget.pinned::<f64>(0, CAP * CAP);
    ledger.finish(&["diis"], &[vec![]]).unwrap();

    let lease = ledger.lease("diis");
    let dev = |span| lease.device(0, span);
    let (iterates, residuals, gram, coefficients, singular) = spans;
    let (densities, spin_focks, e_energies, traces, e_coefficients, model) = energy_spans;
    let mut ring = DiisRing {
        iterates: dev(iterates),
        residuals: dev(residuals),
        gram: dev(gram),
        coefficients: dev(coefficients),
        singular: lease.device(0, singular),
        energy: Some(EnergyRing {
            densities: dev(densities),
            spin_focks: Some(dev(spin_focks)),
            energies: dev(e_energies),
            traces: dev(traces),
            coefficients: dev(e_coefficients),
            model: dev(model),
            cdiis_below: 1e-4,
            ediis_above: 1e-1,
        }),
    };
    let mut f_star = dev(star);
    let mut cursor = Diis::new(CAP);
    for (t, [f, e, da, db, fa, fb]) in inputs.iter().enumerate() {
        let turn = cursor.advance();
        let spins = Spins::Open([da, db], [fa, fb]);
        ring.extrapolate(
            &held,
            N * N,
            turn,
            (f, e),
            (spins, &energies[t]),
            &mut f_star,
        )
        .unwrap();
    }
    let stream = held.stream();
    let energy = ring.energy.as_ref().unwrap();
    let got = stream.download(readback, &energy.traces).unwrap();
    let got = got.sync().unwrap();
    for i in 0..TURNS {
        for j in 0..TURNS {
            let ([.., fa, fb], [_, _, da, db, ..]) = (&host[i], &host[j]);
            let want = trace(&fa[..], &da[..]) + trace(&fb[..], &db[..]);
            let at = i + j * CAP;
            assert!(
                (got[at] - want).abs() <= 1e-14,
                "tr(F_{i} D_{j}): {} against {want}",
                got[at]
            );
        }
    }

    inject("gemm", wwr_blas_status::WWR_BLAS_STATUS_EXECUTION_FAILED);
    let [f, e, da, db, fa, fb] = &inputs[1];
    let turn = cursor.advance();
    let spins = Spins::Open([da, db], [fa, fb]);
    let failed = ring.extrapolate(
        &held,
        N * N,
        turn,
        (f, e),
        (spins, &energies[1]),
        &mut f_star,
    );
    let error = failed.expect_err("the injected trace succeeded");
    assert_eq!(error.message, "gemm: WWR_BLAS_STATUS_EXECUTION_FAILED");

    ring.energy.as_mut().unwrap().spin_focks = None;
    let [f, e, da, db, fa, fb] = &inputs[0];
    let turn = cursor.advance();
    let spins = Spins::Open([da, db], [fa, fb]);
    let refused = ring.extrapolate(
        &held,
        N * N,
        turn,
        (f, e),
        (spins, &energies[0]),
        &mut f_star,
    );
    let error = refused.expect_err("an open shell at a closed shell's half");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
}
