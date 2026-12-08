//! The loop's [`layout`] with no device: each refusal its `# Errors`
//! names, at the dims or options that reach it first, and the tenants
//! each option adds (`docs/testing.md`, "Tiers: where a check lives":
//! the budget's arithmetic is tier 3). `lwork` is a host closure here, as
//! a dry budget's is.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_orbital_opt::follow::Follow;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::{Accelerator, Options, layout};

/// The step's defaults (`fb_steps::ScfTable`'s), DIIS and no follow.
fn options() -> Options {
    Options {
        max_iterations: 100,
        energy_tolerance: 1e-8,
        commutator_tolerance: 1e-6,
        diis_history: 8,
        accelerator: Accelerator::Cdiis,
        cdiis_below: 1e-4,
        ediis_above: 1e-1,
        fp32_until: 1e-3,
        max_fp32_iterations: 20,
        fp32: false,
        algorithm: Algorithm::Diis,
        switch_below: 1e-2,
        max_diis_iterations: 50,
        follow: None,
    }
}

/// The follow at one root, the stability check's defaults.
fn follow(width: usize) -> Follow {
    Follow {
        roots: 1,
        tolerance: 1e-5,
        max_iterations: 100,
        width,
    }
}

/// A syevd's work at `order`, as a dry budget's query answers it.
fn lwork(order: usize) -> Result<usize> {
    Ok(2 * order * order + 6 * order + 1)
}

/// `layout`'s error at `n` AOs and `occupations` under `options`.
fn refused(n: usize, occupations: (usize, usize), options: &Options) -> Error {
    match layout(n, occupations, options, 0, lwork) {
        Ok(_) => panic!("{n} AOs at {occupations:?} under {options:?} laid out"),
        Err(e) => e,
    }
}

/// An `n²` past the BLAS's `i32` is `Unsupported`, naming the AOs; one at
/// it is laid out.
#[test]
fn an_n_squared_past_the_i32_is_refused() {
    let last = 46_340; // 46_340² < 2³¹ - 1 < 46_341²
    let e = refused(last + 1, (5, 5), &options());
    assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
    assert!(e.message.contains("46341 AOs"), "{e}");
    let at = layout(last, (5, 5), &options(), 0, |_| Ok(1));
    assert!(at.is_ok(), "{:?}", at.err());
}

/// GDM, TRAH and the follow are the closed shell's: each at an open shell
/// is `Unsupported`, naming both spins' electrons; the DIIS loop lays the
/// open shell out.
#[test]
fn a_minimiser_or_the_follow_at_an_open_shell_is_refused() {
    let minimisers = [
        Algorithm::Gdm,
        Algorithm::DiisGdm,
        Algorithm::Trah,
        Algorithm::DiisTrah,
    ];
    let mut cases: Vec<Options> = minimisers
        .iter()
        .map(|&algorithm| Options {
            algorithm,
            ..options()
        })
        .collect();
    cases.push(Options {
        follow: Some(follow(1)),
        ..options()
    });
    for case in &cases {
        let e = refused(24, (5, 4), case);
        assert_eq!(e.kind, ErrorKind::Unsupported, "{case:?}: {e}");
        assert!(
            e.message.contains("5 alpha electrons are not 4 beta"),
            "{e}"
        );
    }
    assert!(layout(24, (5, 4), &options(), 0, lwork).is_ok());
}

/// An open shell's EDIIS column is `2n²` doubles: past the `i32` it is
/// `Unsupported`, where the closed shell's `n²` and the open shell's
/// CDIIS at the same `n` are laid out.
#[test]
fn an_open_shells_ediis_column_past_the_i32_is_refused() {
    let n = 40_000; // n² < 2³¹ - 1 < 2n²
    let ediis = Options {
        accelerator: Accelerator::EdiisCdiis,
        ..options()
    };
    let e = refused(n, (5, 4), &ediis);
    assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
    assert!(e.message.contains("EDIIS column"), "{e}");
    for (occupations, options) in [((5, 5), ediis), ((5, 4), options())] {
        let at = layout(n, occupations, &options, 0, |_| Ok(1));
        assert!(at.is_ok(), "{occupations:?}: {:?}", at.err());
    }
}

/// A minimiser rotates occupied into virtual orbitals: with none occupied
/// or none virtual it is `Unsupported`, GDM's tenants refusing first, as
/// TRAH and the follow rotate by them.
#[test]
fn a_minimiser_with_no_rotation_is_refused() {
    let cases = [
        Options {
            algorithm: Algorithm::Gdm,
            ..options()
        },
        Options {
            algorithm: Algorithm::Trah,
            ..options()
        },
        Options {
            follow: Some(follow(1)),
            ..options()
        },
    ];
    for case in &cases {
        for occupied in [0, 12] {
            let e = refused(12, (occupied, occupied), case);
            assert_eq!(e.kind, ErrorKind::Unsupported, "{case:?}: {e}");
            assert!(
                e.message.contains(&format!(
                    "GDM rotates occupied into virtual orbitals, and {occupied} of 12"
                )),
                "{e}"
            );
        }
    }
}

/// GDM's history ring, 18 matrices of `n_vir n_occ`, past the `i32` is
/// `Unsupported`, at an `n²` that fits: half of 46 340 AOs occupied.
#[test]
fn gdms_history_past_the_i32_is_refused() {
    let gdm = Options {
        algorithm: Algorithm::Gdm,
        ..options()
    };
    let e = refused(46_340, (23_170, 23_170), &gdm);
    assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
    assert!(e.message.contains("GDM's history of 18"), "{e}");
}

/// The follow's 32-bit extents: its Davidson's subspace, 24 vectors of
/// `n_vir n_occ` (past the `i32` where GDM's 18 are not), and its pass's
/// left factors, `width × n n_occ`; each past it is `Unsupported`.
#[test]
fn the_follows_extents_past_the_i32_are_refused() {
    // 13_000 × 7_000 = 9.1e7 rotations: 18 of them fit an i32, 24 do not.
    let (n, o) = (20_000, 7_000);
    let gdm = Options {
        algorithm: Algorithm::Gdm,
        ..options()
    };
    let at = layout(n, (o, o), &gdm, 0, |_| Ok(1));
    assert!(at.is_ok(), "GDM's history fits: {:?}", at.err());
    let wide = Options {
        follow: Some(follow(1)),
        ..options()
    };
    let e = refused(n, (o, o), &wide);
    assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
    assert!(e.message.contains("past a 32-bit BLAS extent"), "{e}");
    // A pass too wide at water's size.
    let wide = Options {
        follow: Some(follow(usize::MAX / 2)),
        ..options()
    };
    let e = refused(24, (5, 5), &wide);
    assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
    assert!(e.message.contains("past a 32-bit BLAS extent"), "{e}");
}

/// `lwork`'s failure is the layout's, unchanged.
#[test]
fn the_work_querys_failure_is_the_layouts() {
    let e = match layout(24, (5, 5), &options(), 0, |order| {
        Err(Error::unsupported(format!("no work at {order}")))
    }) {
        Ok(_) => panic!("laid out"),
        Err(e) => e,
    };
    assert_eq!(e.kind, ErrorKind::Unsupported);
    assert_eq!(e.message, "no work at 24");
}

/// Each option adds its tenants and takes none away: EDIIS's energy
/// half, GDM's, TRAH's beside GDM's, the follow's beside GDM's; and the
/// caller's `staged` bytes at the front of the pinned layout, an open
/// shell's Fock matrix's staging, added there alone.
#[test]
fn each_option_adds_its_tenants() {
    let (n, closed, open) = (24, (5, 5), (5, 4));
    let bytes = |occupations, options: &Options, staged| {
        let l = layout(n, occupations, options, staged, lwork).expect("laid out");
        (l.device_bytes, l.pinned_bytes)
    };
    let diis = bytes(closed, &options(), 0);
    let with = |options: Options| bytes(closed, &options, 0);
    let ediis = with(Options {
        accelerator: Accelerator::EdiisCdiis,
        ..options()
    });
    let gdm = with(Options {
        algorithm: Algorithm::Gdm,
        ..options()
    });
    let trah = with(Options {
        algorithm: Algorithm::Trah,
        ..options()
    });
    let followed = with(Options {
        follow: Some(follow(1)),
        ..options()
    });
    assert!(ediis.0 > diis.0 && ediis.1 == diis.1, "{ediis:?} {diis:?}");
    assert!(gdm.0 > diis.0 && gdm.1 > diis.1, "{gdm:?} {diis:?}");
    assert!(trah.0 > gdm.0 && trah.1 > gdm.1, "{trah:?} {gdm:?}");
    assert!(
        followed.0 > gdm.0 && followed.1 > gdm.1,
        "{followed:?} {gdm:?}"
    );
    // `"diis+gdm"` holds GDM's tenants as `"gdm"` does.
    let diis_gdm = with(Options {
        algorithm: Algorithm::DiisGdm,
        ..options()
    });
    assert_eq!(diis_gdm, gdm);
    let fock = n * n * size_of::<f64>();
    let open_bytes = bytes(open, &options(), 0);
    let open_files = bytes(open, &options(), fock);
    assert_eq!(open_files.0, open_bytes.0);
    // At least the 24² doubles, and the spans after them realigned.
    let added = open_files.1 - open_bytes.1;
    assert!(fock <= added && added < 2 * fock, "{added} for {fock}");
}
