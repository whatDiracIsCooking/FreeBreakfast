//! One launch of each scatter kernel and of the workspace's slab kernel
//! `sxeri`, class by class, on GPU 0 (the README's kernel table):
//!
//! ```text
//! cargo run --release --example measure -- <molecule.xyz> <basis>
//! ```
//!
//! For each of (pp|pp), (dd|dd) and (ff|ff) the rows are the row block of
//! the basis's last shell of that momentum, and the tasks the class's
//! alone, of the first pass of `G` (`(mn|ls)`): layout A's tile is those
//! rows by every column left of them ([`xsxeri_pass`]), layout B's those
//! rows across the full width ([`rxsxeri_pass`]), and `sxeri`'s batch
//! those rows by every column up to their end
//! (`fb_integrals_sys::conventional_eri_pass`). Each launch is made once
//! to load its kernel, then again between two stream syncs, timed. Prints
//! a line a kernel and class: the tasks, the elements written (each with
//! 12, 6 and 1 values), the seconds and the elements a second.

#![allow(
    clippy::disallowed_methods,
    reason = "a bench waits on its stream around each timed launch"
)]

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{GpuResources, Stream};
use fb_full_eri_gradient::cuts::{Layout, Tile, tri};
use fb_full_eri_gradient::launch::{pair_index, rxsxeri_pass, xsxeri_pass};
use fb_full_eri_gradient::records::{PAIR_FIELDS, PairTables};
use fb_full_eri_gradient::tasks::{ClassPairTasks, ROLE_FIELDS, TASK_FIELDS, class_pair_tasks};
use fb_integrals_sys::{
    G_PASSES, RECORD_F64_FIELDS, RECORD_I32_FIELDS, centre_at, conventional_eri_pass, mmd_records,
    shells_len,
};

/// `data` in pinned memory.
fn pinned<T: Plain>(budget: &Budget<'_>, data: &[T]) -> PinnedBuf<T> {
    let mut p = budget.pinned::<T>(0, data.len());
    p.copy_from_slice(data);
    p
}

/// Each class's records on the device, formed by `mmd_records` from the
/// tables' host half.
fn records(
    budget: &Budget<'_>,
    stream: &Stream,
    basis: &BasisSet,
    tables: &PairTables,
) -> Result<Vec<DeviceBuf<f64>>> {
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
    let mut d_shells = budget.device::<f64>(0, doubles.len());
    drop(
        stream
            .upload(&mut d_shells, pinned(budget, &doubles))?
            .sync()?,
    );
    let mut out = Vec::new();
    for (c, t) in tables.classes.iter().zip(&tables.records.tables) {
        let mut f64s = budget.device::<f64>(0, RECORD_F64_FIELDS * c.n_rec);
        let mut i32s = budget.device::<i32>(0, RECORD_I32_FIELDS * c.n_rec);
        let mut t_dev = budget.device::<i32>(0, t.len());
        drop(
            mmd_records(
                stream,
                (n_shell, n_prim),
                &d_shells,
                (c.n_pair, c.n_rec),
                pinned(budget, t),
                &mut t_dev,
                &mut f64s,
                &mut i32s,
            )?
            .sync()?,
        );
        out.push(f64s);
    }
    Ok(out)
}

/// One kernel's launch over one class's tasks: which, and into what.
#[derive(Clone, Copy)]
enum Kernel {
    /// Layout A's `xsxeri`, its tile the rows by the columns left of them.
    A,
    /// Layout B's `rxsxeri`, its tile the rows across the full width.
    B,
    /// The workspace's `sxeri`, its batch the rows by the columns up to
    /// their end.
    Slab,
}

fn run(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: measure <molecule.xyz> <basis>";
    let [xyz, basis] = args else {
        return Err(Error::config(USAGE));
    };
    let molecule = fb_io::xyz::read_xyz(Path::new(xyz), 0, 1)?;
    let basis = fb_io::basis::resolve_basis(basis)?
        .primitive_normalized()
        .place(&molecule)?;
    let n_ao = basis.nao_sphe() as usize;
    let n_pp = tri(n_ao);
    let tables = PairTables::new(&basis);
    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("measure");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("the GPU's lock");
    let stream = gpu.stream();
    let records = records(&budget, stream, &basis, &tables)?;
    let (pidx, up) = pair_index(
        stream,
        n_ao,
        budget.pinned::<i32>(0, n_ao * n_ao),
        budget.device::<i32>(0, n_ao * n_ao),
    )?;
    drop(up.sync()?);
    let (slab_pidx, up) = fb_integrals_sys::pair_index(
        stream,
        n_ao,
        budget.pinned::<i32>(0, n_ao * n_ao),
        budget.device::<i32>(0, n_ao * n_ao),
    )?;
    drop(up.sync()?);
    let pass = G_PASSES[0];
    println!("kernel class tasks elements seconds elements/s");
    for l in 1..=3 {
        let Some(c) = tables.classes.iter().position(|c| (c.la, c.lb) == (l, l)) else {
            println!("no class ({l}{l}|{l}{l})");
            continue;
        };
        let class = &tables.classes[c];
        let n_pair = tables.pairs[c].len() / PAIR_FIELDS;
        let shell = (0..basis.nshells())
            .rev()
            .find(|&s| basis.shells()[s as usize].angular_momentum() == l)
            .expect("the class has a shell");
        let first = basis.ao_offset_sphe(shell) as usize;
        let rows = tri(first)..tri(first + 2 * l as usize + 1);
        for kernel in [Kernel::A, Kernel::B, Kernel::Slab] {
            let (layout, tile) = match kernel {
                Kernel::A => (Layout::Triangle, 0..rows.start),
                Kernel::B => (Layout::Square, 0..n_pp),
                Kernel::Slab => (Layout::Triangle, 0..rows.end),
            };
            let tile = Tile {
                rows: rows.clone(),
                cols: tile,
            };
            // Layout A's tasks over every column up to the rows' end are
            // `pass_tasks`' of the batch, unfiltered: the slab's.
            let tasks: ClassPairTasks = class_pair_tasks(&tables, (c, c), pass.term, layout, &tile);
            let mut elements = 0usize;
            for t in &tasks.tasks {
                t.targets(&tables, (c, c), layout, false, |_, _| elements += 1);
            }
            let n_task = tasks.tasks.len();
            let mut fields = Vec::with_capacity(
                2 * tables.pairs[c].len() + (TASK_FIELDS + ROLE_FIELDS) * n_task,
            );
            fields.extend_from_slice(&tables.pairs[c]);
            fields.extend_from_slice(&tables.pairs[c]);
            fields.extend(tasks.fields());
            let mut tables_dev = budget.device::<i32>(0, fields.len());
            let len = match kernel {
                Kernel::A | Kernel::B => layout.values() * tile.elements(),
                Kernel::Slab => rows.len() * rows.end,
            };
            let mut out = budget.device::<f64>(0, len);
            stream.zero(&mut out)?;
            let mut seconds = 0.0;
            for _ in 0..2 {
                stream.sync()?;
                let start = Instant::now();
                let classes = (class.la, class.lb, class.la, class.lb);
                let on = (class.n_rec, &records[c]);
                let counts = (n_pair, n_pair, n_task);
                let up = match kernel {
                    Kernel::A => xsxeri_pass(
                        &pidx,
                        pass,
                        classes,
                        on,
                        on,
                        counts,
                        pinned(&budget, &fields),
                        &mut tables_dev,
                        &tile,
                        &mut out,
                    )?,
                    Kernel::B => rxsxeri_pass(
                        &pidx,
                        pass,
                        classes,
                        on,
                        on,
                        counts,
                        pinned(&budget, &fields),
                        &mut tables_dev,
                        &tile,
                        &mut out,
                    )?,
                    Kernel::Slab => conventional_eri_pass(
                        &slab_pidx,
                        pass,
                        classes,
                        on,
                        on,
                        counts,
                        pinned(&budget, &fields),
                        &mut tables_dev,
                        (rows.start, rows.end),
                        &mut out,
                    )?,
                };
                stream.sync()?;
                seconds = start.elapsed().as_secs_f64();
                drop(up.sync()?);
            }
            let name = match kernel {
                Kernel::A => "xsxeri",
                Kernel::B => "rxsxeri",
                Kernel::Slab => "sxeri",
            };
            let letter = ["s", "p", "d", "f"][l as usize];
            println!(
                "{name} ({letter}{letter}|{letter}{letter}) {n_task} {elements} {seconds:.6} {:.3e}",
                elements as f64 / seconds
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("measure: {e}");
            ExitCode::FAILURE
        }
    }
}
