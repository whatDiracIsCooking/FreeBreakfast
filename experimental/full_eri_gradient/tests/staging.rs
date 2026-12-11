//! The staging on the host, no device: water in cc-pVDZ and cc-pVTZ, at
//! the reference's two budgets, each layout and each pass of `G`. The row
//! blocks are the reference's; the tiles cover each layout's region once;
//! every element the tiles cover has one owner among the tasks, counted
//! from their roles and offsets; and the pair tables hold every shell
//! pair once.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_full_eri_gradient::cuts::{Layout, Tile, row_ranges, shell_rows, tiles};
use fb_full_eri_gradient::records::{PAIR_FIELDS, PairTables};
use fb_full_eri_gradient::tasks::{ROLE_FIELDS, TASK_FIELDS, quartet, tile_tasks};
use fb_integrals_sys::G_PASSES;

/// The reference's two tile budgets, bytes.
const BUDGETS: [usize; 2] = [256 * 1024, 4 * 1024 * 1024];

/// The two systems: the reference's name and the carried basis.
const SYSTEMS: [(&str, &str); 2] = [("h2o_ccpvdz", "cc-pvdz"), ("h2o_ccpvtz", "cc-pvtz")];

const LAYOUTS: [Layout; 2] = [Layout::Triangle, Layout::Square];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// `name` placed on the workspace's water, primitive-normalized as the
/// pipeline does.
fn water(name: &str) -> BasisSet {
    let molecule =
        fb_io::xyz::read_xyz(&root().join("tests/data/h2o.xyz"), 0, 1).expect("the molecule reads");
    fb_io::basis::resolve_basis(name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule")
}

/// The reference's shell row cuts of `system`.
fn reference_cuts(system: &str) -> Vec<usize> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference/data")
        .join(format!("{system}.json"));
    let text = std::fs::read_to_string(&path).expect("the reference reads");
    let json: serde_json::Value = serde_json::from_str(&text).expect("the reference parses");
    json["shell_rows"]
        .as_array()
        .expect("shell_rows")
        .iter()
        .map(|v| v.as_u64().expect("a row") as usize)
        .collect()
}

/// How many of `tiles` hold each element of the `n_pp × n_pp`.
fn cover(tiles: &[Tile], n_pp: usize) -> Vec<u8> {
    let mut count = vec![0u8; n_pp * n_pp];
    for t in tiles {
        for r in t.rows.clone() {
            for c in t.cols.clone() {
                count[r * n_pp + c] += 1;
            }
        }
    }
    count
}

#[test]
fn the_row_blocks_are_the_references() {
    for (system, name) in SYSTEMS {
        let basis = water(name);
        assert_eq!(shell_rows(&basis), reference_cuts(system), "{system}");
    }
}

#[test]
fn the_pair_tables_hold_every_shell_pair_once() {
    for (system, name) in SYSTEMS {
        let basis = water(name);
        let tables = PairTables::new(&basis);
        let n_shell = basis.nshells() as usize;
        let mut seen = vec![0u8; n_shell * n_shell];
        for (c, class) in tables.classes.iter().enumerate() {
            let (t, n) = (&tables.pairs[c], class.n_pair);
            assert_eq!(t.len(), PAIR_FIELDS * n, "{system}: class {c}'s table");
            assert_eq!(t[0], 0, "{system}: class {c}'s first record");
            assert_eq!(
                t[2 * n - 1] as usize,
                class.n_rec,
                "{system}: class {c}'s records"
            );
            for k in 0..n {
                let (a, b) = (t[2 * n + k] as usize, t[3 * n + k] as usize);
                let shell = |ao: usize| {
                    (0..n_shell)
                        .find(|&s| basis.ao_offset_sphe(s as u32) as usize == ao)
                        .expect("a shell's first AO")
                };
                let (sa, sb) = (shell(a), shell(b));
                let l = |s: usize| basis.shells()[s].angular_momentum();
                assert_eq!(
                    (l(sa), l(sb)),
                    (class.la, class.lb),
                    "{system}: pair {k}'s class"
                );
                let records = basis.shells()[sa].nprimitives() * basis.shells()[sb].nprimitives();
                assert_eq!(
                    (t[n + k] - t[k]) as u32,
                    records,
                    "{system}: pair {k}'s records"
                );
                seen[sa.min(sb) * n_shell + sa.max(sb)] += 1;
            }
        }
        for i in 0..n_shell {
            for j in 0..n_shell {
                assert_eq!(
                    seen[i * n_shell + j],
                    u8::from(i <= j),
                    "{system}: pair ({i}, {j})"
                );
            }
        }
    }
}

#[test]
fn the_tiles_cover_each_layouts_region_once_within_the_budget() {
    for (system, name) in SYSTEMS {
        let cuts = shell_rows(&water(name));
        let n_pp = cuts[cuts.len() - 1];
        let block = |r: &std::ops::Range<usize>| {
            let (i, j) = (
                cuts.iter().position(|&c| c == r.start).expect("a cut"),
                cuts.iter().position(|&c| c == r.end).expect("a cut"),
            );
            j - i
        };
        for budget in BUDGETS {
            for layout in LAYOUTS {
                let v = layout.values();
                let all = tiles(&cuts, budget, layout);
                let count = cover(&all, n_pp);
                for r in 0..n_pp {
                    for c in 0..n_pp {
                        let want = match layout {
                            Layout::Triangle if r < c => count[r * n_pp + c].min(1),
                            _ => 1,
                        };
                        assert_eq!(
                            count[r * n_pp + c],
                            want,
                            "{system}, {budget} B, {layout:?}: element ({r}, {c})"
                        );
                    }
                }
                let ranges = row_ranges(&cuts, budget, v);
                for t in &all {
                    assert!(
                        t.bytes(v) <= budget || block(&t.cols) == 1,
                        "{system}, {budget} B, {layout:?}: {t:?} is over the budget"
                    );
                    assert!(ranges.contains(&t.rows), "{system}: {t:?}'s rows");
                    if layout == Layout::Triangle {
                        // Above the diagonal only in a diagonal tile.
                        assert!(t.diagonal() || t.cols.end <= t.rows.start, "{t:?}");
                    }
                }
                let diagonal = all.iter().filter(|t| t.diagonal()).count();
                let elements: usize = all.iter().map(Tile::elements).sum();
                println!(
                    "{system}, {budget} B, {layout:?}: {} row ranges, {} tiles ({diagonal} diagonal), {elements} elements of {}",
                    ranges.len(),
                    all.len(),
                    n_pp * n_pp
                );
            }
        }
    }
}

#[test]
fn every_covered_element_has_one_owner_in_each_pass() {
    for (system, name) in SYSTEMS {
        let basis = water(name);
        let tables = PairTables::new(&basis);
        let cuts = shell_rows(&basis);
        let n_pp = cuts[cuts.len() - 1];
        for budget in BUDGETS {
            for layout in LAYOUTS {
                let all = tiles(&cuts, budget, layout);
                let covered = cover(&all, n_pp);
                for (p, pass) in G_PASSES.iter().enumerate() {
                    let mut owners = vec![0u8; n_pp * n_pp];
                    let (mut n_task, mut n_mirror) = (0usize, 0usize);
                    for tile in &all {
                        for class_pair in tile_tasks(&tables, pass.term, layout, tile) {
                            let xy = (class_pair.x, class_pair.y);
                            let n = class_pair.tasks.len();
                            assert_eq!(class_pair.fields().len(), (TASK_FIELDS + ROLE_FIELDS) * n);
                            for task in &class_pair.tasks {
                                n_task += 1;
                                task.targets(&tables, xy, layout, tile.diagonal(), |r, c| {
                                    assert!(
                                        tile.rows.contains(&r) && tile.cols.contains(&c),
                                        "{system}, {layout:?}, pass {p}: ({r}, {c}) outside {tile:?}"
                                    );
                                    owners[r * n_pp + c] += 1;
                                });
                                // A mirror names the smaller pair, by first
                                // AOs, as its row pair.
                                let shells = quartet(&tables, xy, task);
                                let off = |k: usize| shells[task.roles[k] as usize].0;
                                n_mirror += usize::from((off(0), off(1)) < (off(2), off(3)));
                            }
                        }
                    }
                    let mut owned = 0usize;
                    for k in 0..n_pp * n_pp {
                        assert_eq!(
                            owners[k],
                            covered[k],
                            "{system}, {budget} B, {layout:?}, pass {p}: element ({}, {})",
                            k / n_pp,
                            k % n_pp
                        );
                        owned += usize::from(owners[k]);
                    }
                    println!(
                        "{system}, {budget} B, {layout:?}, pass {p}: {owned} elements owned once, {n_task} tasks ({n_mirror} mirror)"
                    );
                }
            }
        }
    }
}
