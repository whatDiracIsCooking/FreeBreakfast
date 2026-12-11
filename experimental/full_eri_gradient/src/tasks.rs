//! A tile's tasks: for each class pair and each pass, `pass_tasks`' tasks
//! whose target lies in the tile, in the layout `conventional_eri_pass`
//! takes (the two index fields of `n_task`, field-major, then
//! [`ROLE_FIELDS`] roles a task, task-major), and where each task's
//! elements go.
//!
//! A task is a canonical quartet and one target block of a pass, an
//! unordered pair of oriented shell pairs `P = (M, N)`, `Q = (L, S)`
//! (`M >= N`, `L >= S` by first AO), its roles the quartet positions of
//! the target's `m, n, l, s` and `diag`, 1 when `P = Q`. Its row block is
//! the row block of the larger of `M` and `L`, its column block the
//! smaller's.
//!
//! - **Layout A** keeps the task as `pass_tasks` makes it, when its row
//!   block is in the tile's rows and its column block in its columns. Its
//!   element goes where the triangle puts it, `(max, min)` of `(pidx(m,
//!   n), pidx(l, s))`, `pidx(m, n) >= pidx(l, s)` on a `diag` task
//!   ([`Task::targets`]). On a diagonal tile its `l, s` slots are the
//!   transposed element's `m, n`, so it owns both.
//! - **Layout B** places an element at `(pidx(m, n), pidx(l, s))` as the
//!   roles name it, the row pair the roles' `m, n`, with no `(max, min)`
//!   and no `diag` skip, so every task's roles name the row pair first and
//!   carry `diag` 0. The direct target names the larger pair (`P >= Q`,
//!   by first AOs) as the row pair, kept when its row block is in the
//!   tile's rows and its column block in its columns; it covers `P × Q`,
//!   and with `P = Q` the whole square of `P`. The mirror target, for `P
//!   != Q` alone, names the smaller pair as the row pair, kept when the
//!   smaller's block is in the tile's rows and the larger's in its
//!   columns: `Q × P`, above the triangle's diagonal.

use std::ops::Range;

use fb_integrals_sys::{
    FB_CONVENTIONAL_ROLE_FIELDS, FB_CONVENTIONAL_TASK_FIELDS, Term, pass_tasks,
};

use crate::cuts::{Layout, Tile, pidx, tri};
use crate::records::{PAIR_FIELDS, PairTables};

/// The roles of one task.
pub const ROLE_FIELDS: usize = FB_CONVENTIONAL_ROLE_FIELDS as usize;
/// The index fields of one task.
pub const TASK_FIELDS: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;

/// One task: its bra pair and ket pair, indices into their class's pair
/// table, and its roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Task {
    /// The bra pair's index in the bra class's table.
    pub bra: usize,
    /// The ket pair's.
    pub ket: usize,
    /// The block positions of the target's `m, n, l, s`, and `diag`.
    pub roles: [i32; ROLE_FIELDS],
}

/// The tasks of one class pair `(x, y)`, `x <= y`, in one tile and pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassPairTasks {
    /// The bra's class.
    pub x: usize,
    /// The ket's class.
    pub y: usize,
    /// The tasks.
    pub tasks: Vec<Task>,
}

impl ClassPairTasks {
    /// The tasks as `conventional_eri_pass` takes them after the two pair
    /// tables: the bra indices, the ket indices, then each task's roles.
    pub fn fields(&self) -> Vec<i32> {
        let n = self.tasks.len();
        let mut out = Vec::with_capacity((TASK_FIELDS + ROLE_FIELDS) * n);
        out.extend(self.tasks.iter().map(|t| t.bra as i32));
        out.extend(self.tasks.iter().map(|t| t.ket as i32));
        for t in &self.tasks {
            out.extend_from_slice(&t.roles);
        }
        out
    }
}

/// The four shells of a quartet, `(first AO, momentum)` at block
/// positions `0..4`: the bra pair's shell of `la`, its shell of `lb`, the
/// ket pair's of `lc`, its of `ld`.
pub fn quartet(tables: &PairTables, (x, y): (usize, usize), t: &Task) -> [(usize, i32); 4] {
    let (bx, by) = (&tables.classes[x], &tables.classes[y]);
    let (nx, ny) = (bx.n_pair, by.n_pair);
    let (px, py) = (&tables.pairs[x], &tables.pairs[y]);
    [
        (px[2 * nx + t.bra] as usize, bx.la),
        (px[3 * nx + t.bra] as usize, bx.lb),
        (py[2 * ny + t.ket] as usize, by.la),
        (py[3 * ny + t.ket] as usize, by.lb),
    ]
}

/// The target's two oriented pairs, `(M, N)` and `(L, S)`, as first AOs.
fn target_pairs(
    shells: &[(usize, i32); 4],
    roles: &[i32; ROLE_FIELDS],
) -> ((usize, usize), (usize, usize)) {
    let off = |r: usize| shells[roles[r] as usize].0;
    ((off(0), off(1)), (off(2), off(3)))
}

/// Whether the row block starting at AO `ao` is in `range`.
fn holds(range: &Range<usize>, ao: usize) -> bool {
    range.contains(&tri(ao))
}

/// `roles` as they are, `diag` 0.
fn kept(r: [i32; ROLE_FIELDS]) -> [i32; ROLE_FIELDS] {
    [r[0], r[1], r[2], r[3], 0]
}

/// `roles` with its two pairs exchanged, `diag` 0.
fn swapped(r: [i32; ROLE_FIELDS]) -> [i32; ROLE_FIELDS] {
    [r[2], r[3], r[0], r[1], 0]
}

/// `pass_tasks`' tasks of `term` and class pair `(x, y)` in the row batch
/// `rows`.
fn batch_tasks(
    tables: &PairTables,
    (x, y): (usize, usize),
    term: Term,
    rows: &Range<usize>,
) -> Vec<Task> {
    let (bx, by) = (&tables.classes[x], &tables.classes[y]);
    let (px, py) = (&tables.pairs[x], &tables.pairs[y]);
    let most = 4 * (px.len() / PAIR_FIELDS) * (py.len() / PAIR_FIELDS);
    let mut out = vec![0i32; (TASK_FIELDS + ROLE_FIELDS) * most];
    let n = pass_tasks(
        term,
        (bx.la, bx.lb, by.la, by.lb),
        px,
        py,
        (rows.start, rows.end),
        &mut out,
    );
    (0..n)
        .map(|t| {
            let at = TASK_FIELDS * n + ROLE_FIELDS * t;
            let mut roles = [0; ROLE_FIELDS];
            roles.copy_from_slice(&out[at..at + ROLE_FIELDS]);
            Task {
                bra: out[t] as usize,
                ket: out[n + t] as usize,
                roles,
            }
        })
        .collect()
}

/// The tasks of `term`'s pass of class pair `(x, y)` in `tile` of
/// `layout` (the module's rules).
pub fn class_pair_tasks(
    tables: &PairTables,
    (x, y): (usize, usize),
    term: Term,
    layout: Layout,
    tile: &Tile,
) -> ClassPairTasks {
    let shells = |t: &Task| quartet(tables, (x, y), t);
    let mut tasks = Vec::new();
    match layout {
        Layout::Triangle => {
            for t in batch_tasks(tables, (x, y), term, &tile.rows) {
                let (p, q) = target_pairs(&shells(&t), &t.roles);
                if holds(&tile.cols, p.0.min(q.0)) {
                    tasks.push(t);
                }
            }
        }
        Layout::Square => {
            // Direct: the larger pair's block is the row block, in the
            // tile's rows by the batch.
            for t in batch_tasks(tables, (x, y), term, &tile.rows) {
                let (p, q) = target_pairs(&shells(&t), &t.roles);
                let roles = if p >= q {
                    kept(t.roles)
                } else {
                    swapped(t.roles)
                };
                if holds(&tile.cols, p.min(q).0) {
                    tasks.push(Task { roles, ..t });
                }
            }
            // Mirror: the larger pair's block is the column block, in the
            // tile's columns by the batch.
            for t in batch_tasks(tables, (x, y), term, &tile.cols) {
                let (p, q) = target_pairs(&shells(&t), &t.roles);
                if p == q {
                    continue;
                }
                let roles = if p < q {
                    kept(t.roles)
                } else {
                    swapped(t.roles)
                };
                if holds(&tile.rows, p.min(q).0) {
                    tasks.push(Task { roles, ..t });
                }
            }
        }
    }
    ClassPairTasks { x, y, tasks }
}

/// Every class pair's tasks of `term` in `tile` of `layout`, the class
/// pairs with none left out.
pub fn tile_tasks(
    tables: &PairTables,
    term: Term,
    layout: Layout,
    tile: &Tile,
) -> Vec<ClassPairTasks> {
    tables
        .class_pairs()
        .map(|xy| class_pair_tasks(tables, xy, term, layout, tile))
        .filter(|c| !c.tasks.is_empty())
        .collect()
}

impl Task {
    /// The elements `(row, column)` of the packed `n_pp × n_pp` this task
    /// writes in `layout` on a tile, diagonal or not, each once: the host's
    /// model of the kernel's stores (the module's rules). `f` is called
    /// with each; on a diagonal tile of layout A an element off the
    /// diagonal is called with its transpose too.
    pub fn targets(
        &self,
        tables: &PairTables,
        (x, y): (usize, usize),
        layout: Layout,
        diagonal_tile: bool,
        mut f: impl FnMut(usize, usize),
    ) {
        let shells = quartet(tables, (x, y), self);
        let width = |p: usize| (2 * shells[p].1 + 1) as usize;
        let r = &self.roles;
        let diag = r[4] == 1;
        let mut e = [0usize; 4];
        for a in 0..width(0) {
            e[0] = shells[0].0 + a;
            for b in 0..width(1) {
                e[1] = shells[1].0 + b;
                for c in 0..width(2) {
                    e[2] = shells[2].0 + c;
                    for d in 0..width(3) {
                        e[3] = shells[3].0 + d;
                        let (m, n, l, s) = (
                            e[r[0] as usize],
                            e[r[1] as usize],
                            e[r[2] as usize],
                            e[r[3] as usize],
                        );
                        if m < n || l < s {
                            continue;
                        }
                        let (mn, ls) = (pidx(m, n), pidx(l, s));
                        match layout {
                            Layout::Triangle => {
                                if diag && mn < ls {
                                    continue;
                                }
                                let (row, col) = (mn.max(ls), mn.min(ls));
                                f(row, col);
                                if diagonal_tile && row != col {
                                    f(col, row);
                                }
                            }
                            Layout::Square => f(mn, ls),
                        }
                    }
                }
            }
        }
    }
}
