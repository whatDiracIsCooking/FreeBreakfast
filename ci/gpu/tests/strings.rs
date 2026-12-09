//! `fb_ci::strings::StringSet` on the host: the addressing a bijection
//! onto `[0, C(n, N))` in ascending order, the lists equal to `a†_p a_q`
//! applied operator by operator, both equal to PySCF's `cistring` on the
//! committed table, and the shapes `new` refuses. Integers throughout, so
//! every comparison is exact.

use fb_ci::strings::{Replacement, StringSet};
use fb_core::error_handling::ErrorKind;

/// Every shape `(n, N)` with n up to `most`.
fn shapes(most: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..=most).flat_map(|n| (0..=n).map(move |e| (n, e)))
}

/// `address(string(k)) == k` for every k of every shape with n up to 12,
/// and the walk over every n-bit pattern in ascending order lands each
/// string of popcount N on the next address in turn and every other
/// pattern on `None`: the addressing is the ascending order's rank, a
/// bijection onto `[0, C(n, N))`.
#[test]
fn every_string_is_addressed_by_its_rank() {
    for (n, e) in shapes(12) {
        let set = StringSet::new(n, e).unwrap();
        let count = fb_core::primitives::binomial(n as i32, e as i32) as usize;
        assert_eq!(set.count(), count, "C({n}, {e})");
        for (k, &s) in set.strings().iter().enumerate() {
            assert_eq!(set.address(s), Some(k), "n {n}, N {e}, string {s:#b}");
        }
        let mut next = 0;
        for s in 0..1_u64 << n {
            if s.count_ones() as usize == e {
                assert_eq!(set.strings()[next], s, "n {n}, N {e}: address {next}");
                assert_eq!(set.address(s), Some(next));
                next += 1;
            } else {
                assert_eq!(set.address(s), None, "n {n}, N {e}, pattern {s:#b}");
            }
        }
        assert_eq!(next, count);
        assert_eq!(set.address(1 << n), None, "a bit at n");
    }
}

/// The sign of `a_o` on `s`, or of `a†_o` on a pattern without o: the
/// orbitals occupied below o, the operators ordered ascending.
fn parity_below(s: u64, o: usize) -> i8 {
    if (s & ((1 << o) - 1)).count_ones().is_multiple_of(2) {
        1
    } else {
        -1
    }
}

/// `a†_p a_q |s⟩` applied operator by operator: `None` when either kills
/// it, else the sign and the string.
fn apply(s: u64, p: usize, q: usize) -> Option<(i8, u64)> {
    if s >> q & 1 == 0 {
        return None;
    }
    let (sign_q, mid) = (parity_below(s, q), s & !(1 << q));
    if mid >> p & 1 == 1 {
        return None;
    }
    Some((sign_q * parity_below(mid, p), mid | (1 << p)))
}

/// Each string's list against a plain loop over every `(p, q)`, through
/// [`apply`], which shares nothing with the module's sign rule: the
/// diagonal terms over q ascending, then every surviving off-diagonal
/// term over q then p ascending, entry for entry, for every shape with n
/// up to 8.
#[test]
fn the_lists_equal_the_operators_applied_one_by_one() {
    for (n, e) in shapes(8) {
        let set = StringSet::new(n, e).unwrap();
        assert_eq!(set.per_string(), e * (n - e + 1));
        for (k, &s) in set.strings().iter().enumerate() {
            let term = |p: usize, q: usize| {
                apply(s, p, q).map(|(sign, to)| Replacement {
                    target: set.address(to).unwrap() as u32,
                    sign,
                    p: p as u8,
                    q: q as u8,
                })
            };
            let mut want: Vec<Replacement> = (0..n).filter_map(|q| term(q, q)).collect();
            for q in 0..n {
                want.extend((0..n).filter(|&p| p != q).filter_map(|p| term(p, q)));
            }
            assert_eq!(set.replacements(k), want, "n {n}, N {e}, string {s:#b}");
        }
    }
}

/// The strings and lists equal PySCF's `cistring.make_strings` and
/// `gen_linkstr_index` on `tests/data/cistring.json`, written by
/// `tools/emit/fci_reference.py`, entry for entry.
#[test]
fn the_order_and_the_lists_equal_pyscfs() {
    let text = include_str!("data/cistring.json");
    let doc: serde_json::Value = serde_json::from_str(text).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let int = |v: &serde_json::Value| v.as_i64().unwrap();
    for case in cases {
        let n = int(&case["n_orbitals"]) as usize;
        let e = int(&case["n_electrons"]) as usize;
        let set = StringSet::new(n, e).unwrap();
        let strings: Vec<u64> = (case["strings"].as_array().unwrap().iter())
            .map(|v| int(v) as u64)
            .collect();
        assert_eq!(set.strings(), strings, "n {n}, N {e}");
        let links: Vec<i64> = (case["links"].as_array().unwrap().iter())
            .map(int)
            .collect();
        let ours: Vec<i64> = (0..set.count())
            .flat_map(|k| set.replacements(k))
            .flat_map(|r| {
                [
                    i64::from(r.p),
                    i64::from(r.q),
                    i64::from(r.target),
                    i64::from(r.sign),
                ]
            })
            .collect();
        assert_eq!(ours, links, "n {n}, N {e}");
    }
}

/// The edges at 64 orbitals, where the pattern fills the `u64`, and the
/// shapes `new` refuses: past 64 orbitals, more electrons than orbitals,
/// and more strings or links than an `int32_t` counts.
#[test]
fn the_edges_hold_and_the_refused_shapes_are_config_errors() {
    let full = StringSet::new(64, 64).unwrap();
    assert_eq!(full.strings(), [u64::MAX]);
    assert_eq!(full.address(u64::MAX), Some(0));
    assert_eq!(full.replacements(0).len(), 64);
    let one = StringSet::new(64, 1).unwrap();
    assert_eq!(one.count(), 64);
    assert_eq!(one.strings()[63], 1 << 63);
    assert_eq!(one.address(1 << 63), Some(63));
    let hole = StringSet::new(64, 63).unwrap();
    assert_eq!(hole.strings()[0], u64::MAX >> 1);
    assert_eq!(hole.address(u64::MAX >> 1), Some(0));
    for (n, e) in [(65, 0), (4, 5), (64, 32), (40, 20)] {
        let err = StringSet::new(n, e).unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "n {n}, N {e}");
    }
}
