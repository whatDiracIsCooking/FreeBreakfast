//! A generator's run refuses a case that breaks a callee's debug contract
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"): the generators build under `--profile fd`, release's code
//! with debug assertions on, so the planted case, a generator's body over
//! no roots, panics in its callee before its reference is written.

use std::collections::BTreeMap;

use fb_mcscf::dynamic_weights::DynamicWeights;

use crate::common::fd;

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "Pre-condition of weights violated: a root")]
fn a_case_breaking_a_callees_debug_contract_writes_no_reference() {
    let value = DynamicWeights::new(3.0).unwrap().weights(&[]);
    let taken = fd::Taken {
        h: 1e-4,
        seed: 0,
        directions: [0, 0],
    };
    let cases = BTreeMap::from([(
        "planted".to_owned(),
        fd::Case {
            value,
            difference: Vec::new(),
        },
    )]);
    fd::write("fd_generator_contracts", &taken, &cases);
}
