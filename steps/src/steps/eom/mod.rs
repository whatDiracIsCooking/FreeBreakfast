//! The `eom` step's pieces (`docs/eom_ccsd.md`, "Steps"): the right
//! sigma's turn over every GPU (`right.rs`), which the step's Davidson
//! applies. The step itself, its table, its files and its solve are to
//! come (#3546); until then the turn is reached by its tests alone.

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the eom step (#3546) applies the turn; until it lands, its tests alone do"
    )
)]
pub(crate) mod right;
