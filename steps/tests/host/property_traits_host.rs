//! The property steps' spelling (`docs/derivatives.md`, "The property
//! steps", "The probe"), compiled against `fb_core_gpu::flow`'s real
//! `Step` and `Bus` and run on a bus of its own, before `fb-steps` builds
//! a property step on it.
//!
//! - **A step is a named generic struct over the method**, never a
//!   method's associated type: `Densities<M>`, `DfGradient<M>`,
//!   `Gradient<M>`.
//! - **An impl a method, each with its own `Reads`**: `Densities<M>` and
//!   `DfGradient<M>`.
//! - **A blanket impl over a hook beside a method's own impl**:
//!   `Gradient<M>` for every method with the hook, and `Gradient<Casscf>`,
//!   which has none, with its own `Reads`. Coherence admits the two
//!   because the hook is this crate's and `Casscf` does not implement it.
//! - **Two reads in a generic body**: the blanket `Gradient<M>`'s `Reads`
//!   is `(Densities<M>, DfGradient<M>)`, and `view.read` infers each one's
//!   place in the tuple for any `M`.
//! - **One slot a step, whatever the method**: each instantiation's `slot`
//!   is the bus's one, so its `Output` is one type.

use std::marker::PhantomData;
use std::sync::Arc;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Cap, Caps, Lease, Ledger};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Slot, Step, StepStreams, View, WriteScratch,
};

/// The probe's bus: a slot a step name, the property steps' shared by
/// every method.
struct Run {
    ledger: Ledger,
    locks: Locks,
    reference: Slot<f64>,
    correlation: Slot<f64>,
    densities: Slot<f64>,
    df_gradient: Slot<f64>,
    gradient: Slot<f64>,
}

impl Bus for Run {
    type Shared = ();
    fn shared(&self) -> &() {
        &()
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The methods, unit structs.
#[derive(Clone, Copy)]
struct Scf;
#[derive(Clone, Copy)]
struct Mp2;
#[derive(Clone, Copy)]
struct Casscf;

/// The blanket sum's hook: the one part of its body a method gives.
trait GradientHook: Copy + Send + Sync + 'static {
    /// What the method adds to the sum.
    const EXTRA: f64;
}

impl GradientHook for Scf {
    const EXTRA: f64 = 0.0;
}

impl GradientHook for Mp2 {
    const EXTRA: f64 = 1000.0;
}

/// A step every method reads: the reference, 1.
#[derive(Clone, Copy)]
struct Reference;
/// A step MP2's steps alone read: its correlation, 100.
#[derive(Clone, Copy)]
struct Correlation;
/// D and W of method `M`.
#[derive(Clone, Copy)]
struct Densities<M>(PhantomData<M>);
/// The fitted half of method `M`.
#[derive(Clone, Copy)]
struct DfGradient<M>(PhantomData<M>);
/// The sum of method `M`.
#[derive(Clone, Copy)]
struct Gradient<M>(PhantomData<M>);

/// A step of the probe: its name, `Output = f64`, its `Reads`, its slot
/// and a `compute` from its view; no budget, and no file to load or write.
macro_rules! step {
    ($ty:ty, $name:literal, $reads:ty, $slot:ident, |$view:ident| $value:expr) => {
        impl Step<Run> for $ty {
            const NAME: &'static str = $name;
            type Output = f64;
            type Reads = $reads;
            type Request = ();
            fn slot(bus: &Run) -> &Slot<f64> {
                &bus.$slot
            }
            fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> {
                Ok(0.0)
            }
            fn compute(
                out: &mut f64,
                $view: &View<'_, Run, Self>,
                _: &mut Held<'_>,
                _: &StepStreams,
                _: &Lease<'_>,
            ) -> Status {
                *out = $value;
                Ok(())
            }
            fn load(
                _: &mut f64,
                _: &View<'_, Run, Self>,
                _: &mut Held<'_>,
                _: &StepStreams,
                _: &Lease<'_>,
            ) -> Status {
                unreachable!("no step of the probe loads")
            }
            fn write(
                _: &f64,
                _: &View<'_, Run, Self>,
                _: &mut Held<'_>,
                _: &StepStreams,
                _: &WriteScratch<'_>,
            ) -> Status {
                Ok(())
            }
        }
    };
}

step!(Reference, "reference", (), reference, |_view| 1.0);
step!(
    Correlation,
    "correlation",
    (Reference,),
    correlation,
    |view| 100.0 * *view.read(Reference)
);

// An impl a method, each with its own `Reads`.
step!(
    Densities<Scf>,
    "densities",
    (Reference,),
    densities,
    |view| 2.0 * *view.read(Reference)
);
step!(
    Densities<Mp2>,
    "densities",
    (Reference, Correlation),
    densities,
    |view| 2.0 * *view.read(Reference) + *view.read(Correlation)
);
step!(
    Densities<Casscf>,
    "densities",
    (Reference,),
    densities,
    |view| 3.0 * *view.read(Reference)
);
step!(
    DfGradient<Scf>,
    "df_gradient",
    (Reference,),
    df_gradient,
    |view| 10.0 * *view.read(Reference)
);
step!(
    DfGradient<Mp2>,
    "df_gradient",
    (Correlation, Densities<Mp2>),
    df_gradient,
    |view| *view.read(Correlation) + 10.0 * *view.read(Densities(PhantomData::<Mp2>))
);
step!(
    DfGradient<Casscf>,
    "df_gradient",
    (Reference,),
    df_gradient,
    |view| 30.0 * *view.read(Reference)
);

// The blanket sum: two reads of its method's steps in a generic body.
impl<M: GradientHook> Step<Run> for Gradient<M>
where
    Densities<M>: Step<Run, Output = f64>,
    DfGradient<M>: Step<Run, Output = f64>,
{
    const NAME: &'static str = "gradient";
    type Output = f64;
    type Reads = (Densities<M>, DfGradient<M>);
    type Request = ();
    fn slot(bus: &Run) -> &Slot<f64> {
        &bus.gradient
    }
    fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> {
        Ok(0.0)
    }
    fn compute(
        out: &mut f64,
        view: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let densities = *view.read(Densities::<M>(PhantomData));
        let df = *view.read(DfGradient::<M>(PhantomData));
        *out = densities + df + M::EXTRA;
        Ok(())
    }
    fn load(
        _: &mut f64,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("no step of the probe loads")
    }
    fn write(
        _: &f64,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

// The CASSCF's own sum beside the blanket one, with other `Reads`.
step!(
    Gradient<Casscf>,
    "gradient",
    (Densities<Casscf>, DfGradient<Casscf>, Reference),
    gradient,
    |view| {
        *view.read(Densities(PhantomData::<Casscf>))
            + *view.read(DfGradient(PhantomData::<Casscf>))
            + 10_000.0 * *view.read(Reference)
    }
);

/// The sum of method `M`'s plan: `Gradient<M>` and every step it reads,
/// on a host-backed bus, budgeted and executed once.
fn sum<M: Copy + Send + Sync + 'static>(add: impl FnOnce(&mut Dag<Run>)) -> f64
where
    Gradient<M>: Step<Run, Output = f64>,
{
    let cap = Cap {
        written: None,
        used: 1 << 30,
        reading: None,
    };
    let caps = Caps {
        device: [cap].to_vec(),
        host: cap,
    };
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Host, [0].to_vec(), false),
        locks: Locks::new(&[]),
        reference: Slot::new(),
        correlation: Slot::new(),
        densities: Slot::new(),
        df_gradient: Slot::new(),
        gradient: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Gradient::<M>(PhantomData)).add(Reference);
    add(&mut dag);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    *plan.output(Gradient::<M>(PhantomData))
}

/// Each method's plan runs its own impls: the blanket sum over the SCF's
/// and MP2's steps, each with its hook, and the CASSCF's own sum.
#[test]
fn a_generic_sum_reads_two_property_steps_of_its_method() {
    let scf = sum::<Scf>(|dag| {
        dag.add(Densities::<Scf>(PhantomData))
            .add(DfGradient::<Scf>(PhantomData));
    });
    assert_eq!(scf, 2.0 + 10.0, "the SCF's D and fitted half");
    let mp2 = sum::<Mp2>(|dag| {
        dag.add(Correlation)
            .add(Densities::<Mp2>(PhantomData))
            .add(DfGradient::<Mp2>(PhantomData));
    });
    assert_eq!(
        mp2,
        102.0 + (100.0 + 1020.0) + 1000.0,
        "MP2's D, its fitted half over D, and its hook"
    );
    let casscf = sum::<Casscf>(|dag| {
        dag.add(Densities::<Casscf>(PhantomData))
            .add(DfGradient::<Casscf>(PhantomData));
    });
    assert_eq!(casscf, 3.0 + 30.0 + 10_000.0, "the CASSCF's own sum");
}
