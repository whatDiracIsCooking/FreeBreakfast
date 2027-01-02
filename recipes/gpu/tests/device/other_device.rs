//! A launch wrapper outside `core/` refuses an operand on another device
//! than its stream's (`docs/gpu_layer.md`, "The safe wrapper"), on GPU 0
//! (tier 4): the operand's memory is GPU 0's and only says otherwise, so
//! one card runs it.

use std::panic::{AssertUnwindSafe, catch_unwind};

use common::{device, gpu0, host, ledger};
use contracts::contract_trait;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{DevicePtr, DeviceSlice, DeviceSliceMut};
use fb_recipes::axpby;

use crate::common;

/// A buffer of device 0 that says it is on device 1.
struct Away(DeviceBuf<f64>);

// SAFETY: the buffer's own memory and length; the device it says is wrong,
// which only makes a call refuse it.
unsafe impl DeviceSlice<f64> for Away {
    fn as_ptr(&self) -> DevicePtr<f64> {
        DevicePtr::new(std::ptr::without_provenance(self.0.as_ptr().addr()), self)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn physical(&self) -> Option<i32> {
        Some(1)
    }
}

// SAFETY: as above, and `&mut self` is the one user.
#[contract_trait]
unsafe impl DeviceSliceMut<f64> for Away {
    fn as_mut_ptr(&mut self) -> DevicePtr<f64> {
        self.as_ptr()
    }
}

/// `call` refuses for the operand's device.
fn refused(call: impl FnOnce() -> Status) {
    let payload = catch_unwind(AssertUnwindSafe(call)).expect_err("the launch is refused");
    let message = payload.downcast_ref::<String>().expect("a message");
    assert!(
        message.contains("on violated: the operand is on the stream's device"),
        "{message}"
    );
}

/// `axpby` refuses a read end and a write end on another device, each
/// before anything is enqueued, so both still hold what they held, and
/// passes empty ones wherever they say they are.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_launch_refuses_an_operand_on_another_device_and_passes_an_empty_one() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let on = held.stream();
    let values = [1.0, 2.0, 3.0];
    let mut here = device(&budget, on, &values);
    let mut away = Away(device(&budget, on, &values));

    refused(|| axpby(&held, 1.0, &away, 1.0, &mut here));
    refused(|| axpby(&held, 1.0, &here, 1.0, &mut away));
    for of in [&here, &away.0] {
        assert_eq!(host(&budget, on, of, values.len()), values);
    }

    let [x, mut y] = [(); 2].map(|()| Away(device(&budget, on, &[])));
    axpby(&held, 1.0, &x, 1.0, &mut y).unwrap();
}
