use crate::session_fixtures as session;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::{Column, DataFrame, VolasError};

use session::capture;
use volas_directive::{bind_frame, parse};

thread_local! {
    static REJECT_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct FaultAllocator;

unsafe impl GlobalAlloc for FaultAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if REJECT_BYTES.try_with(|size| {
            if size.get() == layout.size() && layout.size() != 0 {
                size.set(0);
                true
            } else {
                false
            }
        }).unwrap_or(false) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

static ALLOCATOR: FaultAllocator = FaultAllocator;

#[test]
fn replay_preserves_the_error_when_reserving_a_missing_tail() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // EMA has seeded, but the tail consumes no complete rows. Replay still
        // needs one output word per missing row.
        let tail = 257;
        let data = [vec![1.0; 4], vec![f64::NAN; tail]].concat();
        let frame = DataFrame::new(vec!["close".into()], vec![Column::f64(data)], None).unwrap();
        let node = parse("ema:2").unwrap();
        let checkpoint = capture(&frame, &node, 4, Default::default()).unwrap().unwrap();

        REJECT_BYTES.set(tail * size_of::<f64>());
        let result = crate::owner_cases::CarriedReplay::new(&frame, &node, &checkpoint).through(frame.height(), 0, &mut volas_core::MemoryBudget::host_default());
        assert_eq!(REJECT_BYTES.replace(0), 0, "the reservation must reach the allocator");
        assert!(matches!(result, Err(VolasError::Memory(_))), "{result:?}");
    });
}

#[test]
fn mavp_initial_state_preserves_a_failed_kernel_reservation() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // Initial capture reserves a framed checkpoint and the selected-period
        // bank. Use the current framed width to fail the checkpoint reservation.
        let rows = 37;
        let frame = DataFrame::new(
            vec!["close".into(), "periods".into()],
            vec![Column::f64(vec![10.0; rows]), Column::f64(vec![2.0; rows])],
            None,
        ).unwrap();
        let expression = "mavp:2,3,1@close,periods";
        let node = bind_frame(&parse(expression).unwrap(), &|name| frame.has_column(name)).unwrap();
        let state = capture(&frame, &node, rows, Default::default()).unwrap().expect("initial MAVP state").state.unwrap();

        REJECT_BYTES.set(state.len() * size_of::<f64>());
        let result = capture(&frame, &node, rows, Default::default());
        assert_eq!(REJECT_BYTES.replace(0), 0, "the reservation must reach the allocator");
        assert!(matches!(result, Err(VolasError::Memory(_))), "{result:?}");
    });
}
