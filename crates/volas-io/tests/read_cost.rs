//! CSV token storage grows by column capacity, never by one allocation per cell.
#[path = "support/allocation.rs"]
mod allocation;
mod support;

use support::{ar7_tracked_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed};
use volas_io::{read_csv_path_in, CsvReadSelection, ReadCsvOptions};

#[test]
fn csv_allocations_do_not_scale_with_cells() {
    let path = std::env::temp_dir().join(format!("volas_csv_cost_{}.csv", std::process::id()));
    let data = "1.25,2,hello\n".repeat(30_000);
    std::fs::write(&path, format!("a,b,c\n{data}")).unwrap();
    let mut budget = ar7_tracked_budget();
    let (df, calls, _) = allocation::measure(|| {
        read_csv_path_in(
            &path,
            &ReadCsvOptions::default(),
            CsvReadSelection {
                dates: &[],
                index: None,
            },
            &mut budget,
        )
        .unwrap()
    });
    std::fs::remove_file(path).unwrap();
    assert_eq!((df.height(), df.width()), (30_000, 3));
    assert!(calls < 1000, "{calls} allocations for 90k cells");
    assert_ar7_cap_bounded(&budget);
    let retained = budget.report().reserved_bytes;
    assert!(retained > 0);
    drop(df);
    assert_ar7_reclaimed(&budget, retained);
}
