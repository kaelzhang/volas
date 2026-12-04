use volas_core::{Bitmap, Column, Validity};

#[test]
#[should_panic(expected = "out of bounds")]
fn bitmap_rejects_the_first_bit_past_its_length() {
    Bitmap::all_valid(65).unwrap().get(65);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn masked_validity_rejects_an_index_that_would_repeat_the_last_word() {
    Validity::from_valid_iter(65, (0..65).map(|i| i != 0)).unwrap().is_valid(128);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn dense_nullable_column_rejects_an_out_of_bounds_validity_read() {
    Column::i64(vec![1]).is_valid(1);
}
