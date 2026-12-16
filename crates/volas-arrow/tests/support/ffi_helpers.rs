#![allow(dead_code)]

use std::ffi::c_void;

use arrow_array::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{make_array, ArrayRef};
use volas_arrow::{
    column_to_c_data, frame_from_c_stream, take_c_stream, ArrowInput, ImportOptions,
};
use volas_core::{Column, Result};

pub unsafe fn column_from_c_capsules_with(
    array: *mut c_void,
    schema: *const c_void,
    options: ImportOptions,
) -> Result<Column> {
    ArrowInput::from_c_capsules(array, schema)?.into_column(options)
}

pub unsafe fn frame_from_c_stream_with(
    stream: *mut c_void,
    options: ImportOptions,
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    frame_from_c_stream(take_c_stream(stream)?, options)
}

pub fn column_from_arrow_with(src: &ArrayRef, options: ImportOptions) -> Result<Column> {
    let (mut array, schema) = to_ffi(&src.to_data()).unwrap();
    unsafe {
        ArrowInput::from_c_capsules(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
        )
    }?
    .into_column(options)
}

pub fn column_from_arrow(src: &ArrayRef) -> Result<Column> {
    column_from_arrow_with(src, ImportOptions::default())
}

pub fn column_to_arrow(col: &Column) -> Result<ArrayRef> {
    let (array, schema) = column_to_c_data(col)?;
    Ok(make_array(unsafe { from_ffi(array, &schema) }.unwrap()))
}


// Match the C-represented descriptor's largest variant using its constituent
// layouts. The test supplies the batch-directory capacity independently.
pub fn stream_directory_bytes(batch_capacity: usize, batches: usize, width: usize) -> usize {
    #[repr(C)]
    struct UnalignedColumn {
        data: arrow_data::ArrayData,
        alignment_bytes: u128,
    }
    #[repr(C)]
    struct ColumnEntry {
        tag: std::ffi::c_int,
        payload: UnalignedColumn,
    }

    batch_capacity * size_of::<Vec<ColumnEntry>>() + batches * width * size_of::<ColumnEntry>()
}

pub fn stream_schema_bytes(names: &[&str], keep_names: bool, type_bytes: usize) -> usize {
    use arrow_schema::{Field, FieldRef};
    use volas_core::{FloatNaNMode, ValidityBuilder};

    let word = size_of::<usize>();
    let name_bytes: usize = names.iter().map(|name| name.len()).sum();
    let fields = 2 * word + names.len() * (size_of::<Field>() + 2 * word + size_of::<FieldRef>());
    let returned_names = if keep_names {
        names.len() * size_of::<String>() + name_bytes
    } else {
        0
    };
    let writer = (2 * size_of::<Vec<u64>>() + word + size_of::<Option<ValidityBuilder>>()
        + size_of::<FloatNaNMode>()).next_multiple_of(word);
    let build = word + size_of::<Column>().max(writer);
    fields + name_bytes + returned_names + type_bytes + names.len() * (build + size_of::<Column>())
}
