//! Checked little-endian physical records shared by Column and Frame.

use super::{Column, ColumnValues, DType};
use crate::materialization::{AdmittedVec, AllocSink, BudgetScope, MemoryBudget};
use crate::{Buffer, Element, Result, StrBuffer, Validity, VolasError};

impl Column {
    pub fn encode_record(
        &self, out: &mut AdmittedVec<u8>, sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let mut record = RecordWriter::new(out, sink)?;
        self.write_record(&mut record)?;
        record.finish()
    }

    pub fn decode_record(bytes: &[u8], budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let mut reader = RecordReader::new(bytes);
        let column = Self::read_record(&mut reader, &mut scope)?;
        reader.finish()?;
        scope.commit();
        Ok(column)
    }

    pub(crate) fn write_record(&self, out: &mut RecordWriter<'_, '_, '_>) -> Result<()> {
        out.byte(match self.dtype() {
            DType::F64 => 0,
            DType::F32 => 1,
            DType::I64 => 2,
            DType::I32 => 3,
            DType::Bool => 4,
            DType::Datetime => 5,
            DType::Utf8 => 6,
        })?;
        out.len(self.len())?;
        for row in 0..self.len() {
            out.byte(u8::from(self.is_valid_in_bounds(row)))?;
        }
        match &self.data {
            ColumnValues::F64(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let bits = if self.is_valid(row) { value.to_bits() } else { 0 };
                    out.bytes(&bits.to_le_bytes())?;
                }
            }
            ColumnValues::F32(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let bits = if self.is_valid(row) { value.to_bits() } else { 0 };
                    out.bytes(&bits.to_le_bytes())?;
                }
            }
            ColumnValues::I64(values) | ColumnValues::Datetime(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let v = if self.is_valid(row) { value } else { 0 };
                    out.bytes(&v.to_le_bytes())?;
                }
            }
            ColumnValues::I32(values) => {
                for (row, &value) in values.iter().enumerate() {
                    let v = if self.is_valid(row) { value } else { 0 };
                    out.bytes(&v.to_le_bytes())?;
                }
            }
            ColumnValues::Bool(values) => {
                for (row, &value) in values.iter().enumerate() {
                    out.byte(u8::from(self.is_valid(row) && value))?;
                }
            }
            ColumnValues::Str(values) => {
                for (row, value) in values.iter().enumerate() {
                    out.text(if self.is_valid(row) { value } else { "" })?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn read_record(reader: &mut RecordReader<'_>, scope: &mut BudgetScope<'_>) -> Result<Self> {
        let tag = reader.byte()?;
        let rows = reader.len()?;
        crate::bounds::admit_rows(rows)?;
        let flags = reader.take(rows)?;
        if flags.iter().any(|&flag| flag > 1) {
            return Err(invalid_record("invalid validity flag"));
        }
        let data = match tag {
            0 => ColumnValues::F64(reader.words(rows, scope, |bytes| Ok(f64::from_bits(u64::from_le_bytes(bytes))))?),
            1 => ColumnValues::F32(reader.words(rows, scope, |bytes| Ok(f32::from_bits(u32::from_le_bytes(bytes))))?),
            2 => ColumnValues::I64(reader.words(rows, scope, |bytes| Ok(i64::from_le_bytes(bytes)))?),
            3 => ColumnValues::I32(reader.words(rows, scope, |bytes| Ok(i32::from_le_bytes(bytes)))?),
            4 => ColumnValues::Bool(reader.words(rows, scope, |[byte]| match byte {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(invalid_record("invalid boolean value")),
            })?),
            5 => ColumnValues::Datetime(reader.words(rows, scope, |bytes| Ok(i64::from_le_bytes(bytes)))?),
            6 => ColumnValues::Str(reader.strings(rows, scope)?),
            _ => return Err(invalid_record("unknown column dtype")),
        };
        let validity = Validity::from_record_flags(flags, scope)?;
        Column { data, validity }.checked_layout()
    }
}

pub(crate) struct RecordWriter<'a, 's, 'b> {
    out: &'a mut AdmittedVec<u8>,
    sink: &'a mut AllocSink<'s, 'b>,
    record: AdmittedVec<u8>,
}

impl<'a, 's, 'b> RecordWriter<'a, 's, 'b> {
    pub(crate) fn new(out: &'a mut AdmittedVec<u8>, sink: &'a mut AllocSink<'s, 'b>) -> Result<Self> {
        let record = sink.vec(0)?;
        Ok(Self { out, sink, record })
    }

    pub(crate) fn finish(self) -> Result<()> {
        self.out.try_extend_from_slice(self.record.as_slice(), self.sink)
    }

    pub(crate) fn byte(&mut self, byte: u8) -> Result<()> {
        self.record.try_push(byte, self.sink)
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.record.try_extend_from_slice(bytes, self.sink)
    }

    pub(crate) fn len(&mut self, len: usize) -> Result<()> {
        let len = u64::try_from(len).map_err(|_| crate::materialization::capacity_overflow("record length"))?;
        self.bytes(&len.to_le_bytes())
    }

    pub(crate) fn text(&mut self, value: &str) -> Result<()> {
        self.len(value.len())?;
        self.bytes(value.as_bytes())
    }

    pub(crate) fn optional_text(&mut self, value: Option<&str>) -> Result<()> {
        self.byte(u8::from(value.is_some()))?;
        if let Some(value) = value {
            self.text(value)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RecordReader<'a> {
    tail: &'a [u8],
}

impl<'a> RecordReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { tail: bytes }
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.tail.is_empty() { Ok(()) } else { Err(invalid_record("trailing bytes")) }
    }

    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (bytes, tail) = self.tail.split_at_checked(len).ok_or_else(|| invalid_record("truncated record"))?;
        self.tail = tail;
        Ok(bytes)
    }

    pub(crate) fn byte(&mut self) -> Result<u8> {
        Ok(self.word::<1>()?[0])
    }

    pub(crate) fn word<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("checked word length"))
    }

    pub(crate) fn len(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.word()?)).map_err(|_| invalid_record("length out of range"))
    }

    pub(crate) fn text(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.fragment()?).map_err(|_| invalid_record("invalid UTF-8"))
    }

    pub(crate) fn fragment(&mut self) -> Result<&'a [u8]> {
        let size = self.len()?;
        self.take(size)
    }

    pub(crate) fn optional_text(&mut self) -> Result<Option<&'a str>> {
        match self.byte()? {
            0 => Ok(None),
            1 => self.text().map(Some),
            _ => Err(invalid_record("invalid optional text tag")),
        }
    }

    pub(crate) fn require_items(&self, count: usize, min_bytes: usize) -> Result<()> {
        if count <= self.tail.len() / min_bytes { Ok(()) } else { Err(invalid_record("truncated item list")) }
    }

    pub(crate) fn words<T: Element, const N: usize>(
        &mut self, rows: usize, scope: &mut BudgetScope<'_>,
        decode: impl Fn([u8; N]) -> Result<T>,
    ) -> Result<Buffer<T>> {
        self.require_items(rows, N)?;
        let bytes = self.take(rows * N)?;
        let mut sink = scope.sink("record values");
        let mut values = sink.vec(rows)?;
        for word in bytes.chunks_exact(N) {
            values.try_push(decode(word.try_into().expect("checked word length"))?, &mut sink)?;
        }
        let buf = sink.buffer(values)?;
        drop(sink);
        Ok(buf)
    }

    pub(crate) fn strings(&mut self, rows: usize, scope: &mut BudgetScope<'_>) -> Result<StrBuffer> {
        self.require_items(rows, 8)?;
        let mut scan = *self;
        let mut bytes = 0;
        for _ in 0..rows {
            bytes += scan.text()?.len(); // Disjoint slices of the same record.
        }
        let mut sink = scope.sink("record strings");
        let out = StrBuffer::build_in(rows, bytes, (0..rows).map(|_| self.text()), &mut sink)?;
        drop(sink);
        Ok(out)
    }
}

pub(crate) fn invalid_record(reason: &str) -> VolasError {
    VolasError::Value(format!("invalid physical record: {reason}"))
}
