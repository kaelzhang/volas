//! Checked little-endian physical record reader shared by Column and Frame codecs.

use crate::{Result, VolasError};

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

    pub(crate) fn remaining(&self) -> &'a [u8] {
        self.tail
    }

    pub(crate) fn text(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.fragment()?).map_err(|_| invalid_record("invalid UTF-8"))
    }

    pub(crate) fn optional_text(&mut self) -> Result<Option<&'a str>> {
        match self.byte()? {
            0 => Ok(None),
            1 => self.text().map(Some),
            _ => Err(invalid_record("invalid optional text tag")),
        }
    }

    pub(crate) fn fragment(&mut self) -> Result<&'a [u8]> {
        let size = self.len()?;
        self.take(size)
    }

    pub(crate) fn require_items(&self, count: usize, min_bytes: usize) -> Result<()> {
        if count <= self.tail.len() / min_bytes { Ok(()) } else { Err(invalid_record("truncated item list")) }
    }
}

pub(crate) fn invalid_record(reason: &str) -> VolasError {
    VolasError::Value(format!("invalid physical record: {reason}"))
}
