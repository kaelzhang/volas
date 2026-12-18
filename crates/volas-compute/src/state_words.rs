//! Fixed-width state word encoders, decoders, and bounded writers.

use volas_core::{materialization::capacity_overflow, Result, VolasError};

pub(crate) fn validate_checkpoint_layout<T>(capacity: usize) -> Result<()> {
    std::alloc::Layout::array::<T>(capacity)
        .map(|_| ())
        .map_err(|_| capacity_overflow("checkpoint storage"))
}

/// An append cursor into a fixed-capacity, admitted word range.
pub(crate) struct StateWordWriter<'a> {
    target: &'a mut Vec<f64>,
    start: usize,
    limit: usize,
    overrun: bool,
}

impl<'a> StateWordWriter<'a> {
    /// Use an already reserved tail of a vector without exposing its capacity
    /// or earlier words to the encoder.
    pub fn new(target: &'a mut Vec<f64>, width: usize) -> Result<Self> {
        validate_checkpoint_layout::<f64>(width)?;
        let start = target.len();
        if width > target.capacity() - start {
            return Err(Self::over_limit());
        }
        Ok(Self { target, start, limit: width, overrun: false })
    }

    pub fn len(&self) -> usize { self.target.len() - self.start }

    #[cold]
    fn over_limit() -> VolasError {
        VolasError::Value("checkpoint words exceed their admitted range".into())
    }

    #[cfg(test)]
    fn check(&mut self, added: usize) -> Result<()> {
        if added > self.limit - self.len() {
            self.overrun = true;
            return Err(Self::over_limit());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn push(&mut self, word: f64) -> Result<()> {
        self.check(1)?;
        self.target.push(word);
        Ok(())
    }

    #[cfg(test)]
    pub fn extend_from_slice(&mut self, words: &[f64]) -> Result<()> {
        self.check(words.len())?;
        self.target.extend_from_slice(words);
        Ok(())
    }

    pub(crate) fn fixed_slice(&mut self) -> &mut [f64] {
        self.target.resize(self.start + self.limit, 0.0);
        &mut self.target[self.start..]
    }

    pub(crate) fn write(
        words: &mut Vec<f64>, width: usize, write: impl FnOnce(&mut StateWordWriter<'_>) -> Result<bool>,
    ) -> Result<Option<usize>> {
        let start = words.len();
        let mut writer = StateWordWriter::new(words, width)?;
        let result = write(&mut writer).and_then(|written| {
            if written && writer.overrun { Err(StateWordWriter::over_limit()) } else { Ok(written) }
        });
        if !matches!(result, Ok(true)) {
            words.truncate(start);
        }
        result.map(|written| written.then_some(words.len()))
    }
}

pub(crate) fn zero(words: &[f64]) -> bool {
    words.iter().copied().all(volas_numeric::state_words::is_zero)
}

pub(crate) fn write_integer(value: usize, words: &mut [f64]) {
    words.copy_from_slice(&volas_numeric::state_words::encode_u64(value as u64));
}

pub(crate) fn read_u32(word: f64) -> Option<u32> {
    volas_numeric::state_words::decode_unsigned(word).and_then(|value| u32::try_from(value).ok())
}

pub(crate) fn read_integer(words: &[f64]) -> Option<usize> {
    usize::try_from(volas_numeric::state_words::decode_u64(words.try_into().ok()?)?).ok()
}

pub(crate) fn write_optional_row(row: Option<usize>, words: &mut [f64]) {
    words[0] = if row.is_some() { 1.0 } else { 0.0 };
    write_integer(row.unwrap_or(0), &mut words[1..]);
}

pub(crate) fn read_optional_row(words: &[f64]) -> Option<Option<usize>> {
    let row = read_integer(&words[1..])?;
    match read_u32(words[0])? {
        0 if row == 0 => Some(None),
        1 => Some(Some(row)),
        _ => None,
    }
}

/// A fixed-width, indexable view over the sole checkpoint representation.
#[derive(Clone, Copy)]
pub(crate) struct Words<'a> {
    pub(crate) at: &'a dyn Fn(usize) -> f64,
    pub(crate) start: usize,
    pub(crate) len: usize,
}

impl Words<'_> {
    pub(crate) fn get(self, at: usize) -> f64 {
        (self.at)(self.start + at)
    }

    pub(crate) fn sub(self, start: usize, len: usize) -> Self {
        debug_assert!(start <= self.len && len <= self.len - start);
        Self {
            start: self.start + start,
            len,
            ..self
        }
    }

    pub(crate) fn array<const N: usize>(self, start: usize) -> [f64; N] {
        std::array::from_fn(|i| self.get(start + i))
    }

    pub(crate) fn is_zero(self) -> bool {
        (0..self.len).all(|i| volas_numeric::state_words::is_zero(self.get(i)))
    }

    pub(crate) fn copy(self, out: &mut [f64]) {
        for (i, word) in out.iter_mut().enumerate() {
            *word = self.get(i);
        }
    }
}
