//! Physical schema, label axis, and column fragments for frame continuation.

use super::{DataFrame, SharedIndex, StorageCharge};
use crate::column::record::{invalid_record, RecordReader, RecordWriter};
use crate::materialization::{AdmittedVec, AllocSink, BudgetScope, MemoryBudget};
use crate::{Column, Index, IndexKind, RangeLabels, Result, Tz};

impl DataFrame {
    pub fn encode_record(
        &self, out: &mut AdmittedVec<u8>, sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let mut writer = RecordWriter::new(out, sink)?;
        write_index(self.index(), &mut writer)?;
        writer.len(self.width())?;
        for name in self.names() {
            writer.text(name)?;
        }
        for column in self.columns() {
            column.write_record(&mut writer)?;
        }
        writer.finish()
    }

    pub fn decode_record(bytes: &[u8], budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let mut reader = RecordReader::new(bytes);
        let index = read_index(&mut reader, &mut scope)?;
        let width = reader.len()?;
        reader.require_items(width, 17)?; // A name length and a column tag/length.
        let mut names_reader = reader;
        for _ in 0..width {
            reader.text()?;
        }
        let names = Self::fund_names(width,
            (0..width).map(move |_| names_reader.text().expect("checked record name")), &mut scope,
        )?;
        Self::validate_schema_names(names.values.iter().map(String::as_str), |_| Ok(()), scope.budget_mut())?;
        let mut columns = {
            let mut sink = scope.sink("record frame columns");
            sink.vec(width)?
        };
        for _ in 0..width {
            let column = Column::read_record(&mut reader, &mut scope)?;
            if column.len() != index.len() {
                return Err(invalid_record("column length does not match the index"));
            }
            columns.push_reserved(column);
        }
        reader.finish()?;
        let (columns, columns_owner) = columns.into_parts();
        let height = index.len();
        let index = SharedIndex::try_new_in_budget(index, scope.budget_mut())?;
        let mut frame = Self::assemble_schema(names, columns, index, height, &mut scope)?;
        frame.columns_charge = StorageCharge::owned(columns_owner);
        frame.admit_storage_in(&mut scope)?;
        frame.serving_leases = scope.commit_leased()?;
        Ok(frame)
    }
}

fn write_index(index: &Index, writer: &mut RecordWriter<'_, '_, '_>) -> Result<()> {
    writer.optional_text(index.name())?;
    writer.len(index.len())?;
    match index.kind() {
        IndexKind::Range { start, .. } => {
            writer.byte(0)?;
            writer.bytes(&start.to_le_bytes())?;
        }
        IndexKind::IntRange(labels) => {
            let (first, step, _) = labels.parts();
            writer.byte(1)?;
            writer.bytes(&first.to_le_bytes())?;
            writer.bytes(&step.to_le_bytes())?;
        }
        IndexKind::Int64(labels) => {
            writer.byte(2)?;
            for &value in labels.iter() { writer.bytes(&value.to_le_bytes())?; }
        }
        IndexKind::Str(labels) => {
            writer.byte(3)?;
            for value in labels.iter() { writer.text(value)?; }
        }
        IndexKind::Datetime(labels, tz) => {
            writer.byte(4)?;
            write_tz(tz, writer)?;
            for &value in labels.iter() { writer.bytes(&value.to_le_bytes())?; }
        }
    }
    Ok(())
}

fn read_index(reader: &mut RecordReader<'_>, scope: &mut BudgetScope<'_>) -> Result<Index> {
    let name = reader.optional_text()?;
    let rows = reader.len()?;
    crate::bounds::admit_rows(rows)?;
    let kind = match reader.byte()? {
        0 => IndexKind::Range { start: i64::from_le_bytes(reader.word()?), len: rows },
        1 => {
            let first = i64::from_le_bytes(reader.word()?);
            let step = i64::from_le_bytes(reader.word()?);
            IndexKind::IntRange(RangeLabels::checked(first, step, rows)?)
        }
        2 => IndexKind::Int64(reader.words(rows, scope, |bytes| Ok(i64::from_le_bytes(bytes)))?),
        3 => IndexKind::Str(reader.strings(rows, scope)?),
        4 => {
            let tz = read_tz(reader, scope)?;
            IndexKind::Datetime(reader.words(rows, scope, |bytes| Ok(i64::from_le_bytes(bytes)))?, tz)
        }
        _ => return Err(invalid_record("unknown index kind")),
    };
    let name = match name {
        Some(text) => {
            let mut sink = scope.sink("record index name");
            let mut s = sink.string(text.len())?;
            s.try_push_str(text, &mut sink)?;
            Some(s.into_parts().0)
        }
        None => None,
    };
    Index::new_in_budget(name, kind, scope.budget_mut())
}

fn write_tz(tz: &Tz, writer: &mut RecordWriter<'_, '_, '_>) -> Result<()> {
    match tz {
        Tz::Naive => writer.byte(0),
        Tz::Utc => writer.byte(1),
        Tz::Offset(seconds) => {
            writer.byte(2)?;
            writer.bytes(&seconds.to_le_bytes())
        }
        Tz::Named(rules) => {
            writer.byte(3)?;
            writer.text(rules.key())?;
            writer.text(rules.source())?;
            writer.optional_text(rules.version())?;
            writer.len(rules.bytes().len())?;
            writer.bytes(rules.bytes())
        }
    }
}

fn read_tz(reader: &mut RecordReader<'_>, scope: &mut BudgetScope<'_>) -> Result<Tz> {
    match reader.byte()? {
        0 => Ok(Tz::Naive),
        1 => Ok(Tz::Utc),
        2 => {
            let offset = i32::from_le_bytes(reader.word()?);
            if offset.unsigned_abs() > crate::tz::MAX_ABS_OFFSET_SECS as u32 {
                return Err(invalid_record("invalid timezone offset"));
            }
            Ok(Tz::Offset(offset))
        }
        3 => {
            let key = reader.text()?;
            let source = reader.text()?;
            let release = reader.optional_text()?;
            let bytes = reader.fragment()?;
            Tz::from_record_rules(key, bytes, source, release, scope)
        }
        _ => Err(invalid_record("unknown timezone kind")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_timezone_record_preserves_the_immutable_rules_and_provenance() {
        let bytes = crate::tz::tests_tzif::fixture(0, &[], &[(3600, false, 0)], b"ONE\0", "");
        let zone = Tz::from_tzif("Test/Record", bytes, "fixture".into(), Some("2026b".into())).unwrap();
        let index = Index::new(Some("time".into()), IndexKind::Datetime(vec![0, 1].into(), zone.clone())).unwrap();
        let frame = DataFrame::new(vec!["flag".into()], vec![Column::bool(vec![true, false])], Some(index)).unwrap();
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let record = {
            let mut sink = scope.sink("timezone record");
            let mut record = sink.vec(0).unwrap();
            frame.encode_record(&mut record, &mut sink).unwrap();
            record
        };
        let recovered = DataFrame::decode_record(record.as_slice(), &mut MemoryBudget::tracked()).unwrap();

        assert!(recovered.equals(&frame));
        assert_eq!(recovered.index().name(), Some("time"));
        assert_eq!(recovered.index().tz().offset_secs_at(0), 3600);
        let Tz::Named(actual) = recovered.index().tz() else { panic!("named timezone") };
        let Tz::Named(expected) = zone else { panic!("named timezone fixture") };
        assert_eq!(actual.bytes(), expected.bytes());
        assert_eq!(actual.source(), "fixture");
        assert_eq!(actual.version(), Some("2026b"));
    }
}
