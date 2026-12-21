//! `IndicatorCodec` entrypoints for covered MAVP advancement and prefix retention.

use crate::resume::retention::MavpHistory as History;
use super::{read_header, Covered, MavpSource};
use crate::resume::{
    invalid_state, Body, IndicatorCodec, IndicatorCursor, IndicatorState,
    ReservationArg, Result, StageSpecs, Words,
};

impl IndicatorCodec {
    fn mavp_specs(&self) -> Result<StageSpecs> {
        self.kernel
            .stage_specs()
            .filter(|specs| matches!(specs, StageSpecs::Mavp { .. }))
            .ok_or_else(invalid_state)
    }

    /// Static checkpoint retention capability of this codec.
    pub fn retention_policy(&self) -> crate::resume::RetentionPolicy {
        self.kernel.retention_policy()
    }

    /// Exclusive raw-input prefix end still required to resume a validated checkpoint,
    /// or `None` when the codec's checkpoints are self-contained.
    pub fn retained_prefix_end(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<Option<usize>> {
        match self.retention_policy() {
            crate::resume::RetentionPolicy::CoveredPrefix => self.mavp_retained_to(len, word_at).map(Some),
            crate::resume::RetentionPolicy::Fixed => Ok(None),
        }
    }

    /// First raw row still required to resume a validated covered record.
    pub fn mavp_retained_to(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<usize> {
        let words = Words {
            at: &word_at,
            start: 0,
            len,
        };
        let (_, retained_to) = Covered::inspect(self, self.mavp_specs()?, words)?;
        Ok(retained_to)
    }

    /// Validate a covered record whose caller will replay with no old operand rows.
    pub fn inspect_packed_mavp(
        &self, len: usize, word_at: impl Fn(usize) -> f64, max_prices: usize,
    ) -> Result<IndicatorCursor> {
        let words = Words { at: &word_at, start: 0, len };
        let (cursor, _, _, retained_to, kept, _) = read_header(self, words)?;
        if retained_to != cursor.next_row || kept > max_prices {
            return Err(invalid_state());
        }
        Covered::inspect(self, self.mavp_specs()?, words).map(|(cursor, _)| cursor)
    }

    /// Displaced prices still needed by dormant lanes in this activity.
    pub fn mavp_retained_prices(&self, state: &IndicatorState) -> Result<usize> {
        self.require_state(state)?;
        match &state.body {
            Body::MavpCovered(activity) => Ok(activity.prefix.len()),
            _ => Err(invalid_state()),
        }
    }

    /// Restore covered activity and verify its visible participation against the raw operands.
    pub fn restore_mavp(
        &self, words: &[f64], source: &MavpSource, res: &mut impl ReservationArg,
    ) -> Result<IndicatorState> {
        res.with_ar7_reservation("MAVP state", |res| {
            let at = |i| words[i];
            let reader = Words { at: &at, start: 0, len: words.len() };
            let (cursor, activity) = Covered::decode(self, self.mavp_specs()?, reader, Some(source), res)?;
            Ok(self.assemble(cursor, Body::MavpCovered(activity)))
        })
    }

    /// Advance a covered checkpoint from the absolute row at its cursor.
    /// The supplied raw operands must cover every previously unretained row.
    pub fn advance_mavp(
        &self,
        state: &mut IndicatorState,
        source: &MavpSource,
        res: &mut impl ReservationArg,
    ) -> Result<Option<f64>> {
        res.with_ar7_reservation("MAVP step", |res| {
            self.require_state(state)?;
            let specs = self.mavp_specs()?;
            let Body::MavpCovered(activity) = &mut state.body else {
                return Err(invalid_state());
            };
            let (cursor, value) = activity.advance(
                specs,
                state.cursor,
                source,
                self.options,
                res,
            )?;
            state.cursor = cursor;
            Ok(value)
        })
    }

    /// Preserve the prices needed to replay dormant stages before raw eviction.
    /// The cursor and the mathematical stages retain their current endpoints.
    pub fn retain_mavp_prefix(
        &self,
        state: &mut IndicatorState,
        source: &MavpSource,
        res: &mut impl ReservationArg,
    ) -> Result<()> {
        res.with_ar7_reservation("MAVP retained observations", |res| {
            self.require_state(state)?;
            let specs = self.mavp_specs()?;
            let Body::MavpCovered(activity) = &mut state.body else {
                return Err(invalid_state());
            };
            Covered::validate_visible(Some(source), state.cursor, activity.retained_to, activity.visible, self.options.nan_policy)?;
            let history = History::for_lanes(specs, self.options, activity.lanes.len());
            let retention = activity.retention(source, state.cursor, self.options.nan_policy, history, false)?;
            let replacement = Covered::prepare_growth(&activity.prefix, retention.count, res, "MAVP retained observations")?;
            activity.install_retention(source, retention, self.options.nan_policy, replacement);
            Ok(())
        })
    }
}
