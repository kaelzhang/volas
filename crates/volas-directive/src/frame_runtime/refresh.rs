use super::*;

impl CacheRefresh<'_> {
    pub(super) fn refresh(&mut self, only: Option<&str>, published: &mut bool) -> Result<()> {
        let height = self.inner.height();
        for stale in self.inner.shared_stale_computed_columns(only) {
            let node = &stale.directive;
            let Some(options) = self.inner.computed_options(&stale.name) else {
                return Err(VolasError::Value("computed directive has no options".into()));
            };
            let cold = stale.first_present.is_none();
            let window = self.window;
            let observe = self.observe;
            let name = &stale.name;
            let stale_cursor = Stale::of(&stale);
            let mut col_published = false;
            let result = self.budget.transient(|budget| {
                let mut step = CacheRefresh { inner: self.inner, window, observe, budget };
                let res = match step.refresh_column(name, node, stale_cursor, height, cold, options) {
                    Ok(()) => {
                        col_published = true;
                        Ok(())
                    }
                    Err(error @ VolasError::Memory(_)) => Err(error),
                    Err(error) if cold => {
                        step.refresh_cold(name, node, height, error, &mut col_published, options)
                    }
                    Err(error) => Err(error),
                };
                if observe && col_published { Ok(()) } else { res }
            });
            if col_published {
                *published = true;
            }
            result?;
        }
        Ok(())
    }

    /// A cold column's refresh failed at some row. Its outputs before that row depend
    /// only on rows before it: when observing, publish that prefix. Then restart a
    /// finite window at the retained rows, which a failing input no longer reaches.
    #[cold]
    #[inline(never)]
    fn refresh_cold(
        &mut self, name: &std::sync::Arc<str>, node: &Ast, height: usize, error: VolasError, published: &mut bool, options: IndicatorOptions,
    ) -> Result<()> {
        if self.observe
            && options.nan_policy != volas_core::NanPolicy::Raise
            && self.publish_valid_prefix(name, height)?
        {
            *published = true;
        }
        let stale = self.inner.shared_stale_computed_columns(Some(name)).next().expect("a failed column stays stale");
        let stale = Stale::of(&stale);
        if !error_allows_retained_restart(&error)
            || !self.retained_window_is_exact(name, node, stale, options)?
        {
            return Err(error);
        }
        let window = self.window.expect("a retained restart has a window");
        self.refresh_retained_window(name, node, stale.vr, window.retained_start, height, options)?;
        *published = true;
        Ok(())
    }

    /// Publish the longest prefix of the stale range that refreshes, found by
    /// refreshing staged prefixes of the frame: probes of 1, 2, 4, … rows from the
    /// cursor, then a bisection of the last span. A column failing at its cursor costs
    /// one probe of one row, however many rows the frame holds. Report whether one was
    /// published.
    fn publish_valid_prefix(&mut self, name: &str, height: usize) -> Result<bool> {
        let vr = self.inner.shared_stale_computed_columns(Some(name)).next().expect("a failed column stays stale").valid_rows;
        // `done` refreshes (or is the cursor), `failed` does not: the whole range failed.
        let (mut done, mut failed, mut best) = (vr, height, None);
        let mut step = 1;
        let mut probing = true;
        while failed - done > 1 {
            let end = if probing { (done + step).min(failed - 1) } else { done + (failed - done) / 2 };
            match self.refresh_prefix(name, end)? {
                Some(staged) => {
                    (done, best) = (end, Some(staged));
                    step = step.saturating_mul(2);
                }
                None => {
                    failed = end;
                    probing = false;
                }
            }
        }
        let Some(staged) = best else { return Ok(false) };
        if staged.computed_binding_key(name) != self.inner.computed_binding_key(name) {
            return Ok(false);
        }
        let (tail, states) = staged.computed_tail_in(name, vr, self.budget)?;
        let states = publication_endpoints(states, done);
        let node = staged.computed_directive(name)
            .ok_or_else(position_error)?;
        let since = staged.computed_since(name).ok_or_else(position_error)?;
        let options = staged.computed_options(name).ok_or_else(position_error)?;
        let ws = self.budget.workspace("valid prefix publication");
        let source_binding = publication_binding(
            Frame::live(&staged, &ws).with_proof(self.inner).with_options(options), node, since, done, vr,
        )?;
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: vr, tail: &tail, continues: false, states: CacheStates::Endpoints(states), anchors: Vec::new(), pending: None, source_binding,
        }, self.budget)?;
        Ok(true)
    }

    /// Rows `[0, end)` staged and refreshed exactly, or `None` when that refresh fails.
    fn refresh_prefix(&mut self, name: &str, end: usize) -> Result<Option<LiveFrame>> {
        #[cfg(test)]
        STAGED_PREFIXES.with(|count| count.set(count.get() + 1));
        let mut staged = self.inner.stage_prefix_in(name, end, self.budget)?;
        let mut runtime = CacheRefresh { inner: &mut staged, window: self.window, observe: false, budget: self.budget };
        let stale = runtime.inner.shared_stale_computed_columns(Some(name)).next().expect("a staged prefix is stale");
        let node = &stale.directive;
        let options = runtime.inner.computed_options(name).ok_or_else(position_error)?;
        match runtime.refresh_column(name, node, Stale::of(&stale), end, true, options) {
            Ok(()) => Ok(Some(staged)),
            Err(error @ VolasError::Memory(_)) => Err(error),
            Err(_) => Ok(None),
        }
    }

    /// Delegate retained-window restart checks to the single owner
    /// [`retained_window_is_exact`].
    fn retained_window_is_exact(
        &mut self,
        _name: &str,
        node: &Ast,
        Stale { reach, vr, since, .. }: Stale,
        options: IndicatorOptions,
    ) -> Result<bool> {
        let Some(window) = self.window else {
            return Ok(false);
        };
        let resident = self.inner.uncovered_resident_in(self.budget)?;
        retained_window_is_exact(
            self.inner,
            node,
            reach,
            (vr, since),
            (window.retained_start, window.visible_start),
            resident,
            options,
            self.budget,
        )
    }

    /// Refresh one cached column whose rows `[vr, height)` are stale, continuing its
    /// bound directive `node` over the live frame. Unless `exact`, a finite window whose
    /// cursor lags the retained rows restarts there.
    fn refresh_column(
        &mut self,
        name: &str,
        node: &Ast,
        mut stale: Stale,
        height: usize,
        exact: bool,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, state_ready: mut has_state, .. } = stale;
        let origin = self.inner.origin();
        // Appends admit values against the existing input dtypes.
        let schema_changed = self.inner.is_stale_by_write() && self.inner.computed_binding_key(name)
            != Some(history::key_for(self.inner, node)?.as_ref());
        if !reach.history.recursive() && schema_changed {
            // The protected prefix survived the schema change. Recompute the stale
            // suffix from exact raw context before publishing any new endpoints.
            stale.rebind_window = true;
            return self.recompute_stale(name, node, stale, height, options);
        }
        if reach.history.recursive() && schema_changed {
            if since < origin {
                if self.inner.computed_checkpoint(name).is_some() {
                    let pending = self.pending_boundary(reach, 0);
                    return replay_column_in(
                        self.inner,
                        self.window,
                        name,
                        node,
                        (vr, height, since),
                        pending,
                        options,
                        self.budget,
                    );
                }
            } else {
                return self.recompute_stale(name, node, stale, height, options);
            }
        }
        if !exact && self.retained_window_is_exact(name, node, stale, options)? {
            let window = self.window.expect("a retained restart has a window");
            return self.refresh_retained_window(name, node, vr, window.retained_start, height, options);
        }
        let carried = crate::exec_resume::recurrence::directive_carries_continuation(node);
        let can_resume = (warm || carried) && vr >= node.resume_inputs();
        let recovered = if can_resume
            && !schema_changed
            && !has_state
            && vr > 0
            && carried
            && (reach.history.recursive() || self.window.is_none())
        {
            crate::replay::stage_states_at_in(self.inner, name, vr, self.budget)?
        } else {
            None
        };
        has_state = !schema_changed && (has_state || recovered.is_some());
        // A retained lead can recover the missing boundary and its periodic anchors in
        // the same replay that seals the next interior compaction point.
        if !has_state && vr == 0 && since < origin && self.inner.lead_rows() > 0
            && self.inner.computed_checkpoint(name).is_none()
        {
            if let Some(pending) = self.pending_row(name, reach, vr) {
                return replay_column_in(
                    self.inner, self.window, name, node, (vr, height, since), Some(pending), options, self.budget,
                );
            }
        }
        let lead = self.inner.lead_rows();
        let led = if since < origin && lead > 0 {
            let needed = if has_state && reach.history.recursive() { reach.resume } else { reach.lead() };
            let rows = if crate::exec_resume::uses_covered_prefix(node) {
                lead.min(origin - since)
            } else if !has_state && since + lead >= origin {
                origin - since
            } else {
                needed.saturating_sub(vr).min(origin - since)
            };
            (rows > 0).then(|| refresh_lead(self.inner, rows, self.budget)).transpose()?
        } else {
            None
        };
        let offset = led.as_ref().map_or(0, |df| df.height() - height);
        let pending = if led.is_none() { self.pending_row(name, reach, vr) } else { None };
        if vr >= height {
            return Ok(());
        }
        let resume_eligible = (warm || carried) && vr + offset >= node.resume_inputs();
        if has_state && resume_eligible
            && self.try_resume_tail(
                name, node, (vr, height, since), offset, led.as_ref(), recovered, pending, options,
            )?
        {
            return Ok(());
        }
        if since < origin && led.is_none() && reach.history.recursive() && self.inner.computed_checkpoint(name).is_some() {
            let pending = self.pending_row(name, reach, 0);
            return replay_column_in(
                self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget,
            );
        }
        if let Some(led) = led {
            return self.refresh_led(name, node, led, stale, height, options);
        }
        self.recompute_stale(name, node, stale, height, options)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tail resume carries precomputed lead, recovered state, and pending checkpoint"
    )]
    fn try_resume_tail(
        &mut self,
        name: &str,
        node: &Ast,
        (from_row, height, since): (usize, usize, usize),
        offset: usize,
        led: Option<&LiveFrame>,
        recovered: Option<(CarriedStates, Vec<Checkpoint>)>,
        pending: Option<usize>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        // One resident row can publish directly through the core scalar write.
        // A recovered slice or a pending checkpoint needs staged publication.
        let step = if recovered.is_none() && height - from_row == 1 && pending.is_none()
            && !crate::exec_resume::uses_covered_prefix(node)
        {
            advance_cached_with(self.inner, name, node, (from_row + offset, since), led, self.budget)?.1
        } else {
            StepOutcome::NotApplicable
        };
        let replay_only = match step {
            StepOutcome::Stepped => return Ok(true),
            StepOutcome::Declined => true,
            StepOutcome::NotApplicable => false,
        };
        let input = led.unwrap_or(self.inner);
        let replayed = recovered.is_some();
        let (prior, anchors) = match recovered {
            Some((CarriedStates { last: Some(words), .. }, anchors)) => {
                let mut temporary = self.budget.workspace("recovered cache endpoint").sub_budget(words.len(), 0)?;
                (Some(StateBuffer::try_from_in(&words, &mut temporary)?), anchors)
            }
            Some((_, anchors)) => (None, anchors),
            None => (self.inner.computed_resume_buffer(name).cloned(), Vec::new()),
        };
        let origin = self.inner.origin();
        let next = origin.checked_add(from_row).ok_or_else(position_error)?;
        let proven = endpoint_at(self.inner, name, next, since, options).is_some();
        let Some(prior) = prior.filter(|_| proven || replayed) else {
            return Ok(false);
        };
        let rows = from_row + offset..height + offset;
        let ws = self.budget.workspace("tail resume");
        let source_binding = publication_binding(
            Frame::live(self.inner, &ws).with_options(options), node, since, height, from_row,
        )?;
        let resident = self.inner.uncovered_resident_in(self.budget)?
            + led.map_or(Ok(0), |lead| lead.materialized_lead_bytes(self.budget))?
            + if replayed { prior.uncredited_bytes(self.budget) } else { 0 }
            + history::anchors_bytes(&anchors, anchors.capacity());
        let mark = pending.map(|row| row + 1 - input.origin());
        let span = ResumeSpan {
            rows, since, mark, resident, replay_only,
        };
        let Some(mut prepared) = prepare_resume(
            input, node, &prior, span, options, self.budget,
        )? else {
            return Ok(false);
        };
        prepared.reservation.release();
        let states = publication_endpoints(prepared.states, height);
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: from_row, tail: &prepared.output, continues: from_row == 0 && since < origin,
            states: CacheStates::Endpoints(states), anchors, pending: prepared.pending, source_binding,
        }, self.budget)?;
        Ok(true)
    }

    fn refresh_retained_window(&mut self, name: &str, node: &Ast, vr: usize, start: usize, height: usize, options: IndicatorOptions) -> Result<()> {
        let resident = self.inner.uncovered_resident_in(self.budget)?;
        let since = self.inner.computed_since(name).ok_or_else(position_error)?;
        let ws = self.budget.workspace("retained window");
        let source_binding = publication_binding(Frame::live(self.inner, &ws).with_options(options), node, since, height, vr)?;
        let (values, endpoints) = compute_retained_window_in(
            self.inner, node, vr, start, since, resident, options, self.budget,
        )?;
        // The column's history and its first output stay: a restart at the retained
        // rows only leaves the rows before them without values.
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from: vr, tail: &values, continues: true, states: CacheStates::Endpoints(endpoints), anchors: Vec::new(), pending: None, source_binding,
        }, self.budget)
    }

    // The vector recompute owns its large temporary frame and state buffers.
    // Keeping that fallback out of refresh leaves scalar appends no stack slot
    // or register spills for buffers that only a declined resume can use.
    #[cold]
    #[inline(never)]
    fn recompute_stale(
        &mut self,
        name: &str,
        node: &Ast,
        stale: Stale,
        height: usize,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, rebind_window, .. } = stale;
        let df = &*self.inner;
        let held = since >= df.origin();
        if !held && df.computed_checkpoint(name).is_some_and(|point| point.observation_positions().is_some()) {
            let pending = self.pending_row(name, reach, 0);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget);
        }
        let lb = reach.lookback;
        // Try a short execution slice first. Its physical span is only a planning
        // hint: a gapped observation window can need more rows.
        let win = crate::lookback::warm_span(lb);
        if vr > win && crate::lookback::evaluates_on_a_window(node) {
            let resident = df.uncovered_resident_in(self.budget)?;
            let ws = self.budget.workspace("frame slice bytes");
            let (window, bytes) = df.frame().slice_data_for_execution(vr - win, height, &ws, resident)?;
            if window_context_is_exact(&window, node, (df.origin() + vr - win, win, 0), options, bytes.saturating_add(resident), self.budget)? {
                return self.publish_window(name, node, Some((&window, df.origin() + (vr - win))), (stale, win), options, bytes);
            }
        }
        if !held {
            if !reach.history.recursive() {
                if window_context_is_exact(df.frame(), node, (df.origin(), vr, 0), options, df.uncovered_resident_in(self.budget)?, self.budget)? {
                    return self.publish_window(name, node, None, (stale, vr), options, 0);
                }
                let rows = df.lead_rows().min(df.origin() - since);
                if rows > 0 {
                    let led = refresh_lead(df, rows, self.budget)?;
                    return self.refresh_led(name, node, led, stale, height, options);
                }
            }
            if rebind_window && df.computed_checkpoint(name).is_none() {
                return Err(window_history_lost(df, name));
            }
            // The rows the recursion started on are gone: replay its checkpoint.
            // Replay may pass rows before the stale tail.
            let pending = self.pending_row(name, reach, 0);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), pending, options, self.budget);
        }
        // Cold / warm-up / no resume: recompute the column and capture both states.
        // Inside warm-up (`vr < lb`) the whole column is rewritten, re-applying the
        // full-series warm-up mask to the early rows, so they are frozen correctly when
        // the resume takes over at the warm boundary; past it only the stale tail is
        // (the rows before are exact — and a head-dropped slice's carried head is not
        // reproducible from its own rows).
        let schema_changed =
            df.computed_binding_key(name) != Some(history::key_for(df, node)?.as_ref());
        let from = if (warm || rebind_window) && !schema_changed { vr } else { 0 };
        let publication_since = if from == 0 { df.origin() } else { since };
        let ws = self.budget.workspace("cache recompute");
        let frame = Frame::live(df, &ws).with_options(options);
        let source_binding = publication_binding(frame, node, publication_since, height, from)?;
        work(df.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                frame, node, df.uncovered_resident_in(self.budget)?,
                self.budget,
            )?;
        let ws = self.budget.workspace("cache tail").with_resident(
            recomputed.allocated_bytes() + df.uncovered_resident_in(self.budget)?
                + crate::exec_resume::history::anchors_bytes(&anchors, anchors.capacity())
                + StateBuffer::resident_bytes([state.as_ref(), before.as_ref()]),
        );
        let tail = crate::exec::slice_operand(&recomputed, from, recomputed.len(), &ws)?;
        let (states, anchors) = if publication_since == df.origin() { ([state, before], anchors) } else { ([None, None], Vec::new()) };
        self.publish_recomputed(name, node, (from, &tail, false), CacheStates::Endpoints(states), anchors, source_binding)
    }

    /// Refresh one cached column whose rows `[vr, height)` are stale over `led` — the
    /// live frame preceded by rows of its lead, which a resume or a
    /// recompute of row `vr` reads: a carried state resumes over it (reading the rows it
    /// needs before); otherwise a column that depends on a trailing window, or whose history
    /// the lead holds from its start, is recomputed over it — its rows' values are those of
    /// the whole history — and any other recursion replays its checkpoint (or raises).
    #[inline(never)]
    fn refresh_led(
        &mut self,
        name: &str,
        node: &Ast,
        led: LiveFrame,
        stale: Stale,
        height: usize,
        options: IndicatorOptions,
    ) -> Result<()> {
        let Stale { reach, vr, since, warm, rebind_window, .. } = stale;
        let off = led.height() - height;
        let bytes = led.materialized_lead_bytes(self.budget)?;
        let resident = bytes.saturating_add(self.inner.uncovered_resident_in(self.budget)?);
        if since < led.origin() {
            if !reach.history.recursive() {
                if window_context_is_exact(led.frame(), node, (led.origin(), vr + off, 0), options, resident, self.budget)? {
                    return self.publish_window(name, node, Some((led.frame(), led.origin())), (stale, vr + off), options, bytes);
                }
                let base = &*self.inner;
                let rows = base.lead_rows().min(base.origin() - since);
                if rows > off {
                    drop(led);
                    let extended = refresh_lead(base, rows, self.budget)?;
                    return self.refresh_led(name, node, extended, stale, height, options);
                }
            }
            if rebind_window && self.inner.computed_checkpoint(name).is_none() {
                return Err(window_history_lost(self.inner, name));
            }
            drop(led);
            return replay_column_in(self.inner, self.window, name, node, (vr, height, since), None, options, self.budget);
        }
        let schema_changed = self.inner.computed_binding_key(name)
            != Some(history::key_for(self.inner, node)?.as_ref());
        let from = if warm && !schema_changed { vr } else { 0 };
        let ws = self.budget.workspace("led cache recompute");
        let frame = Frame::live(&led, &ws).with_proof(self.inner).with_options(options);
        let target = Frame::live(self.inner, &ws).with_options(options);
        let source_binding = publication_binding(target, node, since, height, from)?;
        work(led.height());
        let (recomputed, state, before, anchors) =
            crate::exec_resume::execute_for_live_cache_in(
                frame, node, resident,
                self.budget,
            )?;
        let ws = self.budget.workspace("led cache tail").with_resident(
            resident + recomputed.allocated_bytes()
                + crate::exec_resume::history::anchors_bytes(&anchors, anchors.capacity())
                + StateBuffer::resident_bytes([state.as_ref(), before.as_ref()]),
        );
        let tail = crate::exec::slice_operand(&recomputed, off + from, recomputed.len(), &ws)?;
        let anchors = if since == led.origin() {
            history::checkpoints_for_target(target, node, since, anchors)?
        } else { Vec::new() };
        let states = publication_endpoints([state, before], height);
        self.publish_recomputed(name, node, (from, &tail, true), CacheStates::Endpoints(states), anchors, source_binding)
    }

    fn publish_window(
        &mut self, name: &str, node: &Ast, input: Option<(&DataFrame, usize)>,
        (stale, input_from): (Stale, usize), options: IndicatorOptions, bytes: u128,
    ) -> Result<()> {
        let Stale { vr: from, since, rebind_window, .. } = stale;
        let (input, input_origin) = input.unwrap_or((self.inner.frame(), self.inner.origin()));
        let restarts = from == 0 && input_from == 0;
        let since = if restarts { input_origin } else { since };
        let ws = self.budget.workspace("window recompute");
        let frame = Frame::new(input, &ws).with_origin(input_origin).with_proof(self.inner).with_options(options);
        let source_binding = recomputed_binding(frame, node, since, input_from..input.height(), rebind_window)?;
        work(input.height());
        let output = crate::exec::execute_frame_in(frame, node, bytes.saturating_add(self.inner.uncovered_resident_in(self.budget)?), self.budget)?;
        let ws = self.budget.workspace("window cache tail").with_resident(
            bytes + output.allocated_bytes() + self.inner.uncovered_resident_in(self.budget)?,
        );
        let tail = crate::exec::slice_operand(&output, input_from, output.len(), &ws)?;
        self.publish_recomputed(name, node, (from, &tail, !restarts), CacheStates::Unchanged, Vec::new(), source_binding)
    }

    fn publish_recomputed(
        &mut self, name: &str, node: &Ast, (from, tail, continues): (usize, &Column, bool),
        states: CacheStates<'_>, anchors: Vec<Checkpoint>, source_binding: Option<CheckpointBinding>,
    ) -> Result<()> {
        if let Some(binding) = source_binding.as_ref().filter(|binding| {
            self.inner.computed_binding_key(name) != Some(binding.key.as_ref())
        }) {
            let reach = crate::lookback::reach(node);
            let endpoints = match states {
                CacheStates::Endpoints(states) => states,
                _ => [None, None],
            };
            if from == 0 && tail.len() == self.inner.height() {
                let options = binding.options;
                return self.inner.publish_computed_in(name, CachePublication::RebindInstall {
                    values: tail.clone(),
                    directive: node.clone(),
                    reach,
                    states: endpoints,
                    anchors,
                    options,
                    binding_key: Arc::clone(&binding.key),
                    source_binding,
                }, self.budget);
            }
            if !reach.history.recursive() {
                return self.inner.publish_computed_in(name, CachePublication::RebindWindow {
                    from, tail, states: endpoints, source_binding: binding,
                }, self.budget);
            }
            return Err(VolasError::Shape("rebound cache output must cover the retained rows".into()));
        }
        self.inner.publish_computed_in(name, CachePublication::Rows {
            from, tail, continues, states, anchors, pending: None, source_binding,
        }, self.budget)
    }

    /// The absolute row whose checkpoint the next drop of a bounded frame's head keeps for
    /// cached recursion `name`, when it is not kept yet: the drop keeps the
    /// frame's last `capacity` rows of twice that, so its head is `capacity` rows on.
    fn pending_row(&self, name: &str, reach: Reach, from: usize) -> Option<usize> {
        self.pending_boundary(reach, from).filter(|&at| !self.inner.has_computed_pending(name, at))
    }

    fn pending_boundary(&self, reach: Reach, from: usize) -> Option<usize> {
        pending_boundary_in(self.inner, self.window, reach, from)
    }
}

fn refresh_lead(source: &LiveFrame, rows: usize, budget: &mut MemoryBudget) -> Result<LiveFrame> {
    budget.transient(|scope| {
        source.admit_current_in(scope)?;
        source.led_in(source, rows, scope)
    })
}
