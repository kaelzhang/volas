use volas_core::DataFrame;
use crate::checkpoint_fixtures as checkpoints;

pub(super) fn stored_anchors(anchors: volas_directive::live::AnchorView<'_>, end: usize) -> Vec<volas_directive::live::Checkpoint> {
    let mut out = Vec::new();
    let mut cursor = end;
    while let Some(cp) = anchors.nearest(cursor) {
        let at = cp.at;
        out.push(cp.try_clone_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
        if at == 0 { break; }
        cursor = at - 1;
    }
    out.reverse();
    out
}

pub(super) fn state_words_at_origin(
    raw: &DataFrame,
    origin: usize,
    text: &str,
    node: &volas_directive::Ast,
    end: usize,
) -> Option<Vec<f64>> {
    let mut f = checkpoints::with_origin(raw.slice_data(0, end).unwrap(), origin);
    volas_directive::PreparedCache::prepare_in(&f, node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap()
        .publish_in(&mut f, &mut volas_core::MemoryBudget::host_default()).unwrap();
    f.copy_computed_checkpoint_words_in(text, &mut volas_core::MemoryBudget::host_default()).unwrap()
}
