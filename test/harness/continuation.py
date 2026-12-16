"""Field offsets for tests that deliberately corrupt current continuation words."""

import numpy as np


# Directive tag; Compute binding (24 words) and absolute/observation cursor (7).
TYPED_NODE = -271.0
KERNEL = 1 + 24 + 7
COMPACT_SMOOTHING = 764_544.0
COMPACT_SMOOTHING_HEADER = 1 + 10
SMOOTH_STAGE = 13
SMOOTH_VALUE = 4
SMOOTH_SCALE = 5
SMOOTH_SEED_RESIDUAL = 10
MASS_CASCADE_CURSOR = 3
MASS_CASCADE = MASS_CASCADE_CURSOR + 2 * SMOOTH_STAGE
WINDOW_SUMMARY = 14 + 3 * 8
EXACT_NUMERATOR = 82
KAMA_ACTIVITY = 8 + 2 + 2 * EXACT_NUMERATOR + 3
HILBERT_CORE = 3 + 50 + 2
MAVP_COVERED = 765_217.0
MAVP_COUNT_OFFSET = KERNEL
MAVP_HEADER = KERNEL + 10
MAVP_RETAINED_COUNT_OFFSET = KERNEL + 6
MAVP_OBSERVATION_WORDS = 3
MAVP_LANE_INDEX_WORDS = 2


def kernel_words(words):
    """Return the mathematical payload of a normal typed node, as a writable view."""
    assert words[0] == TYPED_NODE
    assert words[1] < 765_000  # MAVP has its own layout.
    return words[KERNEL:]


def compact_smoothing_words(words):
    """Return the ready or warming payload after the compact smoothing cursor."""
    assert words[0] == TYPED_NODE and words[1] == COMPACT_SMOOTHING
    assert len(words) == COMPACT_SMOOTHING_HEADER + SMOOTH_STAGE - 4
    return words[COMPACT_SMOOTHING_HEADER:]


def endpoint_with_words(endpoint, words):
    return {**endpoint, "words": np.asarray(words, dtype=np.float64)}


def raw_checkpoint_for(frame_state, column, stop, columns):
    """Build a current raw record from a writer-produced source directory."""
    at = stop - 1
    source, = [source for start, end, source in frame_state["source_history"] if start <= at < end]
    since = column["since"]
    end = frame_state["origin"] + len(frame_state["columns"][0][1])
    return {
        "kind": "raw",
        "binding": {
            "key": column["binding_key"],
            "options": column["options"],
            "source": source,
            "history_start": since,
            "covered": (since, stop),
            "phase": "forming" if stop == end else "closed",
        },
        "columns": columns,
    }


def mavp_body(words):
    """Return writable views of the joint observations and the sparse lanes."""
    assert words[0] == TYPED_NODE and words[1] == MAVP_COVERED
    low, high = words[MAVP_RETAINED_COUNT_OFFSET:MAVP_RETAINED_COUNT_OFFSET + 2]
    count = int(low) + (int(high) << 32)
    lane_start = MAVP_HEADER + count * MAVP_OBSERVATION_WORDS
    return words[MAVP_HEADER:lane_start].reshape(count, MAVP_OBSERVATION_WORDS), words[lane_start:]
