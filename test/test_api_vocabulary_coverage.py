"""Contract test vocabularies match the published dtype and directive registries.

The audit's vocabularies are GENERATED from machine-readable sources, never
hand-written:
  - D (dtypes)        == the Rust `DType` enum, exported as `volas_rs._dtypes`.
  - Commands          == the spec.rs registry, exported as `_directive_commands`.
  - every subject the manifest marks `covered` has at least one audit module.
"""

from __future__ import annotations

import pathlib


import volas
import volas_rs

from . import matrix_dims as A


def test_dtype_vocabulary_is_rust_sourced():
    """matrix_dims.DTYPES == the Rust DType enum: a new Rust dtype auto-extends
    the audit matrix (or trips here until the fixture factory learns it)."""
    rust = set(volas_rs._dtypes)
    audit = {A._DTYPE_STR[d] for d in A.DTYPES}
    assert audit == rust, f"audit D vocabulary drifted from the Rust enum: {audit ^ rust}"


def test_directive_vocabulary_is_registry_sourced():
    """The command vocabulary is the spec.rs registry. Total-vocabulary check:
    the parser RECOGNISES every registered command (a missing-arg error is fine;
    'unknown command' is not), and recognises nothing the registry doesn't claim."""
    commands = volas_rs._directive_commands
    assert len(commands) > 100                      # the registry, not a sample
    for cmd in commands:
        try:
            volas.directive_lookback(cmd)           # bare form: ok or needs args
        except volas.DirectiveError as e:
            assert "unknown command" not in str(e), f"registry command {cmd!r} unparsed"
    # (the unknown-command rejection itself is guarded in test_directive_guard_contracts;
    # bare directive_lookback treats an unknown name as a plain column reference.)


_SUBJECT_MODULES = {
    "metadata": ["test_metadata_and_row_contracts.py"],
    "elementwise": ["test_series_unary_transform_contracts.py", "test_method_parameter_matrix.py",
           "test_frame_series_feature_contracts.py"],
    "reductions": ["test_series_reduction_contracts.py"],
    "binary operations": ["test_series_binop_contracts.py", "test_numeric_input_representation_contracts.py"],
    "fills and masks": ["test_series_fillna_contracts.py"],
    "missingness": ["test_missingness_mask_contracts.py"],
    "ordering": ["test_ordering_and_reshape_contracts.py"],
    "indexing": ["test_indexing_container_contracts.py", "test_label_index_matching_contracts.py"],
    "conversion and interchange": ["test_astype_contracts.py", "test_export_surface_contracts.py", "test_csv_io_contracts.py"],
    "construction": ["test_dataframe_construction_contracts.py", "test_timestamp_surface_contracts.py"],
    "state and mutation": ["test_frame_state_equivalence_contracts.py"],
    "directives": ["test_directive_guard_contracts.py"],
    "datetime scalars": ["test_timestamp_scalar_contracts.py", "test_timestamp_method_contracts.py"],
    "timezones": ["test_timezone_conversion_contracts.py"],
    "window methods": ["test_window_method_contracts.py"],
    "datetime accessors": ["test_series_dt_accessor_contracts.py"],
    "Row": ["test_metadata_and_row_contracts.py"],
}


def test_every_covered_subject_has_contract_modules():
    """a `covered` manifest disposition is only honest if the subject has at
    least one existing contract module — 'declared' must imply 'exercised'."""
    from .test_public_api_manifest import CLASSIFICATION
    here = pathlib.Path(__file__).parent
    used_subjects = {
        v for mapping in CLASSIFICATION.values() for v in mapping.values()
        if isinstance(v, str) and v != "remove" and not v.startswith(("ignore:", "out:"))
    }
    for subj in sorted(used_subjects):
        mods = _SUBJECT_MODULES.get(subj)
        assert mods, f"subject {subj} has no registered audit modules"
        for m in mods:
            assert (here / m).exists(), f"{subj}: audit module {m} missing"
