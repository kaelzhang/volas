"""Systematic audit — external vocabulary anchors.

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

from . import audit_dims as A


def test_dtype_vocabulary_is_rust_sourced():
    """audit_dims.DTYPES == the Rust DType enum: a new Rust dtype auto-extends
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
    # (the unknown-command rejection itself is guarded in test_audit_directive;
    # bare directive_lookback treats an unknown name as a plain column reference.)


_SUBJECT_MODULES = {
    "metadata": ["test_audit_meta.py"],
    "elementwise": ["test_audit_unary.py", "test_audit_param_census.py",
           "test_audit_frame_series_features.py"],
    "reductions": ["test_audit_reduce.py"],
    "binary operations": ["test_audit_binop.py", "test_audit_irep.py"],
    "fills and masks": ["test_audit_fill.py"],
    "missingness": ["test_audit_namask.py"],
    "ordering": ["test_audit_order.py"],
    "indexing": ["test_audit_index.py", "test_audit_index_axis.py"],
    "conversion and interchange": ["test_audit_astype.py", "test_audit_export.py", "test_audit_csv.py"],
    "construction": ["test_audit_construct.py", "test_audit_datetime.py"],
    "state and mutation": ["test_audit_state.py"],
    "directives": ["test_audit_directive.py"],
    "datetime scalars": ["test_audit_scalar.py", "test_audit_timestamp_methods.py"],
    "timezones": ["test_audit_tz.py"],
    "window methods": ["test_audit_window.py"],
    "datetime accessors": ["test_audit_dt.py"],
    "Row": ["test_audit_meta.py"],
}


def test_every_covered_subject_has_audit_modules():
    """a `covered` manifest disposition is only honest if the subject has at
    least one existing audit module — 'declared' must imply 'exercised'."""
    from .test_audit_manifest import CLASSIFICATION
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
