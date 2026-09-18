"""Focused metadata tests for self-rate production follow-ups."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rate.revision.self_rate_production_followups import load_followup_config, prepare_prospective_specificity, prepare_within_between


def test_configuration_freezes_models_and_seeds() -> None:
    spec=load_followup_config(); a=spec["analyses"]
    assert a["duration_omitted"]["seed"] == 2026090328
    assert a["within_between"]["seed"] == 2026091801
    assert a["prospective_specificity"]["seed"] == 2026091802
    assert a["within_between"]["reduced_formula"].startswith("EEG ~ self_rate_between")
    assert "previous_self_rate_within" in a["prospective_specificity"]["full_formula"]


def test_within_between_decomposition_and_scaling(monkeypatch) -> None:
    table=pd.DataFrame({"event_id":["a","b","c","d"],"self_participant_id":["s1","s1","s2","s2"],"dyad_id":["d1"]*4,"task":["t"]*4,"run":[1]*4,"self_onset_s":[1.,2.,1.,2.],"self_rate":[2.,4.,4.,8.],"self_duration_s":[1.,2.,3.,4.],"latency_s":[.1,.2,.3,.4],"time_within_run":[.1,.2,.3,.4],"run_progression_numeric":[1.]*4})
    monkeypatch.setattr('rate.revision.self_rate_production_followups.EXPECTED_ROWS',4); monkeypatch.setattr('rate.revision.self_rate_production_followups.EXPECTED_ORDERED_IDS_SHA256',__import__('rate.revision.metadata',fromlist=['ordered_id_hash']).ordered_id_hash(table.event_id))
    monkeypatch.setattr(
        'rate.revision.self_rate_production_followups._design_audit',
        lambda *_args: {"synthetic_fixture": True},
    )
    result,audit=prepare_within_between(table)
    assert audit["reconstruction_max_abs_error"] == 0.0
    assert audit["maximum_absolute_participant_within_mean"] == 0.0
    for c in ("self_rate_within","self_rate_between","self_duration_s","latency","time_within_run"): assert np.isclose(result[c].std(ddof=0),1.0)


def test_previous_self_selection_strict_timing_tie_break_and_occupancy(monkeypatch) -> None:
    canonical=pd.DataFrame({"event_id":["e1","e2"],"self_participant_id":["s1","s1"],"dyad_id":["d1","d1"],"task":["t","t"],"run":[1,1],"self_onset_s":[5.,8.],"self_rate":[4.,6.],"self_duration_s":[1.,2.],"latency_s":[.1,.2],"time_within_run":[.2,.8],"run_progression_numeric":[1.,1.]})
    annotations=pd.DataFrame({"source_annotation_id":["b","a","z"],"dyad_id":["d1"]*3,"subject_id":["s1"]*3,"task":["t"]*3,"run":[1]*3,"t_onset":[3.,3.2,7.],"t_offset":[4.,4.,8.],"duration_s":[1.,.8,1.],"syllables":[4.,4.,4.]})
    inventory=pd.DataFrame({"dyad_id":["d1"],"subject_id":["s1"],"task":["t"],"run":[1],"source_continuous_path":["x"]})
    monkeypatch.setattr('rate.revision.self_rate_production_followups.EXPECTED_ROWS',2); monkeypatch.setattr('rate.revision.self_rate_production_followups.EXPECTED_ORDERED_IDS_SHA256',__import__('rate.revision.metadata',fromlist=['ordered_id_hash']).ordered_id_hash(canonical.event_id))
    monkeypatch.setattr(
        'rate.revision.self_rate_production_followups._scale',
        lambda frame, columns: (frame, {column: {"synthetic_fixture": True} for column in columns}),
    )
    monkeypatch.setattr(
        'rate.revision.self_rate_production_followups._design_audit',
        lambda *_args: {"synthetic_fixture": True},
    )
    result,selection,audit=prepare_prospective_specificity(canonical,annotations,inventory)
    assert selection.loc[0,"previous_self_id"] == "a"
    assert selection.loc[1,"previous_self_id"] == "a"
    assert audit["strictly_positive_gap"] is True
    assert len(result) == 2
