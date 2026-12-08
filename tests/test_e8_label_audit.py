"""Smoke tests for E8 label audit outputs and invariants."""
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def test_e8_summary_invariants():
    df = pd.read_csv(ROOT / "results/tables/e8_summary.csv")
    assert set(df["subset"]) >= {"all_test", "agree", "disagree_resolved", "real_class_conflict"}
    for arm, grp in df.groupby("arm"):
        n_all = int(grp.loc[grp["subset"] == "all_test", "n_tiles"].iloc[0])
        n_ag = int(grp.loc[grp["subset"] == "agree", "n_tiles"].iloc[0])
        n_dis = int(grp.loc[grp["subset"] == "disagree_resolved", "n_tiles"].iloc[0])
        assert n_all == 508, f"{arm}: expected 508 test tiles"
        assert n_ag + n_dis == n_all, f"{arm}: agree + disagree must sum to 508"


def test_e8_resolution_sums_to_test_set():
    df = pd.read_csv(ROOT / "results/tables/e8_by_resolution.csv")
    assert int(df["n_tiles"].sum()) == 508
    assert abs(df["share_of_e2_errors"].sum() - 1.0) < 1e-6


def test_e8_class_agreement_sums():
    df = pd.read_csv(ROOT / "results/tables/e8_by_class_agreement.csv")
    assert len(df) == 7
    assert int(df["n_test"].sum()) == 508
    assert (df["n_agree"] + df["n_disagree"] == df["n_test"]).all()
