"""Keep the published six-day experiment reproducible without loading any model in CI."""
import json
from pathlib import Path

import pandas as pd
import pytest

from research.router import POLICIES
from research.run import scenarios, select_threshold, verify_selection

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "results/six_day/test"
FROZEN = json.loads((ROOT / "research/frozen.json").read_text())


def test_published_threshold_and_manifest(monkeypatch):
    monkeypatch.chdir(ROOT)
    verify_selection(FROZEN)
    manifest = json.loads((TEST / "manifest.json").read_text())
    assert manifest["config"] == FROZEN
    assert manifest["training"]["model_sha256"] == FROZEN["model_sha256"]
    assert manifest["training"]["config"] == json.loads((ROOT / "research/dev.json").read_text())
    # 2 was considered during development, but did not win.
    with pytest.raises(ValueError, match="development selection"):
        verify_selection(dict(FROZEN, threshold=2))


def test_recheck_selection_even_if_saved_winner_is_edited(tmp_path):
    config = dict(FROZEN, thresholds=[0, 2], threshold=2)
    (tmp_path / "selected.json").write_text(json.dumps(config))
    (tmp_path / "tuning.json").write_text('{"0": 8, "2": 8}')
    with pytest.raises(ValueError, match="incomplete"):
        verify_selection(config, tmp_path)
    (tmp_path / "safety.json").write_text(json.dumps(dict(scenarios(config))))
    dev_config = {k: v for k, v in config.items() if k not in {"threshold", "model_sha256"}}
    manifest = dict(split="dev", training={"model_sha256": config["model_sha256"]}, config=dev_config)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="development selection"):
        verify_selection(config, tmp_path)
    (tmp_path / "tuning.json").write_text('{"0": 8, "2": 9}')
    verify_selection(config, tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(manifest, split="test")))
    with pytest.raises(ValueError, match="protocol or model mismatch"):
        verify_selection(config, tmp_path)


@pytest.mark.parametrize("scores", [{0: 2}, {0: 2, 2: float("nan")}, {0: 2, 2: 3, 5: 1}])
def test_invalid_score_grid(scores):
    with pytest.raises(ValueError, match="finite"):
        select_threshold([0, 2], scores)


def test_every_published_scenario_reconciles():
    audit = json.loads((TEST / "safety.json").read_text())
    analysis = TEST / "analysis"
    table = pd.read_csv(analysis / "policies.csv").set_index(["run", "policy"])
    ci = pd.read_csv(analysis / "intervals.csv", dtype={"seed": str})
    grid = dict(scenarios(FROZEN))
    assert set(grid) == set(audit) and len(grid) == 10
    assert table.index.is_unique and len(table) == len(grid) * len(POLICIES)
    assert not ci.duplicated(["run", "comparator", "seed"]).any()
    assert len(ci) == len(grid) * (len(POLICIES) - 1) * 4
    for run, scenario in grid.items():
        for policy in POLICIES:
            row = table.loc[run, policy]
            expected = audit[run][policy]
            assert row.invoices == expected["invoices"] == 3000
            assert row.violations == expected["violations"] == 0
            assert row.blocked == expected["blocked"]
            assert row.net * row.invoices == pytest.approx(expected["total_net"])
            assert row.lookup_fee == pytest.approx(row.lookup * scenario["fee"])
            assert row.fees == pytest.approx(row.lookup_fee + row.action_cost)
            if policy == "proposed":
                continue
            paired = ci[(ci.run == run) & (ci.comparator == policy)].set_index("seed")
            assert set(paired.index) == {"1301", "1302", "1303", "all"}
            effect = paired.loc["all", "difference"]
            assert effect == pytest.approx(table.loc[(run, "proposed"), "net"] - row.net)
            assert effect == pytest.approx(paired.drop("all").difference.mean())
