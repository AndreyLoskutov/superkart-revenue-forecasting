from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.train import compute_group_metrics


def test_compute_group_metrics_returns_store_breakdown():
    y_true = pd.Series([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 330.0, 360.0])
    groups = pd.Series(["OUT001", "OUT001", "OUT002", "OUT002"])

    result = compute_group_metrics(y_true, y_pred, groups)

    assert set(result) == {"OUT001", "OUT002"}
    assert result["OUT001"]["rows"] == 2
    assert result["OUT001"]["rmse"] == pytest.approx(10.0)
    assert result["OUT001"]["mae"] == pytest.approx(10.0)
    assert result["OUT001"]["mape"] == pytest.approx(7.5)
    assert result["OUT001"]["r2"] == pytest.approx(0.96)
    assert result["OUT002"]["rows"] == 2
    assert result["OUT002"]["rmse"] == pytest.approx(35.355339, rel=1e-6)
