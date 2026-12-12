import json

import pytest
from smoke import config_for_json, write_json


def test_scheduler_infinity_does_not_relax_metric_validation(tmp_path):
    path = tmp_path / "report.json"
    scheduler = {"lambda_min_clipped": -float("inf"), "nested": [float("inf"), 0.01]}
    write_json(path, {"scheduler": config_for_json(scheduler), "mse": 0.0})
    result = json.loads(path.read_text())
    assert result["scheduler"]["lambda_min_clipped"] == "-inf"
    assert result["scheduler"]["nested"] == ["inf", 0.01]
    with pytest.raises(ValueError):
        write_json(path, {"mse": float("nan")})
