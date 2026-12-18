import hashlib
import json

import pytest
from phase1_stock import load_validation_calls
from PIL import Image


def test_replay_preserves_measured_calls_and_checks_pixels(tmp_path):
    case = {"id": "sample", "seed": 42}
    method = {"name": "stock", "steps": 28, "shift": 3.0}
    image_path = tmp_path / "images" / "stock" / "sample.png"
    image_path.parent.mkdir(parents=True)
    image = Image.new("RGB", (8, 8), "blue")
    image.save(image_path)
    row = {
        "case": "sample",
        "method": "stock",
        "seed": 42,
        "steps": 28,
        "shift": 3.0,
        "position": 0,
        "latency_ms": 123.4,
        "peak_mib": 20.0,
        "compiler_delta": {},
        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }
    raw = json.dumps(row) + "\n"
    (tmp_path / "calls.jsonl").write_text(raw)
    assert load_validation_calls(tmp_path, [case], [method]) == {("sample", "stock"): row}
    Image.new("RGB", (8, 8), "red").save(image_path)
    with pytest.raises(ValueError, match="pixel"):
        load_validation_calls(tmp_path, [case], [method])
    image_path.unlink()
    assert load_validation_calls(tmp_path, [case], [method]) == {}
    (tmp_path / "calls.jsonl").write_text(raw + raw)
    with pytest.raises(ValueError, match="Duplicate"):
        load_validation_calls(tmp_path, [case], [method])
