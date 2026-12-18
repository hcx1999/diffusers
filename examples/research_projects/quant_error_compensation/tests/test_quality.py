import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quality_metrics import read_quality_pairs


def fixture_run(path):
    (path / "images").mkdir()
    cases = [{"id": "p1", "prompt": "red square", "seed": 42}, {"id": "p2", "prompt": "blue square", "seed": 42}]
    rows = []
    for case in cases:
        for group in ("A", "B"):
            image = Image.new("RGB", (64, 64), "red" if case["id"] == "p1" else "blue")
            name = f"images/{case['id']}_{group}.png"
            image.save(path / name)
            rows.append(
                {**case, "group": group, "image": name, "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
            )
    (path / "metadata.json").write_text(
        json.dumps(
            {"status": "complete", "save_all_images": True, "cases": cases, "config": {"width": 64, "height": 64}}
        )
    )
    (path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return rows


def test_quality_pairs_include_every_case_and_preserve_reference_order(tmp_path):
    fixture_run(tmp_path)
    meta, pairs = read_quality_pairs(tmp_path)
    assert [pair[0]["id"] for pair in pairs] == ["p1", "p2"]
    assert all(a["group"] == "A" and b["group"] == "B" for a, b in pairs)
    assert len(pairs) == len(meta["cases"]) == 2


@pytest.mark.parametrize("failure", ["missing_group", "duplicate", "prompt", "pixels", "size", "missing_file"])
def test_incomplete_or_changed_quality_pairs_are_rejected(tmp_path, failure):
    rows = fixture_run(tmp_path)
    if failure == "missing_group":
        rows.pop()
    if failure == "duplicate":
        rows[-1] = rows[0].copy()
    if failure == "prompt":
        rows[-1]["prompt"] = "different prompt"
    if failure == "pixels":
        Image.new("RGB", (64, 64), "white").save(tmp_path / rows[-1]["image"])
    if failure == "size":
        Image.new("RGB", (32, 32), "blue").save(tmp_path / rows[-1]["image"])
    if failure == "missing_file":
        (tmp_path / rows[-1]["image"]).unlink()
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises((ValueError, FileNotFoundError)):
        read_quality_pairs(tmp_path)
