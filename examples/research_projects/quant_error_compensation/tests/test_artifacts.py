import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import read_run
from protocol import digest, make_splits, write_json


def make_run(root):
    manifest = {
        "dataset_id": "nateraw/parti-prompts",
        "revision": "fixture",
        "splits": make_splits([{"Prompt": f"text {i}"} for i in range(400)], 17),
    }
    write_json(root / "manifest.json", manifest)
    (root / "source").mkdir()
    (root / "source" / "protocol.py").write_text("fixture source")
    case = {**manifest["splits"]["debug"][0], "seed": 42}
    image = Image.new("RGB", (64, 64), (20, 30, 40))
    image.save(root / "image.png")
    records = [
        {
            **case,
            "repeat": r,
            "latency_s": 1.0,
            "image": "image.png",
            "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        }
        for r in range(2)
    ]
    (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    write_json(
        root / "metadata.json",
        {
            "status": "complete",
            "split": "debug",
            "limit": 1,
            "expected_cases": 1,
            "config": {"seeds": [42, 2026], "repeats": 2, "width": 64, "height": 64},
            "manifest_sha256": digest(root / "manifest.json"),
            "source_sha256": {"protocol.py": digest(root / "source" / "protocol.py")},
        },
    )


def test_complete_artifacts_are_accepted(tmp_path):
    make_run(tmp_path)
    _, rows = read_run(tmp_path)
    assert len(rows) == 2


@pytest.mark.parametrize("changed", ["manifest", "image", "source", "missing_image"])
def test_changed_or_missing_artifacts_are_rejected(tmp_path, changed):
    make_run(tmp_path)
    if changed == "manifest":
        with (tmp_path / "manifest.json").open("a") as f:
            f.write("\n")
    elif changed == "source":
        (tmp_path / "source" / "protocol.py").write_text("different")
    elif changed == "missing_image":
        (tmp_path / "image.png").unlink()
    else:
        Image.new("RGB", (64, 64), (1, 2, 3)).save(tmp_path / "image.png")
    with pytest.raises((ValueError, FileNotFoundError)):
        read_run(tmp_path)
