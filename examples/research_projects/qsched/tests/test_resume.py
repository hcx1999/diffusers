import json

import pytest
from schedule import Schedule
from search import Search


def test_resume_replays_scores_without_regenerating(tmp_path):
    old = tmp_path / "old.jsonl"
    program = Schedule.ones(4)
    old.write_text(
        json.dumps(
            {
                "method": "q_grid_4",
                "trial": 0,
                "schedule": program.to_dict(),
                "jaq": 1.5,
                "scores": [{"jaq": 1.5}],
            }
        )
        + "\n"
    )
    destination = tmp_path / "continued"
    destination.mkdir()
    search = Search(None, {"search_seed": 1}, [{"prompt": "p"}], None, destination, lambda: None, replay=old)
    assert search.objective("q_grid_4", 0, program) == 1.5
    assert (destination / "search.jsonl").read_text() == old.read_text()
    different = Schedule.linear((0.9, 1, 1, 1), 4)
    with pytest.raises(ValueError, match="schedule"):
        search.objective("q_grid_4", 0, different)
