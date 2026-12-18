import torch
from accel_search import Direction, Velocity, group


def inputs(value):
    pair = torch.tensor([[value], [value]], dtype=torch.float32)
    return {
        "hidden_states": pair,
        "timestep": pair,
        "encoder_hidden_states": pair,
        "pooled_projections": pair,
        "return_dict": False,
    }


def test_velocity_uses_actual_sigmas_and_resets_at_cutoff():
    model_batches = []

    def model(**kwargs):
        pair = kwargs["hidden_states"]
        model_batches.append(pair.shape[0])
        return (pair,)

    sigmas = [1.0, 0.93, 0.81, 0.6, 0.48, 0.34, 0.1, 0.02]
    predict = Velocity(model, {"interval": 3, "weight": 1.0, "cutoff": 4}, sigmas, scale=7)
    actual = []
    for sigma in sigmas:
        actual.append(predict(**inputs(2 * sigma))[0][0].item())
    torch.testing.assert_close(torch.tensor(actual), 2 * torch.tensor(sigmas))
    assert predict.batches == [2, 2, 2, 0, 1, 1, 1, 1]
    assert model_batches == [2, 2, 2, 1, 1, 1, 1]


def test_direction_weight_and_tail_use_conditional_only():
    batches = []

    def model(**kwargs):
        value = kwargs["hidden_states"] + kwargs["encoder_hidden_states"]
        batches.append(value.shape[0])
        return (value,)

    predict = Direction(model, {"interval": 3, "weight": 0.85, "prefix": 1, "cutoff": 2}, 4, 7.0)
    feed = inputs(2)
    feed["encoder_hidden_states"] = torch.tensor([[0.0], [4.0]])
    assert predict(**feed)[0].tolist() == [[2.0], [6.0]]
    torch.testing.assert_close(predict(**feed)[0], torch.full((2, 1), 26.4))
    torch.testing.assert_close(predict(**feed)[0], torch.full((2, 1), 6.0))
    assert batches == [2, 1, 1]


def test_requested_cutoffs_and_refreshes_are_present():
    methods = list(group())
    assert len(methods) == 36 and len({m["name"] for m in methods}) == 36
    assert {m["steps"]: m["shift"] for m in methods} == {14: 3.0, 16: 3.0, 18: 3.0, 20: 4.0}


def test_smoke_selection_rejects_quality_collapse():
    from accel_search import candidate, select

    common = {"lpips_vs_reference": 0.5, "clipscore": 27.0}
    rows = [
        {**candidate("stock_s8_shift5"), **common, "mean_ms": 546.0, "hpsv2_1": 0.263},
        {**candidate("bad", "velocity"), **common, "mean_ms": 500.0, "hpsv2_1": 0.19},
        {**candidate("eligible", "guidance"), **common, "mean_ms": 625.0, "hpsv2_1": 0.276},
    ]
    assert [m["name"] for m in select(rows, 1388.119)] == ["eligible"]
