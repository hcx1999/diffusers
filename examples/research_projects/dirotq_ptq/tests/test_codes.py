import torch
from gptq_codes import pack_int4, unpack_int4


def test_int4_signed_odd_width_roundtrip():
    codes = torch.tensor([[-8, -1, 0, 7, 3], [7, 6, -2, -4, 0]], dtype=torch.int8)
    assert torch.equal(unpack_int4(pack_int4(codes), 5), codes)
