import infini.ops
import pytest
import torch

from tests.utils import (
    Payload,
    empty_strided,
    get_stream,
    cuda_family_platform,
    randn_strided,
)

_CASES = (
    ((4, 4), None, None, 0, False),
    ((4, 4), None, None, -1, True),
    ((3, 4, 5), (30, 6, 1), (30, 6, 1), 1, False),
    ((2, 3, 7), None, None, -2, False),
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-5, 3e-5),
    (torch.float16, 1e-2, 1e-3),
    (torch.bfloat16, 1e-2, 1e-2),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape, input_strides, out_strides, dim, inplace", _CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _FLOAT_DTYPE_CASES)
def test_softmax(
    shape,
    input_strides,
    out_strides,
    dim,
    inplace,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    if (
        device == "cuda"
        and cuda_family_platform(infini.ops.Softmax) == "kunlun"
        and not (len(shape) == 1 or dim == -1 or dim == len(shape) - 1)
    ):
        pytest.skip("kunlun softmax reduces the last dimension only")
    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    out = (
        input
        if inplace
        else empty_strided(shape, out_strides, dtype=dtype, device=device)
    )

    return Payload(
        _softmax,
        _torch_softmax,
        (input, dim, None, out),
        {"implementation_index": implementation_index},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("repeats", [1, 512])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_softmax_metax_fp32_normalization(
    repeats, inplace, dtype, device, implementation_index
):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")

    # Rounding exp(-1) before division changes the BF16 probability.
    row = torch.tensor([0, -1, -2, -3, -torch.inf], dtype=dtype, device=device)
    input = row.repeat(2, repeats)
    out = input if inplace else torch.empty_like(input)

    return Payload(
        _recompute_softmax,
        _fp32_softmax,
        (input, -1, None, out),
        {"implementation_index": implementation_index},
        rtol=0,
        atol=0,
    )


def _recompute_softmax(input, dim, dtype, out, *, implementation_index):
    infini.ops.softmax(
        input,
        dim,
        dtype,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
        precision="fp32_recompute",
    )
    return out


def _fp32_softmax(input, dim, dtype, out, *, implementation_index):
    del dtype, implementation_index
    out.copy_(torch.softmax(input, dim=dim, dtype=torch.float32))

    return out


def _softmax(input, dim, dtype, out, *, implementation_index):
    infini.ops.softmax(
        input,
        dim,
        dtype,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    return out


def _torch_softmax(input, dim, dtype, out, *, implementation_index):
    del implementation_index

    out.copy_(torch.softmax(input, dim=dim, dtype=dtype))

    return out


@pytest.mark.smoke
@pytest.mark.parametrize(
    "length", [32, 33, 50, 64, 65, 127, 256, 512, 513, 2047, 2048, 2049, 4096]
)
@pytest.mark.parametrize("batch,heads", [(1, 1), (2, 4), (3, 7)])
@pytest.mark.parametrize("mask", ["none", "padding", "causal", "interleaved", "all"])
def test_metax_bf16_masked_rows(device, length, batch, heads, mask):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")
    x = torch.randn(batch, heads, 8, length, device=device, dtype=torch.bfloat16)
    if mask == "padding":
        x[..., length // 2 :] = -torch.inf
    elif mask == "causal":
        x.masked_fill_(torch.ones_like(x, dtype=torch.bool).triu(1), -torch.inf)
    elif mask == "interleaved":
        x[..., 1::5] = -torch.inf
    elif mask == "all":
        x.fill_(-torch.inf)
    ref = torch.softmax(x, dim=-1, dtype=torch.float32).bfloat16()
    _recompute_softmax(x, -1, None, x, implementation_index=None)
    torch.testing.assert_close(x, ref, rtol=0.008, atol=1e-7, equal_nan=True)
