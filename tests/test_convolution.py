import infini.ops
import pytest
import torch

from tests.utils import Payload, get_stream

_TEST_CASES = (
    pytest.param((1, 2, 7), (4, 2, 3), 1, id="1d"),
    pytest.param((1, 2, 5, 6), (3, 2, 3, 3), 1, id="2d"),
    pytest.param((1, 2, 4, 5, 6), (3, 2, 3, 3, 3), 1, id="3d"),
    pytest.param((1, 4, 5, 6), (4, 2, 3, 3), 2, id="2d-groups"),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("input_shape, weight_shape, groups", _TEST_CASES)
@pytest.mark.parametrize("has_bias", (False, True))
def test_convolution(input_shape, weight_shape, groups, has_bias, device):
    input = torch.randn(input_shape, device=device) * 0.01
    weight = torch.randn(weight_shape, device=device) * 0.01
    bias = torch.randn(weight_shape[0], device=device) * 0.01 if has_bias else None
    spatial_ndim = len(input_shape) - 2
    stride = (1,) * spatial_ndim
    padding = (1,) * spatial_ndim
    dilation = (1,) * spatial_ndim
    output_padding = (0,) * spatial_ndim
    expected = torch.convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        False,
        output_padding,
        groups,
    )
    out = torch.empty_like(expected)

    return Payload(
        lambda input, weight, bias, out: _convolution(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            out,
        ),
        lambda input, weight, bias, out: torch.convolution(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            False,
            output_padding,
            groups,
        ),
        (input, weight, bias, out),
        {},
    )


def _convolution(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    output_padding,
    groups,
    out,
    *,
    eager=False,
):
    infini.ops.convolution(
        input,
        weight,
        bias,
        list(stride),
        list(padding),
        list(dilation),
        False,
        list(output_padding),
        groups,
        out,
        stream=get_stream(input.device),
        eager=eager,
    )

    return out


@pytest.mark.parametrize("height", [25, 400, 663])
@pytest.mark.parametrize("channels", [1, 128])
def test_channels_last_bfloat16_convolution(height, channels, device):
    if device != "cuda" or "MetaX" not in torch.cuda.get_device_name():
        pytest.skip("Requires the MetaX BF16 convolution provider")

    def nhwc(n, c, h, w):
        return torch.randn(n, h, w, c, device=device, dtype=torch.bfloat16).permute(
            0, 3, 1, 2
        )

    x = nhwc(1, channels, height, 64)
    weight = nhwc(32, channels, 3, 3)
    expected = torch.nn.functional.conv2d(x, weight, stride=2, padding=1)
    out = torch.empty_like(expected, memory_format=torch.channels_last)
    actual = _convolution(
        x, weight, None, (2, 2), (1, 1), (1, 1), (0, 0), 1, out, eager=True
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
