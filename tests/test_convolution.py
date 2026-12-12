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


@pytest.fixture(autouse=True)
def _reference_precision(device):
    # The test harness enables TF32. Match the FP32 accumulator of CudaConv
    # when computing reference results with PyTorch on MetaX.
    if device != "cuda" or not getattr(torch.version, "maca", None):
        yield
        return
    previous = torch.backends.cudnn.conv.fp32_precision
    matmul = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        yield
    finally:
        torch.backends.cudnn.conv.fp32_precision = previous
        torch.backends.cuda.matmul.fp32_precision = matmul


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
    algorithm="default",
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
        algorithm=algorithm,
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
        x,
        weight,
        None,
        (2, 2),
        (1, 1),
        (1, 1),
        (0, 0),
        1,
        out,
        algorithm="implicit_precomp_gemm",
    )
    # A singleton channel also satisfies NCHW strides, so the reference may
    # pick a different reduction order. Retain exact checks for unambiguous NHWC.
    if channels == 1:
        torch.testing.assert_close(
            actual, expected, rtol=torch.finfo(x.dtype).eps, atol=1e-6
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,cin,cout", [(1, 3, 64), (2, 64, 128), (3, 128, 32)])
@pytest.mark.parametrize("kernel", [1, 3, 5])
@pytest.mark.parametrize("stride", [1, 2])
def test_metax_convolution_layouts(device, batch, cin, cout, kernel, stride):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")
    x = torch.randn(batch, cin, 17, 19, device=device, dtype=torch.bfloat16)
    w = torch.randn(cout, cin, kernel, kernel, device=device, dtype=x.dtype)
    pad = kernel // 2
    expected = torch.nn.functional.conv2d(
        x.float(), w.float(), stride=stride, padding=pad
    ).bfloat16()
    for layout in (torch.contiguous_format, torch.channels_last):
        a, b = (t.contiguous(memory_format=layout) for t in (x, w))
        out = torch.empty_like(expected, memory_format=layout)
        args = (a, b, None, (stride,) * 2, (pad,) * 2, (1, 1), (0, 0), 1, out)
        _convolution(*args)
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.005)
        if layout == torch.contiguous_format:
            with pytest.raises((ValueError, RuntimeError)):
                _convolution(*args, algorithm="implicit_precomp_gemm")
        else:
            _convolution(*args, algorithm="implicit_precomp_gemm")
            # MCDNN can split the channel reduction into BF16 partial sums.
            # Compare the requested algorithm with the same BF16 device layout.
            reference = torch.nn.functional.conv2d(a, b, stride=stride, padding=pad)
            torch.testing.assert_close(out, reference, rtol=0, atol=0)
            error = (out.float() - expected.float()).norm()
            assert error <= torch.finfo(x.dtype).eps * expected.float().norm()


def test_metax_precomp_reuses_layout_across_buffers(device):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")
    # Hold both sets of buffers alive so a cached provider must rebind pointers.
    options = dict(
        device=device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    x, y = [torch.empty((2, 64, 13, 17), **options).normal_() for _ in range(2)]
    w = torch.empty((32, 64, 3, 3), **options).normal_()
    out = torch.empty((2, 32, 13, 17), **options)
    other = torch.empty_like(out)
    for source, dest in ((x, out), (y, other)):
        _convolution(
            source,
            w,
            None,
            (1, 1),
            (1, 1),
            (1, 1),
            (0, 0),
            1,
            dest,
            algorithm="implicit_precomp_gemm",
        )
    for source, dest in ((x, out), (y, other)):
        reference = torch.nn.functional.conv2d(source, w, padding=1)
        torch.testing.assert_close(dest, reference, rtol=0, atol=0)
