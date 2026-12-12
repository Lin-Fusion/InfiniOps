import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("width", (63, 64, 128, 256, 512, 513))
@pytest.mark.parametrize("inplace", (False, True))
@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("reduction", ("default", "welford"))
def test_layer_norm_bfloat16(
    reduction, width, inplace, with_bias, device, implementation_index
):
    if device != "cuda":
        pytest.skip("requires a CUDA-family backend")

    if reduction == "welford" and not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX Welford provider")

    def values(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    x = values(3, 5, 2 * width)[..., ::2]
    x[0, 0].fill_(1)
    weight = values(width)
    bias = values(width) if with_bias else None
    eps = 1e-6
    expected = torch.nn.functional.layer_norm(x, (width,), weight, bias, eps)
    out = x if inplace else torch.empty_like(x)
    infini.ops.layer_norm(
        x,
        weight,
        bias,
        eps,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
        reduction=reduction,
    )
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.005)


@pytest.mark.parametrize(
    "width", [1, 32, 96, 100, 128, 300, 384, 512, 768, 2048, 3584, 4096, 8192]
)
@pytest.mark.parametrize("rows", [1, 7, 16, 64, 512, 1024, 2048])
def test_welford_partial_groups(width, rows, device):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    w = torch.ones(width, dtype=x.dtype, device=device)

    def run(data):
        out = torch.empty_like(data)
        infini.ops.layer_norm(
            data,
            w,
            None,
            1e-6,
            out,
            stream=get_stream(data.device),
            reduction="welford",
        )
        return out

    result = run(x)
    assert torch.equal(result[:1], run(x[:1]))
    expected = torch.nn.functional.layer_norm(x.float(), (width,), eps=1e-6).bfloat16()
    torch.testing.assert_close(result, expected, rtol=0.008, atol=1e-5)
