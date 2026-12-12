import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("width", (63, 64, 128, 256, 512, 513))
@pytest.mark.parametrize("inplace", (False, True))
@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("eager", (False, True))
def test_layer_norm_bfloat16(
    eager, width, inplace, with_bias, device, implementation_index
):
    if device != "cuda":
        pytest.skip("requires a CUDA-family backend")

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
        eager=eager,
    )
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.005)
