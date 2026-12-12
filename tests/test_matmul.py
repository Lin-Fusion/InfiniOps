import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "a_shape, b_shape, c_shape, a_strides, b_strides, c_strides",
    (
        ((4, 64), (64, 32), (4, 32), None, None, None),
        ((4, 64), (64, 32), (4, 32), (64, 1), None, None),
        ((4, 64), (64, 32), (4, 32), None, (1, 64), None),
        ((4, 64), (64, 32), (4, 32), (64, 1), (1, 64), None),
        ((4, 64), (64, 32), (4, 32), None, None, (64, 1)),
        ((2, 128), (128, 256), (2, 256), None, None, None),
        ((64,), (64,), (), (2,), (2,), None),
        ((64,), (64, 32), (32,), (2,), None, None),
        ((4, 64), (64,), (4,), None, (2,), None),
        ((2, 4, 64), (2, 64, 32), (2, 4, 32), None, None, None),
        ((2, 4, 64), (2, 64, 32), (2, 4, 32), (256, 1, 64), None, None),
        ((4, 8, 128), (4, 128, 64), (4, 8, 64), None, None, None),
        ((2, 1, 4, 64), (3, 64, 32), (2, 3, 4, 32), None, None, None),
    ),
)
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-2, 1e-2),
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 1e-2, 1e-2),
    ),
)
def test_matmul(
    a_shape,
    b_shape,
    c_shape,
    a_strides,
    b_strides,
    c_strides,
    dtype,
    device,
    rtol,
    atol,
):
    a = randn_strided(a_shape, a_strides, dtype=dtype, device=device)
    b = randn_strided(b_shape, b_strides, dtype=dtype, device=device)

    c = empty_strided(c_shape, c_strides, dtype=dtype, device=device)

    return Payload(
        _matmul,
        _torch_matmul,
        (a, b, c),
        {},
        rtol=rtol,
        atol=atol,
    )


def _matmul(a, b, c):
    infini.ops.matmul(a, b, c, stream=get_stream(a.device))

    return c


def _torch_matmul(a, b, c):
    result = torch.matmul(a.float(), b.float()).to(c.dtype)
    c.copy_(result)

    return c


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_metax_matmul_rhs_columns(device, dtype):
    if device != "cuda" or not getattr(torch.version, "maca", None):
        pytest.skip("requires MetaX")
    # Distinct columns and a non-unit column stride expose repeated column zero.
    lhs = torch.eye(4, device=device, dtype=dtype)
    rhs = (
        torch.arange(104, device=device, dtype=torch.float32)
        .to(dtype)
        .reshape(2, 13, 4)
        .transpose(1, 2)
    )
    out = torch.empty((2, 4, 13), device=device, dtype=dtype)
    _matmul(lhs, rhs, out)
    assert torch.equal(out, rhs)
