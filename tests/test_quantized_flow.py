"""Exercise the same timestep projections as generate.py on small MLX flows."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from trellmlx.models.slat_flow import SLatFlowModel
from trellmlx.models.sparse_structure_flow import SparseStructureFlowModel, _source_linear
from trellmlx.quantize import quantize_model


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("stage", ["sparse", "shape", "texture"])
def test_quantized_flow_forward(stage, bits):
    mx.random.seed(43)
    config = dict(model_channels=128, num_heads=1, num_blocks=1, mlp_hidden=256,
                  context_channels=64)
    if stage == "sparse":
        model = SparseStructureFlowModel(**config)
        x = mx.random.normal((1, 8, 2, 2, 2))
        expected_shape = x.shape
    else:
        factory = SLatFlowModel.for_shape if stage == "shape" else SLatFlowModel.for_texture
        model = factory(**config)
        x = mx.random.normal((2, model.in_channels))
        expected_shape = (2, 32)

    quantize_model(model, bits=bits)
    assert isinstance(model.blocks[0].self_attn.to_qkv, nn.QuantizedLinear)
    out = model(x, mx.array([500.0]), mx.random.normal((1, 2, 64)))
    assert out.shape == expected_shape
    assert mx.all(mx.isfinite(out)).item()


@pytest.mark.parametrize("bits", [4, 8])
def test_source_linear_agrees_with_mlx_quantized_projection(bits):
    mx.random.seed(43)
    linear = nn.Linear(256, 64).to_quantized(group_size=64, bits=bits)
    x = mx.random.normal((2, 256))
    actual = _source_linear(np.asarray(x), linear)
    weight = mx.dequantize(
        linear.weight, linear.scales, linear.biases, group_size=64, bits=bits
    )
    expected = np.asarray(x) @ np.asarray(weight).T + np.asarray(linear.bias)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
