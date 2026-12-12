from types import SimpleNamespace

import pytest
import torch

from open_audio_llm.configuration_audio_llm import ConnectorConfig
from open_audio_llm.connectors.mlp_downsample import MLPDownsampleConnector, SwooshR
from open_audio_llm.connectors.pooling import MeanPoolConnector


def test_mlp_downsample_connector_shapes():
    connector = MLPDownsampleConnector(
        ConnectorConfig(input_dim=4, output_dim=8, downsample_rate=2)
    )
    hidden = torch.randn(2, 6, 4)
    lengths = torch.tensor([6, 4])
    out, out_lens = connector(hidden, lengths)
    assert out.shape == (2, 3, 8)
    assert out_lens.tolist() == [3, 2]


def test_converted_connector_matches_amphion_projector():
    from open_audio_llm.integrations.hf.modeling_amphion_asr import (
        AmphionASRMultiModalProjector,
    )

    projector = AmphionASRMultiModalProjector(SimpleNamespace(
        projector_config=SimpleNamespace(encoder_dim=4, llm_dim=8, downsample_rate=2, dropout=0.0),
    )).eval()
    connector = MLPDownsampleConnector(
        ConnectorConfig(input_dim=4, output_dim=8, downsample_rate=2)
    ).eval()
    connector.load_state_dict(projector.state_dict())
    hidden = torch.randn(2, 7, 4)
    actual, _ = connector(hidden, torch.tensor([7, 7]))
    torch.testing.assert_close(actual, projector(hidden))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_swoosh_r_extreme_inputs_have_finite_values_and_gradients(dtype):
    inputs = torch.tensor([-120.0, 0.0, 12.0, 120.0], dtype=dtype, requires_grad=True)
    output = SwooshR()(inputs)
    output.sum().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(inputs.grad).all()
    expected = torch.sigmoid(inputs.detach().double() - 1.0) - 0.08
    torch.testing.assert_close(inputs.grad, expected.to(dtype))


def test_mean_pool_projects_only_valid_frames_and_trains_weights():
    connector = MeanPoolConnector(ConnectorConfig(input_dim=2, output_dim=4))
    hidden = torch.tensor([[[1.0, 3.0], [3.0, 5.0]], [[2.0, 6.0], [99.0, 99.0]]])
    output, lengths = connector(hidden, torch.tensor([2, 1]))
    assert lengths.tolist() == [1, 1]
    means = torch.tensor([[[2.0, 4.0]], [[2.0, 6.0]]])
    torch.testing.assert_close(output, connector.proj(means))
    output.sum().backward()
    torch.testing.assert_close(connector.proj.weight.grad, means.sum((0, 1)).expand(4, -1))


@pytest.mark.parametrize("lengths", [[0], [2, 0]])
def test_mean_pool_rejects_empty_clips_instead_of_pooling_padding(lengths):
    connector = MeanPoolConnector(ConnectorConfig(input_dim=2, output_dim=4))
    hidden = torch.zeros(len(lengths), max(lengths), 2)
    with pytest.raises(ValueError, match="empty audio"):
        connector(hidden, torch.tensor(lengths))
