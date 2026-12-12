import torch

from open_audio_llm.configuration_audio_llm import ConnectorConfig
from open_audio_llm.connectors.mlp_downsample import MLPDownsampleConnector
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


def test_mean_pool_projects_only_valid_frames_and_trains_weights():
    connector = MeanPoolConnector(ConnectorConfig(input_dim=2, output_dim=4))
    hidden = torch.tensor([[[1.0, 3.0], [3.0, 5.0]], [[2.0, 6.0], [99.0, 99.0]]])
    output, lengths = connector(hidden, torch.tensor([2, 1]))
    assert lengths.tolist() == [1, 1]
    means = torch.tensor([[[2.0, 4.0]], [[2.0, 6.0]]])
    torch.testing.assert_close(output, connector.proj(means))
    output.sum().backward()
    torch.testing.assert_close(connector.proj.weight.grad, means.sum((0, 1)).expand(4, -1))
