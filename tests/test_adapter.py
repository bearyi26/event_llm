import pytest
import torch

from event_llm.models import EventAdapter


def test_event_adapter_projects_features_and_masks_empty_windows() -> None:
    adapter = EventAdapter(
        feature_dim=4,
        lm_hidden_size=12,
        max_windows=2,
        pool_size=2,
        adapter_hidden_size=16,
        attention_heads=4,
        transformer_layers=1,
    )
    features = torch.randn(1, 2, 2, 2, 4)
    window_mask = torch.tensor([[True, False]])

    projected, token_mask = adapter(features, window_mask)

    assert projected.shape == (1, 8, 12)
    assert token_mask.tolist() == [[True, True, True, True, False, False, False, False]]
    assert torch.count_nonzero(projected[:, 4:]) == 0


def test_event_adapter_rejects_mismatched_window_shapes() -> None:
    adapter = EventAdapter(
        feature_dim=4,
        lm_hidden_size=12,
        max_windows=2,
        pool_size=2,
        adapter_hidden_size=16,
        attention_heads=4,
        transformer_layers=1,
    )

    with pytest.raises(ValueError, match="dimensions do not match"):
        adapter(torch.randn(1, 1, 2, 2, 4), torch.tensor([[True]]))

