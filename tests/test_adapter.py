import pytest
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from transformers.tokenization_utils_base import BatchEncoding

from event_llm.baselines import CLIPAdapter, VoxelAdapter
from event_llm.models import EventAdapter, F3FeatureExtractor, NemotronLanguageModel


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


def test_f3_loads_compiled_checkpoint_and_uses_clamped_single_window_mode(monkeypatch) -> None:
    original = torch.nn.Linear(1, 1)
    original.multi_hash_encoder = torch.nn.Module()
    original.multi_hash_encoder.resolutions = torch.ones(1)

    def load(*args, **kwargs):
        assert kwargs["pretrained"] is True
        assert kwargs["compile"] is True
        assert kwargs["single_batch_mode"] is True
        return torch.compile(original)

    monkeypatch.setattr(torch.hub, "load", load)
    extractor = F3FeatureExtractor(torch.device("cpu"))
    assert extractor.model is original
    assert not original.weight.requires_grad


def test_prompt_accepts_transformers_batch_encoding() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return BatchEncoding({"input_ids": torch.tensor([[1, 2]])})

    lm.tokenizer = Tokenizer()
    assert lm._prompt_ids("question").tolist() == [[1, 2]]


def test_loss_masks_prefix_and_projects_only_answer_positions() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    embeddings = torch.randn(1, 5, 4)
    labels = torch.tensor([[-100, -100, -100, 1, 2]])
    mask = torch.tensor([[1, 0, 1, 1, 1]])
    lm._embeddings = lambda *args: (embeddings, mask, labels)

    class Encoder:
        def __call__(self, **kwargs):
            assert kwargs["use_causal_mask"] is True
            assert torch.equal(kwargs["attention_mask"], mask)
            return type("Output", (), {"last_hidden_state": embeddings})()

    class Head(torch.nn.Linear):
        def forward(self, inputs):
            assert inputs.shape == (2, 4)
            return super().forward(inputs)

    head = Head(4, 3, bias=False)
    lm.model = type("Model", (), {"encoder": Encoder(), "diffusion_head": head})()
    loss = lm.loss(None, None, None, "question", "answer")
    expected = F.cross_entropy(head(embeddings[:, 2:4, :].reshape(2, 4)), labels[:, 3:].reshape(-1))
    assert torch.allclose(loss, expected)


def test_voxel_encoder_receives_gradients_and_evaluation_can_precompute() -> None:
    model = VoxelAdapter(
        feature_dim=10, lm_hidden_size=12, max_windows=2, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
    )
    model.eval()
    features = torch.rand(1, 2, 8, 8, 10)
    mask = torch.tensor([[True, False]])
    direct, direct_mask = model(features, mask)
    encoded, encoded_mask = model(model.encode(features), mask)
    assert torch.allclose(direct, encoded)
    assert torch.equal(direct_mask, encoded_mask)
    direct.sum().backward()
    assert model.encoder[0].weight.grad is not None


def test_clip_aggregation_ignores_empty_windows() -> None:
    model = CLIPAdapter(feature_dim=4, lm_hidden_size=6, adapter_hidden_size=8)
    features = torch.randn(1, 2, 3, 4)
    mask = torch.tensor([[True, False]])
    output, token_mask = model(features, mask)
    features[:, 1] = 1000
    changed, _ = model(features, mask)
    assert token_mask.tolist() == [[True, False, True, True, True]]
    assert torch.allclose(output[:, 2:], changed[:, 2:])


def test_diffusion_masks_answers_and_denoises_in_fixed_steps() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **kwargs: str(ids))
    embedding = torch.nn.Embedding(8, 4)
    head = torch.nn.Linear(4, 8)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[3] = 10
    seen = []

    class Encoder:
        layers = []

        def __call__(self, *, inputs_embeds, **kwargs):
            seen.append(inputs_embeds)
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    lm.model = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=7, eos_token_id=None),
        encoder=Encoder(), diffusion_head=head, get_input_embeddings=lambda: embedding,
    )
    prefix = torch.randn(1, 3, 4, requires_grad=True)
    prefix_mask = torch.tensor([[True, False, True]])

    def inputs(adapter, features, mask, question, answer=None):
        if answer is None:
            return prefix, prefix_mask, None
        answer_ids = torch.tensor([[1, 2]])
        return (
            torch.cat((prefix, embedding(answer_ids)), dim=1),
            torch.cat((prefix_mask, torch.ones_like(answer_ids)), dim=1),
            torch.tensor([[-100, -100, -100, 1, 2]]),
        )

    lm._embeddings = inputs
    loss = lm.diffusion_loss(None, None, None, "q", "a")
    assert torch.isfinite(loss)
    assert seen[-1].shape == (1, 4, 4)
    text, tokens, nfe = lm.generate_diffusion(None, None, None, "q", 5, 3, 2)
    assert (text, tokens, nfe) == ("[3, 3, 3, 3, 3]", 5, 4)

