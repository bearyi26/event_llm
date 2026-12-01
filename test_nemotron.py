import torch
from torch import nn

from event_llm.models import NemotronLanguageModel


class QuestionOnlyAdapter(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, features, window_mask):
        batch = features.shape[0]

        embeddings = features.new_empty(
            batch, 0, self.hidden_size
        )

        mask = torch.empty(
            batch, 0,
            dtype=torch.bool,
            device=features.device,
        )

        return embeddings, mask


lm = NemotronLanguageModel()

adapter = QuestionOnlyAdapter(
    lm.hidden_size
).to(lm.device).eval()

features = torch.zeros(5, 8, 8, 32)
mask = torch.ones(5, dtype=torch.bool)

questions = [
    "What is the capital of France?",
    "What is 12 multiplied by 8?",
    "What animal is commonly kept as a pet and barks?",
    "Explain photosynthesis in one sentence.",
]

eos_id = lm.tokenizer.eos_token_id

if eos_id is None:
    eos_id = lm.model.config.eos_token_id

for question in questions:

    prompt_ids = lm._prompt_ids(question)

    # Official NVIDIA generation
    official_ids, _ = lm.model.ar_generate(
        prompt_ids,
        max_new_tokens=128,
        temperature=0.0,
        eos_token_id=eos_id,
    )

    official_answer = lm.tokenizer.decode(
        official_ids[0, prompt_ids.shape[1]:],
        skip_special_tokens=True,
    ).strip()

    # Your custom generation
    custom_answer, _, _ = lm.generate(
        adapter,
        features,
        mask,
        question,
        max_new_tokens=128,
    )

    print("\nQuestion:", question)
    print("Official:", official_answer)
    print("Custom:", custom_answer)
    print("Identical:", official_answer == custom_answer)