import torch
import torch.nn.functional as F
from scoring import encode_pair, evaluate, sequence_logprobs, summarize, wilson_interval


def naive_logprob(logits, input_ids, completion_mask):
    """Reference: one example, one token at a time."""
    total = 0.0
    for t in range(input_ids.shape[0] - 1):
        if completion_mask[t + 1].item() == 1:
            total += F.log_softmax(logits[t].float(), dim=-1)[input_ids[t + 1]].item()
    return total


def test_matches_naive():
    torch.manual_seed(0)
    B, T, V = 4, 11, 50
    logits = torch.randn(B, T, V)
    input_ids = torch.randint(0, V, (B, T))
    completion_mask = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        completion_mask[b, 4 + b:] = 1
    fast = sequence_logprobs(logits, input_ids, completion_mask, chunk_size=3)
    for b in range(B):
        slow = naive_logprob(logits[b], input_ids[b], completion_mask[b])
        assert abs(fast[b].item() - slow) < 1e-4, f"row {b}: {fast[b].item()} vs {slow}"


def test_padding_is_ignored():
    torch.manual_seed(1)
    V = 50
    ids = torch.randint(0, V, (1, 8))
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    logits = torch.randn(1, 8, V)
    pad_n = 5
    padded = sequence_logprobs(
        torch.cat([logits, torch.randn(1, pad_n, V)], dim=1),
        torch.cat([ids, torch.zeros(1, pad_n, dtype=torch.long)], dim=1),
        torch.cat([mask, torch.zeros(1, pad_n, dtype=torch.long)], dim=1),
    )
    assert abs(sequence_logprobs(logits, ids, mask).item() - padded.item()) < 1e-4


def test_prompt_tokens_excluded():
    torch.manual_seed(2)
    V = 50
    ids = torch.randint(0, V, (1, 9))
    mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    logits_a = torch.randn(1, 9, V)
    logits_b = logits_a.clone()
    logits_b[0, :3] = torch.randn(3, V)  # positions that only predict prompt tokens
    a = sequence_logprobs(logits_a, ids, mask)
    b = sequence_logprobs(logits_b, ids, mask)
    assert abs(a.item() - b.item()) < 1e-4


class FakeTokenizer:
    """Whitespace tokenizer with a fixed vocabulary."""
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.vocab.setdefault(t, 1 + len(self.vocab) % 60)
                              for t in text.split()]}


def test_mask_aligns_with_completion():
    ids, mask = encode_pair(FakeTokenizer(), "Cartoon description: a dog . Caption:", "just three words")
    assert len(ids) == len(mask)
    assert sum(mask) == 3
    assert mask[:-3] == [0] * (len(mask) - 3)


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and abs((0.5 - lo) - (hi - 0.5)) < 1e-9
    assert abs(lo - 0.4038) < 1e-3
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_summarize_counts_ties_as_wrong():
    res = summarize([1.0, -1.0, 0.0, 2.0])
    assert res["accuracy"] == 0.5 and res["n"] == 4
    assert res["ci95"][0] < 0.5 < res["ci95"][1]


def _tiny_lora_model():
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=1, n_head=2))
    return get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                                           fan_in_fan_out=True, lora_dropout=0.0))


def _toy_pairs():
    from datasets import Dataset
    return Dataset.from_list([
        {"prompt": "a cat sits . Caption:", "chosen": "nice hat", "rejected": "bad hat today"},
        {"prompt": "a dog runs . Caption:", "chosen": "go dog go", "rejected": "stop"},
        {"prompt": "two fish talk . Caption:", "chosen": "blub", "rejected": "glub glub"},
    ])


def test_reward_is_zero_at_lora_init():
    model, tok = _tiny_lora_model(), FakeTokenizer()
    res = evaluate(model, tok, _toy_pairs(), batch_size=2, scorers=("logp", "reward"), verbose=False)
    assert abs(res["reward"]["mean_gap"]) < 1e-5  # LoRA B=0, so policy == reference


def test_reward_equals_policy_minus_reference():
    model, tok, ds = _tiny_lora_model(), FakeTokenizer(), _toy_pairs()
    with model.disable_adapter():
        base = evaluate(model, tok, ds, batch_size=2, verbose=False)["logp"]["mean_gap"]
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    res = evaluate(model, tok, ds, batch_size=2, scorers=("logp", "reward"), verbose=False)
    assert abs(res["reward"]["mean_gap"] - (res["logp"]["mean_gap"] - base)) < 1e-4
    assert model.active_adapter == "default"


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
