import torch
import torch.nn.functional as F
from scoring import encode_pair, sequence_logprobs

def naive_logprob(logits, input_ids, completion_mask):
    """One example, one token at a time, no vectorization"""
    total = 0.0
    T = input_ids.shape[0]
    for t in range(T - 1):
        next_token = input_ids[t + 1].item()
        if completion_mask[t + 1].item() == 1:
            logp = F.log_softmax(logits[t].float(), dim=-1)
            total += logp[next_token].item()
    return total

def test_matches_naive():
    torch.manual_seed(0)
    B, T, V = 4, 11, 50
    logits = torch.randn(B, T, V)
    input_ids = torch.randint(0, V, (B, T))
    completion_mask = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        completion_mask[b, 4 + b :] = 1  # different prompt lengths per row
    fast = sequence_logprobs(logits, input_ids, completion_mask)
    for b in range(B):
        slow = naive_logprob(logits[b], input_ids[b], completion_mask[b])
        assert abs(fast[b].item() - slow) < 1e-4, f"row {b}: {fast[b].item()} vs {slow}"
    print("Pass  vectorized == naive loop")

def test_padding_is_ignored():
    """Right-padding must not change a sequence's score."""
    torch.manual_seed(1)
    V = 50
    ids = torch.randint(0, V, (1, 8))
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])

    logits = torch.randn(1, 8, V)
    unpadded = sequence_logprobs(logits, ids, mask)

    pad_n = 5
    ids_p = torch.cat([ids, torch.zeros(1, pad_n, dtype=torch.long)], dim=1)
    mask_p = torch.cat([mask, torch.zeros(1, pad_n, dtype=torch.long)], dim=1)
    logits_p = torch.cat([logits, torch.randn(1, pad_n, V)], dim=1)
    padded = sequence_logprobs(logits_p, ids_p, mask_p)

    assert abs(unpadded.item() - padded.item()) < 1e-4
    print("Pass  padding does not affect score")


def test_prompt_tokens_excluded():
    """Changing the prompt's logits must not change the caption's score."""
    torch.manual_seed(2)
    V = 50
    ids = torch.randint(0, V, (1, 9))
    mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])

    logits_a = torch.randn(1, 9, V)
    logits_b = logits_a.clone()
    logits_b[0, :3] = torch.randn(3, V)  # scramble logits that only predict prompt tokens

    a = sequence_logprobs(logits_a, ids, mask)
    b = sequence_logprobs(logits_b, ids, mask)
    assert abs(a.item() - b.item()) < 1e-4
    print("Pass  prompt positions excluded from the score")

class FakeTokenizer:
    """Whitespace tokenizer with GPT-2-style leading-space behaviour."""
    eos_token_id = 99
    pad_token_id = 99

    def __call__(self, text, add_special_tokens=False):
        toks = text.split()
        return {"input_ids": [abs(hash(t)) % 90 for t in toks]}

def test_mask_aligns_with_completion():
    tok = FakeTokenizer()
    prompt = "Cartoon description: a dog . Caption:"
    completion = "just three words"

    ids, mask = encode_pair(tok, prompt, completion)
    assert len(ids) == len(mask)
    assert sum(mask) == 3, f"expected 3 completion tokens, got {sum(mask)}"
    assert mask[: len(mask) - 3] == [0] * (len(mask) - 3)
    print("Pass completion mask covers exactly the caption tokens")

if __name__ == "__main__":
    test_matches_naive()
    test_padding_is_ignored()
    test_prompt_tokens_excluded()
    test_mask_aligns_with_completion()
    print("\nAll scoring tests passed.")