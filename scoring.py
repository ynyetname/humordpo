from __future__ import annotations
import torch
import torch.nn.functional as F

def _gather_token_logprobs(
    logits: torch.tensor, labels: torch.Tensor, chunk_size: int=32) -> torch.tensor:
    out=[]
    for start in range(0, logits.size(1), chunk_size):
        chunk=logits[:, start: start+chunk_size].float()
        logp=F.log_softmax(chunk, dim=-1)
        idx=labels[:, start:start+chunk_size].unsqueeze(-1)
        out.append(torch.gather(logp, dim=2, index=idx).squeeze(-1))
        del chunk, logp
    return torch.cat(out, dim=1)

def sequence_logprobs(
    logits: torch.Tensor, input_ids: torch.Tensor, completion_mask: torch.Tensor, length_normalize: bool=False, chunk_size: int=32) -> torch.Tensor:
    logits=logits[:, :-1, :]
    labels=input_ids[:, 1:]
    mask=completion_mask[:, 1:]
    token_logp=_gather_token_logprobs(logits, labels, chunk_size=chunk_size)
    total=(token_logp*mask).sum(dim=1)
    if length_normalize:
        total/=mask.sum(dim=1).clamp(min=1)
    return total

def encode_pair(tokenizer, prompt: str, completion: str, add_eos: bool = False):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(" " + completion, add_special_tokens=False)["input_ids"]
    if add_eos and tokenizer.eos_token_id is not None:
        completion_ids = completion_ids + [tokenizer.eos_token_id]

    input_ids = prompt_ids + completion_ids
    completion_mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
    return input_ids, completion_mask
    
@torch.no_grad()
def score_batch(
    model,
    tokenizer,
    prompts: list[str],
    completions: list[str],
    device: str = "cuda",
    max_length: int = 256,
    length_normalize: bool = False,
    add_eos: bool = False,
) -> torch.Tensor:
   
    encoded = [
        encode_pair(tokenizer, p, c, add_eos=add_eos)
        for p, c in zip(prompts, completions)
    ]
    encoded = [(ids[-max_length:], mask[-max_length:]) for ids, mask in encoded]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    max_len = max(len(ids) for ids, _ in encoded)
    input_ids, attn_mask, comp_mask = [], [], []
    for ids, mask in encoded:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_mask.append([1] * len(ids) + [0] * pad_n)
        comp_mask.append(mask + [0] * pad_n)

    input_ids = torch.tensor(input_ids, device=device)
    attn_mask = torch.tensor(attn_mask, device=device)
    comp_mask = torch.tensor(comp_mask, device=device)

    logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
    return sequence_logprobs(
        logits, input_ids, comp_mask, length_normalize=length_normalize
    ).cpu()
    
@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    dataset,
    device: str = "cuda",
    batch_size: int = 8,
    max_length: int = 256,
    length_normalize: bool = False,
    verbose: bool = True,
) -> dict:
    
    model.eval()
    gaps: list[float] = []
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start : start + batch_size]
        prompts = batch["prompt"]
        chosen, rejected = batch["chosen"], batch["rejected"]

        s_chosen = score_batch(
            model, tokenizer, prompts, chosen, device, max_length, length_normalize
        )
        s_rejected = score_batch(
            model, tokenizer, prompts, rejected, device, max_length, length_normalize
        )
        gaps.extend((s_chosen - s_rejected).tolist())

        if verbose and start % (batch_size * 20) == 0:
            running = sum(g > 0 for g in gaps) / len(gaps)
            print(f" {start + len(prompts)}/{len(dataset)}  running acc {running:.3f}")
        
    gaps_t = torch.tensor(gaps)
    results = {
        "accuracy": (gaps_t > 0).float().mean().item(),
        "mean_gap": gaps_t.mean().item(),
        "n": len(gaps),
    }
    if verbose:
        print(
            f"\naccuracy {results['accuracy']:.4f} | "
            f"mean gap {results['mean_gap']:+.4f} | n={results['n']}"
        )
    return results