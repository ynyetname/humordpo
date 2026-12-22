from __future__ import annotations
import math
from contextlib import contextmanager
import torch
import torch.nn.functional as F

SCORERS = ("logp", "reward")


def _gather_token_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """Per-token log-probs, chunked over the sequence so float32 log-softmax stays small."""
    out = []
    for start in range(0, logits.size(1), chunk_size):
        logp = F.log_softmax(logits[:, start:start + chunk_size].float(), dim=-1)
        idx = labels[:, start:start + chunk_size].unsqueeze(-1)
        out.append(torch.gather(logp, dim=2, index=idx).squeeze(-1))
        del logp
    return torch.cat(out, dim=1)


def sequence_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    length_normalize: bool = False,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Sum of completion-token log-probs; prompt and padding positions are masked out."""
    token_logp = _gather_token_logprobs(logits[:, :-1, :], input_ids[:, 1:], chunk_size)
    mask = completion_mask[:, 1:]
    total = (token_logp * mask).sum(dim=1)
    if length_normalize:
        total = total / mask.sum(dim=1).clamp(min=1)
    return total


def encode_pair(tokenizer, prompt: str, completion: str, add_eos: bool = False):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(" " + completion, add_special_tokens=False)["input_ids"]
    if add_eos and tokenizer.eos_token_id is not None:
        completion_ids = completion_ids + [tokenizer.eos_token_id]
    return prompt_ids + completion_ids, [0] * len(prompt_ids) + [1] * len(completion_ids)


def model_device(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def score_batch(
    model,
    tokenizer,
    prompts: list[str],
    completions: list[str],
    device=None,
    max_length: int = 256,
    length_normalize: bool = False,
    add_eos: bool = False,
) -> torch.Tensor:
    device = device or model_device(model)
    encoded = [encode_pair(tokenizer, p, c, add_eos) for p, c in zip(prompts, completions)]
    encoded = [(ids[-max_length:], mask[-max_length:]) for ids, mask in encoded]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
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
    return sequence_logprobs(logits, input_ids, comp_mask, length_normalize).cpu()


@contextmanager
def reference_mode(model, ref_adapter: str | None = None):
    """Run the LoRA model as its DPO reference: a named adapter if given, else adapters off."""
    if ref_adapter is None:
        with model.disable_adapter():
            yield
        return
    active = model.active_adapter
    model.set_adapter(ref_adapter)
    try:
        yield
    finally:
        model.set_adapter(active)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def summarize(gaps: list[float]) -> dict:
    gaps_t = torch.tensor(gaps)
    k = int((gaps_t > 0).sum().item())
    lo, hi = wilson_interval(k, len(gaps))
    return {
        "accuracy": k / len(gaps),
        "mean_gap": gaps_t.mean().item(),
        "n": len(gaps),
        "ci95": [lo, hi],
    }


@torch.no_grad()
def pair_scores(
    model, tokenizer, dataset, batch_size: int = 8, max_length: int = 256,
    length_normalize: bool = False, verbose: bool = True,
) -> tuple[list[float], list[float]]:
    """Chosen and rejected log-probs for every pair under the model's current mode."""
    model.eval()
    chosen, rejected = [], []
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        args = dict(max_length=max_length, length_normalize=length_normalize)
        chosen += score_batch(model, tokenizer, batch["prompt"], batch["chosen"], **args).tolist()
        rejected += score_batch(model, tokenizer, batch["prompt"], batch["rejected"], **args).tolist()
        if verbose and start % (batch_size * 20) == 0:
            acc = sum(c > r for c, r in zip(chosen, rejected)) / len(chosen)
            print(f"  {len(chosen)}/{len(dataset)}  running acc {acc:.3f}")
    return chosen, rejected


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    dataset,
    batch_size: int = 8,
    max_length: int = 256,
    length_normalize: bool = False,
    scorers: tuple[str, ...] = ("logp",),
    ref_adapter: str | None = None,
    verbose: bool = True,
) -> dict:
    """Pairwise accuracy per scorer: 'logp' is policy log-likelihood (the paper's metric),
    'reward' is the DPO implicit reward log pi - log pi_ref."""
    unknown = set(scorers) - set(SCORERS)
    if unknown:
        raise ValueError(f"unknown scorers {unknown}; choose from {SCORERS}")
    kw = dict(batch_size=batch_size, max_length=max_length,
              length_normalize=length_normalize, verbose=verbose)
    pc, pr = pair_scores(model, tokenizer, dataset, **kw)
    out = {}
    if "logp" in scorers:
        out["logp"] = summarize([c - r for c, r in zip(pc, pr)])
    if "reward" in scorers:
        with reference_mode(model, ref_adapter):
            rc, rr = pair_scores(model, tokenizer, dataset, **kw)
        out["reward"] = summarize([(c - c0) - (r - r0) for c, r, c0, r0 in zip(pc, pr, rc, rr)])
    if verbose:
        for name, res in out.items():
            print(f"  [{name}] accuracy {res['accuracy']:.4f} "
                  f"(95% CI {res['ci95'][0]:.3f}-{res['ci95'][1]:.3f}) | "
                  f"mean gap {res['mean_gap']:+.4f} | n={res['n']}")
    return out
