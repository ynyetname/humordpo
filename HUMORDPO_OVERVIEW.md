# Project overview: humordpo

humordpo reproduces and extends *Cartoon Caption Humor Quality Assessment and Generation
with DPO and LoRA* (Flores & Wang, Stanford CS224N) on the New Yorker Caption Contest
`ranking` data. It trains small causal LMs (GPT-2 124M, Qwen2.5-1.5B-Instruct) with LoRA
to prefer the human-chosen caption of a pair, and measures two things:

- **Ranking**: does the model score the human winner above the loser? (pairwise accuracy)
- **Generation**: can the tuned model still write a caption? (sampling + LLM judge)

Everything is sized for a single 6 GB laptop GPU. Findings and tables live in the README:
[What this found](README.md#what-this-found), [Reproduction results](README.md#reproduction-results),
[Implicit-reward scoring](README.md#implicit-reward-scoring-new),
[The β trade-off](README.md#the-β-trade-off-new).

## Architecture

Flat layout, one module per stage, no package. Scripts import siblings by name, so run them
from the repo root.

| Module | Role |
|---|---|
| `data.py` | Loads `jmhessel/newyorker_caption_contest` / `ranking`, builds `{prompt, description, chosen, rejected}` pairs, applies the paper's length filters |
| `modeling.py` | Tokenizer/model loading (dtype choice, NF4 4-bit, LoRA adapter, saved DPO reference adapter), TRL kwarg filtering |
| `scoring.py` | Masked caption log-likelihood, pairwise accuracy with Wilson 95% CI, `logp` and `reward` scorers |
| `train_sft.py` | Stage 1: LoRA SFT on the winning captions |
| `train_dpo.py` | Stage 2 (or standalone): DPO + LoRA via TRL `DPOTrainer`; evaluates before and after |
| `run_baseline.py` | Standalone evaluator for a base model or base + adapter on any split |
| `generate_and_judge.py` | Samples captions on test prompts, asks an OpenAI judge to compare with the human winner |
| `judge_sanity.py` | Measures the judge's own accuracy on pairs with a known winner |
| `verify_filters.py` | Counts how many pairs the paper's filters remove (zero) |
| `test_scoring.py` | pytest suite for the scoring math and the reward scorer |

## Data flow

```
HF dataset (ranking split: train 9,576 / val 507 / test 513 pairs)
        │  data.load_pairs  (train: length filters; val/test: unfiltered)
        ▼
prompt + chosen/rejected pairs
        │
        ├── train_sft.py ──► runs/sft_<model>/adapter          (LoRA, chosen captions only)
        │                          │ --init_adapter
        ▼                          ▼
   train_dpo.py ──────────► runs/<run>/adapter/          policy LoRA ("default")
                                   adapter/ref/      frozen SFT copy (only for SFT→DPO)
                                   results.json      pre/post accuracy, logp + reward
        │
        ├── run_baseline.py --scorers logp reward  ──► runs/eval/*.json
        ├── generate_and_judge.py                  ──► runs/generation_eval.json
        └── judge_sanity.py                        ──► runs/judge_sanity_<judge>.json

results/  ← hand-copied results.json files that back the README tables (runs/ is gitignored)
```

## How ranking is scored

For each pair, the caption log-likelihood is the sum of log-probs of the caption tokens
given the prompt. Prompt and padding positions are masked (`scoring.sequence_logprobs`).
A pair counts as correct when the chosen caption's score is strictly higher.

- `logp`: policy log-likelihood. This is the paper's metric and the one in the original results files.
- `reward`: the DPO implicit reward, `log π(y|x) − log π_ref(y|x)`. With LoRA the reference
  is free. It is the base model with adapters disabled, or, for SFT→DPO runs, the frozen
  `ref` adapter that TRL copies from the SFT weights before training
  (`modeling.attach_reference`, `scoring.reference_mode`).

## Key design decisions

1. **No separate reference model.** `ref_model=None` with a PEFT policy lets TRL compute
   reference log-probs from the same weights, so only one model copy fits on 6 GB
   (comment in `train_dpo.py`; README [Fitting 1.5B into 6 GB](README.md#fitting-15b-into-6-gb)).
2. **Chained SFT→DPO keeps the SFT adapter trainable.** `--init_adapter` passes
   `peft_config=None` and re-enables LoRA gradients, because stacking a fresh adapter
   would freeze stage 1 (comment in `train_dpo.py`). TRL then trains against a frozen copy
   of the SFT adapter (verified in TRL 1.20 `dpo_trainer.py`).
3. **Chunked log-softmax** over the sequence keeps float32 memory small for Qwen's
   ~152k vocabulary (`scoring._gather_token_logprobs`).
4. **4-bit NF4 + double quant** for models above ~1B. The DPO reference is then the
   quantized base (README [Deviations](README.md#deviations-from-the-paper)).
5. **Eval splits are never filtered**, so numbers stay comparable to the paper's Table 2
   (comment in `run_baseline.py`).
6. **Summed, not length-normalized, log-probs**, matching the paper. Length normalization
   is available as an opt-in flag.
7. **`filter_kwargs` / `warmup_kwargs`** drop or translate arguments that a given TRL /
   transformers version doesn't accept, so the scripts survive version bumps.
8. **Hub kernels disabled** (`use_kernels=False`). Recent transformers enables them by
   default, they need Triton (no Windows build), and they swap layers relative to the
   original runs.
9. **Captions get a leading space everywhere** (SFT, DPO, scoring). TRL tokenizes
   `prompt + completion` jointly, and without the space GPT-2 trains on `He` but is scored
   on `ĠHe` (`train_dpo.py`). Fixed Dec 2026. No measurable accuracy change.
10. **Prompt template kept verbatim**, including a `..` typo, because every saved
   adapter was trained on it.
11. **Plain-text prompts for Qwen-Instruct (no chat template).** Reason: ask owner.
12. **LoRA targets `q_proj`/`v_proj` (Qwen), `c_attn` (GPT-2); r=16, α=32.** Reason: ask
    owner. The README calls the defaults "paper hyperparameters".
13. **SFT learning rate 2e-5, 10× below DPO's 2e-4.** Reason: ask owner.

## Outputs and reproducibility

- `runs/` holds adapters and per-run JSON. It is gitignored, so only `results/` is published.
- Every training script sets a seed (`--seed`, default 42). Ranking numbers can still
  move by ±1 pair (~0.2pp) between bf16 batch sizes because of padding numerics.
- Judge runs need `OPENAI_API_KEY` in `.env` and cost money. They are not part of any
  automatic check.
