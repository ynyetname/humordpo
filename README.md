# Caption Humor DPO — Reproduction and Extension

A reproduction of **"Cartoon Caption Humor Quality Assessment and Generation with DPO and LoRA"**
(Flores & Wang, Stanford CS224N) on the New Yorker Caption Contest dataset, plus three
experiments the original paper did not run.

Everything here trains on a **6 GB laptop GPU** (RTX 3050).

---

## What this found

**1. The paper's proposed fix doesn't work at the hyperparameters it recommends.**

The authors observed that DPO improves caption *ranking* but destroys caption *generation*,
and proposed a two-stage SFT→DPO pipeline as future work. I ran it. At their recommended
β = 0.1 the model still collapses into token repetition. It only works at β = 0.5 — a
setting their own ablation rejects.

**2. Their best-scoring β is the worst possible choice for generation.**

Their β ablation reports β = 0.01 as the top performer (63.1% ranking accuracy). Measured on
generation, β = 0.01 produces a model that emits nothing but strings of periods. Their
ablation measured one axis; the other axis moves in the opposite direction.

**3. The LLM judge used to evaluate generation cannot reliably do the task.**

The paper's limitations note *"we do not validate the judge against human raters."* I validated
it. Asked to pick the contest winner from a winner/loser pair — a task with a known answer —
`gpt-4o-mini` scores **59.3%** (n = 300, 95% CI [53.8%, 64.9%]) where humans reach ~68%.
`gpt-4o` scores identically. That is statistically indistinguishable from the 1.5B model being
graded (60.2%), so the entire generation evaluation rests on an instrument no better than its
subject.

**Bonus:** the paper's stated length filters (80-token cap, 30-token pair gap) remove **zero**
examples from the released `ranking` split — the longest caption is 32 tokens. Their reported
drop from 9,576 to ~9,200 pairs is unexplained by the filters they describe.

---

## Reproduction results

Pairwise preference accuracy on the test split (n = 513).

| Model | Paper pre → post | This repo pre → post |
|---|---|---|
| GPT-2 (124M) | 49.6% → 58.2% | 51.9% → **58.7%** |
| Qwen2.5-1.5B-Instruct | 49.6% → 62.1% | 53.6% → **60.2%** |

GPT-2 reproduces within 0.5pp. The 1.5B lands ~2pp low, most likely because 4-bit quantization
was required to fit the model in 6 GB — both the policy and its reference are quantized.

Note also that the paper's headline claim — that DPO gains *scale with model capacity*
(+8.6pp at 124M vs +12.5pp at 1.5B) — **does not replicate here**: gains were +6.8pp and
+6.6pp respectively. Under 4-bit QLoRA the capacity-scaling effect disappears.

---

## The β trade-off (new)

SFT→DPO on GPT-2, sweeping the DPO divergence parameter. Δℓ is the mean log-probability gap,
a direct measure of how far the policy drifted from its reference.

| β | Ranking acc | Δℓ (drift) | Generated captions |
|---|---|---|---|
| 0.01 | — | very large | `'...........'` — total collapse |
| 0.1 | 56.9% | +4.695 | em-dash and soft-hyphen spam |
| **0.5** | **55.2%** | **+0.857** | **coherent dialogue** |

Sample output at β = 0.5:

> *"You know, it's the weather that really gets you."*
>
> *"I hope you have a good night, darling."*

Not funny — but they are captions. The relationship is monotonic: the less DPO is permitted to
drift from its SFT reference, the more of the SFT training survives. 3.5pp of ranking accuracy
buys a model that can actually write.

### Why the two-stage pipeline is needed at all

Each stage buys exactly one capability:

| | Ranking | Generation |
|---|---|---|
| Base GPT-2 | 51.9% | garbage |
| DPO only | **58.7%** | garbage |
| SFT only | 50.1% | **coherent** |
| SFT→DPO (β=0.5) | 55.2% | **coherent** |

DPO teaches taste without teaching writing. SFT teaches writing without teaching taste. They are
orthogonal, and only the tuned two-stage chain delivers both.

---

## Repo layout

```
data.py                 preference pairs from the ranking split, with the paper's filters
scoring.py              caption log-likelihood, pairwise accuracy, log-prob gap
test_scoring.py         unit tests for the scoring math (brute-force reference)
modeling.py             model/tokenizer loading, dtype and 4-bit decisions
train_sft.py            stage 1 — supervised fine-tuning on winning captions
train_dpo.py            stage 2 — DPO + LoRA, with --init_adapter to chain from SFT
generate_and_judge.py   caption generation + LLM-as-judge evaluation
judge_sanity.py         judge validation against known winner/loser labels
verify_filters.py       confirms the paper's length filters are a no-op on this data
results/                results.json from every run reported above
```

---

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your CUDA
pip install -r requirements.txt
```

Tested on torch 2.13 / transformers 5.15 / trl 1.10 / peft 0.20. Older TRL and transformers
combinations fail on import — see `requirements.txt` for details.

Judging needs an `OPENAI_API_KEY` in a `.env` file at the repo root (see `.env.example`).

---

## Running it

```bash
# verify the scoring math first -- takes 2 seconds, no GPU
python test_scoring.py

# baseline: an untrained model must score near 50%
python run_baseline.py --model gpt2 --split test

# reproduction
python train_dpo.py --model gpt2 --eval_before
python train_dpo.py --model Qwen/Qwen2.5-1.5B-Instruct --load_4bit --eval_before --eval_batch_size 2

# the two-stage extension
python train_sft.py --model gpt2
python train_dpo.py --model gpt2 --init_adapter runs/sft_gpt2/adapter --beta 0.5 \
    --eval_before --no_grad_checkpointing --output_dir runs/sft_dpo_gpt2_b05

# evaluation
python generate_and_judge.py --model gpt2 --adapter runs/sft_dpo_gpt2_b05/adapter --n 100 --swap_positions
python judge_sanity.py
```

---

## Fitting 1.5B into 6 GB

Three things make it work:

**No reference model copy.** DPO normally holds a frozen reference model alongside the policy.
With LoRA, disabling the adapters recovers the reference exactly — so `ref_model=None` costs
nothing instead of a second full copy.

**Chunked log-softmax.** Qwen's vocabulary is ~152k tokens. Computing the float32 log-softmax
across a full batch allocates ~1.2 GB for one throwaway intermediate. `scoring.py` chunks over
the sequence dimension, holding peak usage near 20 MB.

**4-bit NF4 quantization** plus gradient checkpointing, batch size 1 with 16-step accumulation
to reach the paper's effective batch of 16.

---

## Deviations from the paper

- **4-bit quantization** for the 1.5B model. The DPO reference is therefore the quantized base,
  not the full-precision one.
- **`gpt-4o-mini` / `gpt-4o` as judge** rather than `claude-haiku-4-5` (API access). Both were
  validated; see finding 3.
- **No length filtering in practice** — the paper's filters are a no-op on this data, so all
  9,576 training pairs were used.
- **Qwen3-0.6B not run.** The paper's abstract says Qwen2.5-0.6B and its tables say Qwen3-0.6B;
  the middle model does not change any conclusion.
- Newer TRL versions ignore `max_prompt_length` and `warmup_ratio`, so warmup follows the
  library default rather than the paper's 3%.

---

## Limitations

Ranking accuracy on 513 test pairs carries a standard error of ~2.2pp, so differences under
~4pp are not distinguishable. Generation quality is assessed qualitatively and by an LLM judge
shown to have limited discriminative power — the caption-coherence claims rest on direct
inspection, not the judge scores. The β sweep was run at 124M parameters; extending it to 1.5B
is the obvious next step.

---

## Reference

Hessel et al., *Do Androids Laugh at Electric Sheep? Humor "Understanding" Benchmarks from the
New Yorker Caption Contest*, ACL 2023 — the source of the dataset.

Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward
Model*, NeurIPS 2023.
