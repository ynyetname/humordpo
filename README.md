# Caption Humor DPO — Reproduction and Extension

A reproduction of **"Cartoon Caption Humor Quality Assessment and Generation with DPO and LoRA"**
(Flores & Wang, Stanford CS224N) on the New Yorker Caption Contest dataset, plus experiments
the original paper did not run.

Everything here trains on a **6 GB laptop GPU** (RTX 3050).

**Headline:** scoring captions with the DPO *implicit reward* instead of the paper's raw
log-likelihood raises held-out ranking accuracy on every trained model. The best
validation-selected GPT-2 config scores **62.2% ± 1.1** on test over 3 seeds, against
57.6% ± 0.8 under the paper's metric (paper: 58.2%). It also removes most of the ranking
cost of the SFT→DPO pipeline.

<p align="center">
  <a href="assets/scorer_comparison.png" title="Open full size"><img src="assets/scorer_comparison.png" alt="Log-likelihood vs implicit-reward accuracy for six models on validation and test" width="100%"></a>
  <br><sub>Each row is one trained model. Moving from the light dot to the dark dot is the gain from scoring with the reward DPO learns, with no retraining. <i>Click the image to open it full size.</i></sub>
</p>

---

## What this found

**1. The paper's proposed fix doesn't work at the hyperparameters it recommends.**

The authors observed that DPO improves caption *ranking* but destroys caption *generation*,
and proposed a two-stage SFT→DPO pipeline as future work. I ran it. At their recommended
β = 0.1 the model still collapses into token repetition. It only works at β = 0.5, a
setting their own ablation rejects.

**2. Their best-scoring β is the worst possible choice for generation.**

Their β ablation reports β = 0.01 as the top performer (63.1% ranking accuracy). Measured on
generation, β = 0.01 produces a model that emits nothing but strings of periods
(`results/generation_eval.json`). Their ablation measured one axis; the other axis moves in
the opposite direction.

**3. The paper ranks with the wrong quantity.**

The paper scores a caption by the policy's log-likelihood, log π(y|x). DPO doesn't optimize
that. It optimizes the *implicit reward* log π(y|x) − log π_ref(y|x), which cancels the
base model's prior over caption wording. Ranking by the implicit reward beats log-likelihood
in **all 12** adapter × split comparisons, by up to +8.1pp on validation and +7.0pp on test,
and in all 6 seed × split runs of the best config (+4.5pp mean on test).
See [Implicit-reward scoring](#implicit-reward-scoring-new).

**4. The LLM judge used to evaluate generation cannot reliably do the task.**

The paper's limitations note *"we do not validate the judge against human raters."* I validated
it. Asked to pick the contest winner from a winner/loser pair (a task with a known answer),
`gpt-4o-mini` scores **59.3%** (n = 300, 95% CI [53.8%, 64.9%]) where humans reach ~68%.
`gpt-4o` scores identically. That is statistically indistinguishable from the 1.5B model being
graded, so the generation evaluation rests on an instrument no better than its subject.
*(Measured with an earlier version of `judge_sanity.py` that didn't save its output;
rerun with `python judge_sanity.py --judge_model gpt-4o-mini` to reproduce.)*

**Bonus:** the paper's stated length filters (80-token cap, 30-token pair gap) remove **zero**
examples from the released `ranking` split. The longest caption is 32 tokens. Their reported
drop from 9,576 to ~9,200 pairs is unexplained by the filters they describe (`verify_filters.py`).

---

## Reproduction results

Pairwise preference accuracy on the test split (n = 513), paper's log-likelihood metric.

| Model | Paper pre → post | This repo pre → post |
|---|---|---|
| GPT-2 (124M) | 49.6% → 58.2% | 51.9% → **58.5%** |
| Qwen2.5-1.5B-Instruct | 49.6% → 62.1% | 53.6% → **60.0%** |

GPT-2 reproduces within 0.5pp. The 1.5B lands ~2pp low, most likely because 4-bit quantization
was required to fit the model in 6 GB, so both the policy and its reference are quantized.
Numbers were re-scored in Dec 2026 with newer library versions (`results/eval/`). They move by
±1–2 pairs against the original runs (58.7%, 60.2%) because of bf16 padding numerics.

The paper's claim that DPO gains *scale with model capacity* (+8.6pp at 124M vs +12.5pp at
1.5B) **does not replicate here**: gains were +6.6pp and +6.4pp. Under 4-bit QLoRA the
capacity-scaling effect disappears.

---

## Implicit-reward scoring (new)

Same adapters, same pairs, two scorers. `logp` is the paper's metric; `reward` uses the DPO
reference, which costs nothing with LoRA: the base model with adapters disabled, or, for
SFT→DPO, the frozen copy of the SFT adapter that TRL trains against.

| Adapter | Val `logp` | Val `reward` | Test `logp` | Test `reward` |
|---|---|---|---|---|
| GPT-2 DPO (β=0.1) | 60.0% | **63.3%** | 58.1% | **62.8%** |
| GPT-2 SFT→DPO β=0.01 | 57.8% | 58.8% | 60.0% | 61.6% |
| GPT-2 SFT→DPO β=0.1 | 57.0% | 61.9% | 57.1% | 61.8% |
| GPT-2 SFT→DPO β=0.5 | 52.3% | 60.4% | 55.9% | 62.0% |
| Qwen-1.5B DPO (β=0.1) | 54.8% | 57.6% | 60.0% | 61.0% |
| Qwen-1.5B SFT→DPO β=0.5 | 55.8% | 58.6% | 55.9% | **63.0%** |

Each number has a 95% Wilson CI of about ±4.3pp (stored in `results/eval/*.json`), so
single-cell differences are not significant on their own. The consistency is the point: the
reward scorer wins in every row, on both splits. The scorer was fixed in advance because it
is DPO's own objective, not tuned on test. The best model by validation is GPT-2 DPO
(63.3% val → 62.8% test).

### Retrained GPT-2 (Dec 2026)

Two fixes went into `train_dpo.py`. Captions now get a leading space, as at evaluation time.
Previously the first caption token differed between training (`He`) and scoring (`ĠHe`),
and quotes merged into the prompt's `:`. The paper's 3% warmup is also restored. I also
tried appending the dataset's "what's unusual" description to the prompt (`--use_uncanny`).

| Run | Val `logp` | Val `reward` | Test `logp` | Test `reward` |
|---|---|---|---|---|
| original adapter | 60.0% | 63.3% | 58.1% | 62.8% |
| + tokenization fix, warmup | 58.8% | 64.7% | 58.5% | 61.8% |
| + `--use_uncanny` | 60.6% | **65.7%** | 58.5% | **62.0%** [57.7, 66.1] |

Neither change moves accuracy beyond the noise. The best model by validation is GPT-2 +
uncanny + reward scoring (`results/gpt2_dpo_v2.json`, `results/gpt2_dpo_uncanny.json`).

### Seed robustness

The best config re-trained at three seeds (`results/gpt2_dpo_uncanny{,_s1,_s2}.json`):

<p align="center">
  <a href="assets/seed_robustness.png" title="Open full size"><img src="assets/seed_robustness.png" alt="Per-seed accuracy for both scorers on validation and test" width="100%"></a>
  <br><sub>Three independent training runs. The runs land close together, and the gap between the two scoring methods is much bigger than the run-to-run wobble. <i>Click the image to open it full size.</i></sub>
</p>

| Scorer | Val (seeds 42 / 1 / 2) | Test (seeds 42 / 1 / 2) | Test mean ± std |
|---|---|---|---|
| `logp` | 60.6 / 58.8 / 60.0 | 58.5 / 56.9 / 57.5 | 57.6% ± 0.8 |
| `reward` | 65.7 / 65.5 / 62.5 | 62.0 / 61.2 / 63.4 | **62.2% ± 1.1** |

Seed-to-seed spread (~1pp) is far smaller than the scorer gap. `reward` wins in all 6
seed × split cases, by +4.5pp on test on average. That sits about 6pp below the ~68%
agreement humans reach on this task.

---

## The β trade-off (new)

SFT→DPO on GPT-2, sweeping the DPO divergence parameter. Δℓ is the mean chosen − rejected
log-probability gap on test. It grows with how far DPO is allowed to drift from its reference.

<p align="center">
  <a href="assets/beta_tradeoff.png" title="Open full size"><img src="assets/beta_tradeoff.png" alt="Test accuracy against beta for both scorers, with generation behaviour at each beta" width="100%"></a>
  <br><sub>Only β = 0.5 still writes real captions. Under the paper's scoring it looks like the worst ranker; under the implicit reward all three are within 0.4 points. <i>Click the image to open it full size.</i></sub>
</p>

| β | Test acc (`logp`) | Test acc (`reward`) | Δℓ | Generated captions |
|---|---|---|---|---|
| 0.01 | 60.0% | 61.6% | +26.35 | `'...........'`, total collapse |
| 0.1 | 57.1% | 61.8% | +4.64 | em-dash and soft-hyphen spam |
| **0.5** | 55.9% | **62.0%** | **+0.78** | **coherent dialogue** |

Sample output at β = 0.5:

> *"You know, it's the weather that really gets you."*
>
> *"I hope you have a good night, darling."*

Not funny, but they are captions. The relationship is monotonic: the less DPO is permitted to
drift from its SFT reference, the more of the SFT training survives. Under the paper's metric,
β = 0.5 costs ~3pp of ranking accuracy. Under the implicit reward it costs **nothing**: all
three β values land within 0.4pp, so the coherent model is also a competitive ranker.

### Why the two-stage pipeline is needed at all

Each stage buys exactly one capability:

| | Ranking (`logp`) | Ranking (`reward`) | Generation |
|---|---|---|---|
| Base GPT-2 | 51.9% | — | garbage |
| DPO only | 58.5% | **62.8%** | garbage |
| SFT only | 50.1% | — | **coherent** |
| SFT→DPO (β=0.5) | 55.9% | 62.0% | **coherent** |

DPO teaches taste without teaching writing. SFT teaches writing without teaching taste. Only
the tuned two-stage chain delivers both.

---

## Features

- **Data**: preference pairs from the `ranking` split with the paper's length filters, plus an
  optional "what's unusual" description in the prompt (`--use_uncanny`).
- **Training**: LoRA SFT (`train_sft.py`) and LoRA DPO (`train_dpo.py`), chainable via
  `--init_adapter`. 4-bit NF4 QLoRA for 1B+ models. Paper hyperparameters as defaults.
- **Ranking evaluation**: masked caption log-likelihood, `logp` and `reward` scorers,
  Wilson 95% CIs, automatic DPO reference selection (`run_baseline.py`).
- **Generation evaluation**: batched sampling plus an OpenAI pairwise judge with optional
  position randomization (`generate_and_judge.py`).
- **Judge validation**: judge accuracy on known winner/loser pairs, with a CI (`judge_sanity.py`).
- **Tests**: brute-force checks of the scoring math and an end-to-end check of the reward
  scorer on a tiny random GPT-2 (`test_scoring.py`, pytest, CPU only).

---

## Repo layout

```
data.py                 preference pairs from the ranking split, with the paper's filters
scoring.py              caption log-likelihood, logp / implicit-reward scorers, Wilson CIs
test_scoring.py         pytest suite for the scoring math and reward scorer
modeling.py             model/tokenizer loading, dtype and 4-bit, DPO reference adapter
train_sft.py            stage 1: supervised fine-tuning on winning captions
train_dpo.py            stage 2: DPO + LoRA, with --init_adapter to chain from SFT
run_baseline.py         score a base model or adapter on any split, either scorer
generate_and_judge.py   caption generation + LLM-as-judge evaluation
judge_sanity.py         judge validation against known winner/loser labels
verify_filters.py       confirms the paper's length filters are a no-op on this data
mk_fig.py               rebuilds the README charts in assets/ from results/
results/                results.json from every training run reported above
results/eval/           re-scored val/test results (logp + reward) for every adapter
HUMORDPO_OVERVIEW.md    architecture, data flow, design decisions
```

---

## Setup

```bash
conda create -n humordpo python=3.12 -y && conda activate humordpo
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your CUDA
pip install -r requirements.txt
```

Original runs used torch 2.13 / transformers 5.15 / trl 1.10 / peft 0.20. Everything was
re-verified on torch 2.14.1 / transformers 5.27.1 / trl 1.20.0 / peft 0.22.0. Older TRL and
transformers combinations fail on import.

Judging needs an `OPENAI_API_KEY` in a `.env` file at the repo root (see `.env.example`).

---

## Running it

```bash
# verify the scoring math first: ~25 seconds, no GPU
python -m pytest -q test_scoring.py

# baseline: an untrained model must score near 50%
python run_baseline.py --model gpt2 --split test

# reproduction
python train_dpo.py --model gpt2 --eval_before
python train_dpo.py --model Qwen/Qwen2.5-1.5B-Instruct --load_4bit --eval_before --eval_batch_size 2

# the two-stage extension
python train_sft.py --model gpt2
python train_dpo.py --model gpt2 --init_adapter runs/sft_gpt2/adapter --beta 0.5 \
    --eval_before --no_grad_checkpointing --output_dir runs/sft_dpo_gpt2_b05

# ranking evaluation with both scorers
python run_baseline.py --model gpt2 --adapter runs/sft_dpo_gpt2_b05/adapter \
    --split validation --scorers logp reward --out runs/eval/sft_dpo_gpt2_b05_validation.json

# generation + judge (calls the OpenAI API)
python generate_and_judge.py --model gpt2 --adapter runs/sft_dpo_gpt2_b05/adapter --n 100 --swap_positions
python judge_sanity.py --judge_model gpt-4o-mini
```

`train_dpo.py` reports both scorers after training (`*_post` = `logp`, `*_post_reward` = `reward`).

---

## Fitting 1.5B into 6 GB

Three things make it work:

**No reference model copy.** DPO normally holds a frozen reference model alongside the policy.
With LoRA, disabling the adapters recovers the reference exactly, so `ref_model=None` costs
nothing instead of a second full copy. The same trick makes the implicit-reward scorer free at
evaluation time.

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
  validated; see finding 4.
- **No length filtering in practice.** The paper's filters are a no-op on this data, so all
  9,576 training pairs were used.
- **Qwen3-0.6B not run.** The paper's abstract says Qwen2.5-0.6B and its tables say Qwen3-0.6B;
  the middle model does not change any conclusion.
- **Warmup.** The original runs used the library default (no warmup), because transformers 5
  silently dropped `warmup_ratio`. New runs pass the paper's 3% as `warmup_steps=0.03`.

---

## Limitations

Ranking accuracy on ~510 pairs carries a standard error of ~2.2pp, so differences under ~4pp
between two numbers are not distinguishable. Generation quality is assessed qualitatively and by
an LLM judge shown to have limited discriminative power. The caption-coherence claims rest on
direct inspection, not the judge scores. The β sweep was run at 124M parameters. Only the best
GPT-2 config has 3 seeds; every other result uses one seed (42).

---

## Future improvements

- Retrain Qwen-1.5B with the DPO tokenization fix and 3% warmup, then repeat the β sweep at 1.5B.
- Seeds for the β sweep and Qwen runs, plus a paired per-pair significance test (McNemar).
- Re-run `judge_sanity.py` with saved outputs to back finding 4 with a committed file.
- Larger LoRA targets (all linear layers) and a chat-template prompt for the Instruct model.
- Human evaluation of a small generation sample, since the LLM judge is near chance.

---

## Reference

Hessel et al., *Do Androids Laugh at Electric Sheep? Humor "Understanding" Benchmarks from the
New Yorker Caption Contest*, ACL 2023 (the source of the dataset).

Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward
Model*, NeurIPS 2023.
