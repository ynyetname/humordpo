# Caption Humor DPO: Reproduction and Extension

Can a language model learn which New Yorker cartoon caption people found funnier?

This repo reproduces **"Cartoon Caption Humor Quality Assessment and Generation with DPO and LoRA"**
(Flores & Wang, Stanford CS224N) and then pushes past it with experiments the original paper
didn't run. The setup is simple: the model gets a description of a cartoon and two captions,
and has to pick the one that won the human vote. It learns this with **DPO** (Direct Preference
Optimization, a way to train a model directly on "this one is better than that one" pairs) and
**LoRA** (small trainable adapters, so the base model stays frozen).

Everything here runs on a **6 GB laptop GPU** (RTX 3050). No cloud, no cluster.

**The short version:** the biggest win didn't come from training harder. It came from scoring
smarter. Asking the model *"how much more do you like this caption than you did before
training?"* instead of *"how likely is this caption?"* lifts held-out accuracy on every model
I trained. For the best GPT-2 setup that means **62.2% ± 1.1** on the test set across 3 seeds,
against 57.6% ± 0.8 with the paper's scoring (the paper itself reports 58.2%). It also fixes most
of the accuracy you'd otherwise lose by making the model write real captions.

<p align="center">
  <a href="assets/scorer_comparison.png" title="Open full size"><img src="assets/scorer_comparison.png" alt="Log-likelihood vs implicit-reward accuracy for six models on validation and test" width="100%"></a>
  <br><sub>Each row is one trained model. Moving from the hollow circle to the orange dot is the gain from scoring with the reward DPO learns, with no retraining. <i>Click the image to open it full size.</i></sub>
</p>

---

## What this found

**1. The paper's proposed fix doesn't work at the setting it recommends.**

The authors noticed something awkward: DPO makes the model better at *ranking* captions but
wrecks its ability to *write* them. Their suggested fix, left as future work, was to first teach
the model to write (supervised fine-tuning, SFT) and then apply DPO. So I built it. At their
recommended β = 0.1 (β controls how far DPO may pull the model away from where it started), the
model still collapses into repeating the same tokens. It only works at β = 0.5, a setting their
own experiments had ruled out.

**2. Their best-scoring β is the worst choice for writing captions.**

Their β experiments crown β = 0.01 as the winner, with 63.1% ranking accuracy. But ask that model
to write a caption and all you get is a string of periods (`results/generation_eval.json`). They
measured how well the model ranks and never checked whether it could still write, and those two
pull in opposite directions.

**3. The paper scores captions with the wrong number.**

The paper judges a caption by how likely the trained model thinks it is, its log-likelihood
log π(y|x). But that isn't what DPO trains. DPO trains the model to like the winning caption
*more than the original model did*. That quantity is called the **implicit reward**,
log π(y|x) − log π_ref(y|x). It cancels out the base model's built-in taste for certain wordings,
leaving only what training actually taught it. Ranking by the implicit reward beats
log-likelihood in **all 12** model × dataset-split comparisons (up to +8.1 points on validation
and +7.0 on test), and in all 6 seed × split runs of the best setup (+4.5 points on test on
average). Details in [Implicit-reward scoring](#implicit-reward-scoring-new).

**4. The AI judge used to grade generated captions is barely better than a coin toss.**

The paper admits it never checked its judge against people (*"we do not validate the judge
against human raters"*). So I checked it on a question with a known answer: given the real
winning caption and a loser, can the judge pick the winner? `gpt-4o-mini` gets it right
**59.3%** of the time (n = 300, 95% CI [53.8%, 64.9%]), where people agree about 68% of the time,
and `gpt-4o` does no better. That's statistically the same as the 1.5B model it was supposed to
be grading, so the judge is no more reliable than the model it grades.
*(This was measured with an earlier version of `judge_sanity.py` that didn't save its output.
To reproduce it, run `python judge_sanity.py --judge_model gpt-4o-mini`.)*

**Bonus:** the paper's length filters (drop captions over 80 tokens, or pairs more than 30 tokens
apart) remove **zero** examples from this dataset. The longest caption is only 32 tokens. So the
paper's drop from 9,576 to about 9,200 training pairs isn't explained by the filters it describes
(`verify_filters.py`).

---

## Reproduction results

First, the reproduction itself. How often the model picks the human-preferred caption on the test
set (513 pairs), using the paper's own scoring method:

| Model | Paper, before → after DPO | This repo, before → after DPO |
|---|---|---|
| GPT-2 (124M) | 49.6% → 58.2% | 51.9% → **58.5%** |
| Qwen2.5-1.5B-Instruct | 49.6% → 62.1% | 53.6% → **60.0%** |

GPT-2 lands within 0.5 points of the paper. The 1.5B model comes in about 2 points low, most
likely because I had to squeeze it into 6 GB with 4-bit quantization, which affects both the
model being trained and the reference it's compared against. These numbers were re-scored in
December 2026 with newer library versions (`results/eval/`). They differ by one or two caption
pairs from the original runs (58.7% and 60.2%), which comes down to rounding in 16-bit math.

One of the paper's headline claims doesn't hold up here: that DPO helps bigger models more
(+8.6 points at 124M vs +12.5 at 1.5B). I measured +6.6 and +6.4. With 4-bit QLoRA, the
bigger model gains no more than the small one.

---

## Implicit-reward scoring (new)

Here's the core idea in numbers: the same trained models, the same caption pairs, scored two ways.
`logp` is the paper's method. `reward` is the implicit reward, which compares each model against
its starting point. With LoRA that comparison is free: you get the "before" model just by
switching the adapters off, or, for the SFT→DPO models, by loading the frozen copy of the SFT
adapter that training was anchored to.

| Model | Val `logp` | Val `reward` | Test `logp` | Test `reward` |
|---|---|---|---|---|
| GPT-2 DPO (β=0.1) | 60.0% | **63.3%** | 58.1% | **62.8%** |
| GPT-2 SFT→DPO β=0.01 | 57.8% | 58.8% | 60.0% | 61.6% |
| GPT-2 SFT→DPO β=0.1 | 57.0% | 61.9% | 57.1% | 61.8% |
| GPT-2 SFT→DPO β=0.5 | 52.3% | 60.4% | 55.9% | 62.0% |
| Qwen-1.5B DPO (β=0.1) | 54.8% | 57.6% | 60.0% | 61.0% |
| Qwen-1.5B SFT→DPO β=0.5 | 55.8% | 58.6% | 55.9% | **63.0%** |

A fair warning about reading this table: with about 510 pairs per split, each number has a 95%
confidence interval of roughly ±4.3 points (stored in `results/eval/*.json`), so any single row
on its own isn't conclusive. What matters is that the reward scorer wins in *every* row, on
*both* splits. I also didn't go looking for it on the test set. It's DPO's own training
objective, so it was the obvious thing to try first. The best model by validation is GPT-2 DPO
(63.3% validation, 62.8% test).

### Retrained GPT-2 (Dec 2026)

While digging through the training code I found and fixed two problems in `train_dpo.py`.
Captions were being fed to training without a leading space, so the model learned one version of
each caption's first word (`He`) and was then tested on another (`ĠHe`), and quotation marks got
glued onto the prompt's colon. The paper's 3% learning-rate warmup was also being silently
dropped. On top of the fixes I tried one idea of my own: adding the dataset's "what's unusual
about this cartoon" description to the prompt (`--use_uncanny`).

| Run | Val `logp` | Val `reward` | Test `logp` | Test `reward` |
|---|---|---|---|---|
| original model | 60.0% | 63.3% | 58.1% | 62.8% |
| + tokenization fix and warmup | 58.8% | 64.7% | 58.5% | 61.8% |
| + `--use_uncanny` | 60.6% | **65.7%** | 58.5% | **62.0%** [57.7, 66.1] |

Neither change moves accuracy by more than the noise. The fixes are still worth having,
because they make training and testing see the same text. The best model by validation is GPT-2
with the uncanny description and reward scoring (`results/gpt2_dpo_v2.json`,
`results/gpt2_dpo_uncanny.json`).

### Seed robustness

A single training run can get lucky, so I retrained that best setup from scratch three times with
different random seeds (`results/gpt2_dpo_uncanny{,_s1,_s2}.json`):

<p align="center">
  <a href="assets/seed_robustness.png" title="Open full size"><img src="assets/seed_robustness.png" alt="Per-seed accuracy for both scorers on validation and test" width="100%"></a>
  <br><sub>Three independent training runs. The runs land close together, and the gap between the two scoring methods is much bigger than the run-to-run wobble. <i>Click the image to open it full size.</i></sub>
</p>

| Scoring | Val (seeds 42 / 1 / 2) | Test (seeds 42 / 1 / 2) | Test average ± std |
|---|---|---|---|
| `logp` | 60.6 / 58.8 / 60.0 | 58.5 / 56.9 / 57.5 | 57.6% ± 0.8 |
| `reward` | 65.7 / 65.5 / 62.5 | 62.0 / 61.2 / 63.4 | **62.2% ± 1.1** |

The runs only vary by about a point from each other, far less than the gap between the two
scoring methods. The reward scorer wins in all 6 seed × split cases, by 4.5 points on test on
average. That puts the model about 6 points short of the roughly 68% agreement people reach on
this task.

---

## The β trade-off (new)

This is the SFT→DPO pipeline on GPT-2 at three values of β. A small β lets DPO drag the model far
from its SFT starting point; a large β keeps it close. Δℓ in the table is the average gap in
log-probability between the winning and losing caption on test, a rough measure of how far the
model has drifted.

<p align="center">
  <a href="assets/beta_tradeoff.png" title="Open full size"><img src="assets/beta_tradeoff.png" alt="Test accuracy against beta for both scorers, with generation behaviour at each beta" width="100%"></a>
  <br><sub>Only β = 0.5 still writes real captions. Under the paper's scoring it looks like the worst ranker; under the implicit reward all three are within 0.4 points. <i>Click the image to open it full size.</i></sub>
</p>

| β | Test accuracy (`logp`) | Test accuracy (`reward`) | Δℓ | What it writes |
|---|---|---|---|---|
| 0.01 | 60.0% | 61.6% | +26.35 | `'...........'`, total collapse |
| 0.1 | 57.1% | 61.8% | +4.64 | em-dashes and soft-hyphen spam |
| **0.5** | 55.9% | **62.0%** | **+0.78** | **coherent dialogue** |

Here's what the β = 0.5 model actually writes:

> *"You know, it's the weather that really gets you."*
>
> *"I hope you have a good night, darling."*

Not funny, but they are real captions. The pattern is consistent: the less DPO is allowed to
drift from the SFT model, the more of its writing ability survives. Under the paper's scoring,
keeping that ability seems to cost about 3 points of ranking accuracy. Under the implicit reward
it costs **nothing**: all three β values land within 0.4 points of each other, so the model that
can write is just as good at ranking.

### Why the two-stage pipeline is needed at all

Each training stage teaches exactly one skill:

| | Ranking (`logp`) | Ranking (`reward`) | Writing |
|---|---|---|---|
| Base GPT-2 | 51.9% | — | gibberish |
| DPO only | 58.5% | **62.8%** | gibberish |
| SFT only | 50.1% | — | **coherent** |
| SFT→DPO (β=0.5) | 55.9% | 62.0% | **coherent** |

DPO teaches taste without teaching writing. SFT teaches writing without teaching taste. Only the
two together, with β set right, give you a model that can do both.

---

## Features

- **Data**: caption preference pairs from the dataset's `ranking` split, the paper's length
  filters, and an optional "what's unusual" description in the prompt (`--use_uncanny`).
- **Training**: LoRA SFT (`train_sft.py`) and LoRA DPO (`train_dpo.py`), which chain together via
  `--init_adapter`. 4-bit QLoRA for models of 1B parameters and up. The paper's hyperparameters
  are the defaults.
- **Ranking evaluation**: both scoring methods (`logp` and `reward`), 95% confidence intervals on
  every number, and automatic choice of the right reference model (`run_baseline.py`).
- **Generation evaluation**: batched caption writing plus an OpenAI judge that compares two
  captions, with an option to shuffle which one it sees first (`generate_and_judge.py`).
- **Judge check**: measures how often the judge picks the known winner, with a confidence
  interval (`judge_sanity.py`).
- **Tests**: checks the scoring math against a slow, obviously correct version, and runs the
  reward scorer end to end on a tiny random GPT-2 (`test_scoring.py`, pytest, CPU only).

---

## What's in the repo

```
data.py                 builds caption preference pairs from the ranking split, with the paper's filters
scoring.py              caption scoring: log-likelihood and implicit reward, with confidence intervals
test_scoring.py         pytest suite for the scoring math and the reward scorer
modeling.py             loads models and tokenizers: precision, 4-bit, LoRA adapters, DPO reference
train_sft.py            stage 1: teach the model to write, using the winning captions
train_dpo.py            stage 2: DPO + LoRA, with --init_adapter to start from the SFT model
run_baseline.py         scores any model or adapter on any split, with either scoring method
generate_and_judge.py   writes captions and has an AI judge compare them with the human winner
judge_sanity.py         checks the AI judge against known winner/loser pairs
verify_filters.py       shows the paper's length filters remove nothing from this data
mk_fig.py               rebuilds the README charts in assets/ from results/
results/                results.json from every training run reported above
results/eval/           re-scored validation and test results (both scorers) for every model
HUMORDPO_OVERVIEW.md    architecture, data flow and design decisions
```

---

## Setup

```bash
conda create -n humordpo python=3.12 -y && conda activate humordpo
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your CUDA version
pip install -r requirements.txt
```

The original runs used torch 2.13, transformers 5.15, trl 1.10 and peft 0.20. Everything has since
been re-checked on torch 2.14.1, transformers 5.27.1, trl 1.20.0 and peft 0.22.0. Older
combinations of TRL and transformers fail on import, so stick to these or newer.

The AI judge needs an `OPENAI_API_KEY` in a `.env` file at the repo root (see `.env.example`).

---

## Running it

```bash
# check the scoring math first: about 25 seconds, no GPU needed
python -m pytest -q test_scoring.py

# sanity check: an untrained model should score close to 50% (a coin flip)
python run_baseline.py --model gpt2 --split test

# reproduce the paper
python train_dpo.py --model gpt2 --eval_before
python train_dpo.py --model Qwen/Qwen2.5-1.5B-Instruct --load_4bit --eval_before --eval_batch_size 2

# the two-stage extension: SFT first, then DPO on top
python train_sft.py --model gpt2
python train_dpo.py --model gpt2 --init_adapter runs/sft_gpt2/adapter --beta 0.5 \
    --eval_before --no_grad_checkpointing --output_dir runs/sft_dpo_gpt2_b05

# score a trained model both ways
python run_baseline.py --model gpt2 --adapter runs/sft_dpo_gpt2_b05/adapter \
    --split validation --scorers logp reward --out runs/eval/sft_dpo_gpt2_b05_validation.json

# write captions and judge them (calls the OpenAI API, which costs money)
python generate_and_judge.py --model gpt2 --adapter runs/sft_dpo_gpt2_b05/adapter --n 100 --swap_positions
python judge_sanity.py --judge_model gpt-4o-mini
```

After training, `train_dpo.py` reports both scores: `*_post` is the paper's method and
`*_post_reward` is the implicit reward.

---

## Fitting 1.5B into 6 GB

A 1.5-billion-parameter model doesn't normally fit DPO training on a 6 GB card. Three tricks make
it work:

**No second copy of the model.** DPO normally keeps a frozen "before" copy of the model next to
the one being trained. With LoRA, switching the adapters off gives you that "before" model
exactly, so there's no second copy to store. The same trick makes the implicit-reward scorer free
at evaluation time.

**Computing probabilities in slices.** Qwen has a vocabulary of about 152,000 tokens. Working out
the probability of every token for a whole batch at once briefly needs about 1.2 GB, just for one
throwaway intermediate result. `scoring.py` works through the sequence a slice at a time, which
keeps that under about 20 MB.

**4-bit weights** (NF4 quantization), plus gradient checkpointing, a batch size of 1, and
gradients accumulated over 16 steps to match the paper's effective batch size of 16.

---

## Deviations from the paper

- **4-bit quantization** for the 1.5B model. That means the DPO reference is the quantized base
  model, not the full-precision one.
- **`gpt-4o-mini` and `gpt-4o` as judges**, instead of the paper's `claude-haiku-4-5`, because
  of API access. Both were checked; see finding 4.
- **No length filtering in practice.** The paper's filters remove nothing from this data, so all
  9,576 training pairs were used.
- **Qwen3-0.6B was not run.** The paper's abstract says Qwen2.5-0.6B while its tables say
  Qwen3-0.6B, and a mid-sized model wouldn't change any conclusion here.
- **Warmup.** The original runs had no learning-rate warmup, because transformers 5 silently
  dropped the `warmup_ratio` setting. New runs restore the paper's 3% through `warmup_steps=0.03`.

---

## Limitations

With about 510 caption pairs per split, each accuracy number has a standard error of about 2.2
points, so two numbers less than ~4 points apart can't really be told apart. Caption quality is
judged by reading the outputs and by an AI judge that, as shown above, isn't very discerning, so
the claims about coherent captions rest on reading them, not on the judge's scores. The β sweep
was only run on the 124M GPT-2. Only the best GPT-2 setup was run with 3 seeds; everything else
uses a single seed (42).

---

## Future improvements

- Retrain Qwen-1.5B with the tokenization fix and 3% warmup, then repeat the β sweep at 1.5B.
- Run more seeds for the β sweep and the Qwen models, and add a paired significance test (McNemar).
- Re-run `judge_sanity.py` with its output saved, so finding 4 has a file behind it.
- Try LoRA on all linear layers, and a chat-style prompt for the Instruct model.
- Have people rate a small sample of generated captions, since the AI judge is close to chance.

---

## References

Hessel et al., *Do Androids Laugh at Electric Sheep? Humor "Understanding" Benchmarks from the
New Yorker Caption Contest*, ACL 2023 (the source of the dataset).

Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward
Model*, NeurIPS 2023.
