from __future__ import annotations
import argparse
from dataclasses import dataclass
from datasets import Dataset, load_dataset

# Kept verbatim (including the double period): every saved adapter was trained on it.
PROMPT_TEMPLATE = (
    "You are writing captions for The New Yorker Caption Contest.\n"
    "Write a single New Yorker-style cartoon caption in <= 25 words. Avoid explaining the joke. Output only the caption..\n"
    "Cartoon description: {description}\n"
    "Caption:"
)

DATASET_NAME = "jmhessel/newyorker_caption_contest"
CONFIG = "ranking"

KEEP_COLUMNS = {
    "caption_choices",
    "label",
    "image_description",
    "image_uncanny_description",
    "contest_number",
    "instance_id",
}


@dataclass
class FilterConfig:
    """Paper's length filters: per-caption token cap and max chosen/rejected gap."""
    max_caption_tokens: int = 80
    max_len_diff: int = 30


def normalize_caption(text: str) -> str:
    return " ".join(text.split())


def build_description(example: dict, use_uncanny: bool = False) -> str:
    description = normalize_caption(example["image_description"])
    if use_uncanny and example.get("image_uncanny_description"):
        uncanny = normalize_caption(example["image_uncanny_description"])
        description = f"{description.rstrip('.')}. {uncanny}"
    return description


def build_prompt(example: dict, use_uncanny: bool = False) -> str:
    return PROMPT_TEMPLATE.format(description=build_description(example, use_uncanny))


def example_to_pair(example: dict, use_uncanny: bool = False) -> dict:
    """One ranking example -> {prompt, chosen, rejected}; 'label' names the human-preferred caption."""
    choices = example["caption_choices"]
    assert len(choices) == 2, f"expected 2 choices, got {len(choices)}"
    winner = 0 if example["label"].strip().upper() == "A" else 1
    return {
        "prompt": build_prompt(example, use_uncanny),
        "description": build_description(example, use_uncanny),
        "chosen": normalize_caption(choices[winner]),
        "rejected": normalize_caption(choices[1 - winner]),
        "contest_number": example.get("contest_number"),
        "instance_id": example.get("instance_id"),
    }


def passes_filters(pair: dict, tokenizer, cfg: FilterConfig) -> bool:
    n_chosen = len(tokenizer(pair["chosen"], add_special_tokens=False)["input_ids"])
    n_rejected = len(tokenizer(pair["rejected"], add_special_tokens=False)["input_ids"])
    return (max(n_chosen, n_rejected) <= cfg.max_caption_tokens
            and abs(n_chosen - n_rejected) <= cfg.max_len_diff)


def load_raw(split: str) -> Dataset:
    """Text-only columns of the ranking split."""
    try:
        raw = load_dataset(DATASET_NAME, CONFIG, split=split)
    except Exception:
        raw = load_dataset(DATASET_NAME, CONFIG, split=split, trust_remote_code=True)
    drop = [c for c in raw.column_names if c not in KEEP_COLUMNS]
    return raw.remove_columns(drop) if drop else raw


def load_pairs(
    split: str,
    tokenizer=None,
    cfg: FilterConfig | None = None,
    apply_filter: bool = True,
    use_uncanny: bool = False,
) -> Dataset:
    cfg = cfg or FilterConfig()
    pairs = [example_to_pair(ex, use_uncanny) for ex in load_raw(split)]
    n_before = len(pairs)
    if apply_filter:
        if tokenizer is None:
            raise ValueError("apply_filter=True requires a tokenizer")
        pairs = [p for p in pairs if passes_filters(p, tokenizer, cfg)]
    print(f"[{split}] {n_before} raw pairs -> {len(pairs)} kept "
          f"({'filtered' if apply_filter else 'unfiltered'})")
    return Dataset.from_list(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--show", type=int, default=2, help="print N example pairs")
    ap.add_argument("--use_uncanny", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    train = load_pairs("train", tokenizer=tok, use_uncanny=args.use_uncanny)
    val = load_pairs("validation", apply_filter=False)
    test = load_pairs("test", apply_filter=False)
    print(f"train {len(train)} | val {len(val)} | test {len(test)}\n")

    for ex in train.select(range(min(args.show, len(train)))):
        print(ex["prompt"])
        print(f"  CHOSEN  : {ex['chosen']}")
        print(f"  REJECTED: {ex['rejected']}\n")


if __name__ == "__main__":
    main()
