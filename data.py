from __future__ import annotations
import argparse
from dataclasses import dataclass
from datasets import Dataset, load_dataset

PROMPT_TEMPLATE = (
    "You are writing captions for The New Yorker Caption Contest.\n"
    "Write a single New Yorker-style cartoon caption in <= 25 words. Avoid explaining the joke. Output only the caption..\n"
    "Cartoon description: {description}\n"
    "Caption:"
)

DATASET_NAME = "jmhessel/newyorker_caption_contest"
CONFIG = "ranking"

@dataclass
class FilterConfig:
    max_caption_tokens: int=80
    max_len_diff: int=30
"""this above is tuned in such a way so that the model's likelihood cannot be influenced by the caption length"""
def normalize_caption(text: str) -> str:
    return " ".join(text.split()).strip()

def build_prompt(example: dict, use_uncanny: bool=False) -> str:
    description=normalize_caption(example["image_description"])
    if use_uncanny and example.get("image_uncanny_description"):
        description=f"{description} {normalize_caption(example['image_uncanny_description'])}"
    return PROMPT_TEMPLATE.format(description=description)

def example_to_pair(example: dict, use_uncanny: bool=False) -> dict:
    """Convert one ranking example into a preference pair.
    'caption_choices' contains two captions, and 'label' ('A' or 'B')
    tells us which caption was preferred by humans (the winning caption).
"""
    choices=example["caption_choices"]
    assert len(choices) == 2, f"expected 2 choices, got {len(choices)}"
    label=example["label"].strip().upper()
    winner_idx=0 if label=="A" else 1
    loser_idx=1-winner_idx
    
    return {
        "prompt": build_prompt(example, use_uncanny=use_uncanny),
        "chosen": normalize_caption(choices[winner_idx]),
        "rejected": normalize_caption(choices[loser_idx]),
        "contest_number": example.get("contest_number"),
        "instance_id": example.get("instance_id"),
    }
    
def passes_filters(pair: dict, tokenizer, cfg: FilterConfig) -> bool:
    """Remove captions that are too long or pairs where the two captions differ
    too much in length.

    This helps keep the comparison fair, since the model's score can be
    affected by caption length. We want it to focus on which caption is
    better or funnier, not simply which one is longer.
"""
    n_chosen = len(tokenizer(pair["chosen"], add_special_tokens=False)["input_ids"])
    n_rejected = len(tokenizer(pair["rejected"], add_special_tokens=False)["input_ids"])
 
    if max(n_chosen, n_rejected) > cfg.max_caption_tokens:
        return False
    if abs(n_chosen - n_rejected) > cfg.max_len_diff:
        return False
    return True
 
 
KEEP_COLUMNS = {
    "caption_choices",
    "label",
    "image_description",
    "image_uncanny_description",
    "contest_number",
    "instance_id",
}

def _load_raw(split: str):
    """Loading  the ranking split using only the text data."""
    try:
        raw=load_dataset(DATASET_NAME, CONFIG, split=split)
    except Exception:
        raw=load_dataset(DATASET_NAME, CONFIG, split=split, trust_remote_code=True)
    drop=[c for c in raw.column_names if c not in KEEP_COLUMNS]
    if drop:
        raw=raw.remove_columns(drop)
    return raw

def load_pairs(
    split: str, tokenizer=None, cfg: FilterConfig | None=None,apply_filter: bool=True, use_uncanny: bool=False,) -> Dataset:
    """Load a dataset split and prepare it with prompt, chosen, and rejected columns."""
    cfg=cfg or FilterConfig()
    raw=_load_raw(split)
    pairs=[example_to_pair(ex, use_uncanny=use_uncanny) for ex in raw]
    n_before=len(pairs)
    if apply_filter:
        if tokenizer is None:
            raise ValueError("apply.filter=True rquires a tokenizer")
        pairs=[p for p in pairs if passes_filters(p, tokenizer, cfg)]
    print(
        f"[{split}] {n_before} raw pairs -> {len(pairs)} kept"
        f"({'filtered' if apply_filter else 'unfiltered'})"
    )
    return Dataset.from_list(pairs)
    
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--show", type=int, default=2, help="print N example pairs")
    args = ap.parse_args()
    
    from transformers import AutoTokenizer
    
    tok=AutoTokenizer.from_pretrained(args.tokenizer)
    
    train = load_pairs("train", tokenizer=tok, apply_filter=True)
    val = load_pairs("validation", apply_filter=False)
    test = load_pairs("test", apply_filter=False)

    print(f"Got: train {len(train)} filtered, val {len(val)}, test {len(test)}\n")

    for i in range(min(args.show, len(train))):
        ex = train[i]
        print(ex["prompt"])
        print(f"\n CHOSEN  : {ex['chosen']}")
        print(f"REJECTED: {ex['rejected']}")

if __name__ == "__main__":
    main()

