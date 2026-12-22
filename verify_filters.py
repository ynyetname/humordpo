"""Checks how many training pairs the paper's length filters actually remove."""
import statistics
from transformers import AutoTokenizer
from data import FilterConfig, example_to_pair, load_raw


def main() -> None:
    cfg = FilterConfig()
    tok = AutoTokenizer.from_pretrained("gpt2")
    pairs = [example_to_pair(ex) for ex in load_raw("train")]
    lens = [(len(tok(p["chosen"], add_special_tokens=False)["input_ids"]),
             len(tok(p["rejected"], add_special_tokens=False)["input_ids"])) for p in pairs]
    flat = sorted(x for ab in lens for x in ab)
    diffs = sorted(abs(a - b) for a, b in lens)

    print(f"pairs: {len(pairs)}")
    print(f"caption tokens  -> median {statistics.median(flat)} | "
          f"p99 {flat[int(0.99 * len(flat))]} | max {flat[-1]}")
    print(f"pair length gap -> median {statistics.median(diffs)} | "
          f"p99 {diffs[int(0.99 * len(diffs))]} | max {diffs[-1]}")
    print(f"dropped by {cfg.max_caption_tokens}-token cap:",
          sum(max(a, b) > cfg.max_caption_tokens for a, b in lens))
    print(f"dropped by {cfg.max_len_diff}-token gap:",
          sum(abs(a - b) > cfg.max_len_diff for a, b in lens))


if __name__ == "__main__":
    main()
