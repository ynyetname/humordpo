"""Validates the LLM judge on test pairs with a known human winner (humans agree ~68%)."""
import argparse
import json
import random
from pathlib import Path
from data import load_pairs
from generate_and_judge import DEFAULT_JUDGE, judge_pair, load_dotenv
from scoring import wilson_interval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", default=DEFAULT_JUDGE)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    load_dotenv()
    from openai import OpenAI
    client = OpenAI()
    random.seed(args.seed)

    ds = load_pairs("test", apply_filter=False)
    ds = ds.select(range(min(args.n, len(ds))))
    correct = ties = 0
    for i, ex in enumerate(ds):
        winner_is_a = random.random() < 0.5
        a, b = ((ex["chosen"], ex["rejected"]) if winner_is_a
                else (ex["rejected"], ex["chosen"]))
        verdict = judge_pair(client, ex["description"], a, b, args.judge_model)
        ties += verdict == "TIE"
        correct += verdict != "TIE" and (verdict == "A") == winner_is_a
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(ds)}  running {correct / (i + 1):.1%}")

    n = len(ds)
    lo, hi = wilson_interval(correct, n)
    result = {"judge_model": args.judge_model, "n": n, "correct": correct, "ties": ties,
              "accuracy": correct / n, "ci95": [lo, hi], "seed": args.seed}
    print(f"\n{args.judge_model}: {correct}/{n} = {correct / n:.1%} "
          f"(95% CI {lo:.1%}-{hi:.1%}), ties counted wrong: {ties}")

    out = Path(args.out or f"runs/judge_sanity_{args.judge_model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
