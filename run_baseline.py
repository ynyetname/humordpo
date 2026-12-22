"""Scores a base model, or a base + LoRA adapter, on one split's preference pairs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from data import load_pairs
from modeling import attach_reference, describe_gpu, load_model, load_tokenizer
from scoring import SCORERS, evaluate

PAPER_BASELINES = {
    "gpt2": {"validation": 0.479, "test": 0.496},
    "Qwen/Qwen3-0.6B": {"validation": 0.497, "test": 0.498},
    "Qwen/Qwen2.5-1.5B-Instruct": {"validation": 0.519, "test": 0.496},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--adapter", default=None, help="optional trained LoRA adapter")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--scorers", nargs="+", default=["logp"], choices=SCORERS,
                    help="'reward' needs --adapter")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--use_uncanny", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N pairs")
    ap.add_argument("--length_normalize", action="store_true",
                    help="divide by caption length (not what the paper does)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()
    if "reward" in args.scorers and not args.adapter:
        ap.error("--scorers reward needs --adapter (the reward of the base model is always 0)")

    describe_gpu()
    tok = load_tokenizer(args.model)
    model = load_model(args.model, args.dtype, args.load_4bit, adapter_path=args.adapter)
    ref_adapter = attach_reference(model, args.adapter)
    if args.adapter:
        print(f"  reference: {'saved ref adapter' if ref_adapter else 'base model (adapter off)'}")

    # Evaluation splits stay unfiltered so numbers match the paper's Table 2.
    ds = load_pairs(args.split, apply_filter=False, use_uncanny=args.use_uncanny)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"\nScoring {args.model} on {args.split} ({len(ds)} pairs)")
    results = evaluate(model, tok, ds, batch_size=args.batch_size, max_length=args.max_length,
                       length_normalize=args.length_normalize, scorers=tuple(args.scorers),
                       ref_adapter=ref_adapter)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {**{k: getattr(args, k) for k in
                      ("model", "adapter", "split", "load_4bit", "use_uncanny", "length_normalize")},
                   "reference": "ref_adapter" if ref_adapter else "base", "results": results}
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"results written to {args.out}")

    if args.adapter or "logp" not in results:
        return
    acc = results["logp"]["accuracy"]
    expected = PAPER_BASELINES.get(args.model, {}).get(args.split)
    if expected is not None:
        print(f"\nPaper reports {expected:.1%} here. You got {acc:.1%} ({acc - expected:+.1%}).")
    if not 0.42 <= acc <= 0.58:
        print("\nWARNING: an untrained model this far from chance usually means a scoring bug. "
              "Re-check the completion mask.")


if __name__ == "__main__":
    main()
