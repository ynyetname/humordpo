from __future__ import annotations
import argparse
import torch
from data import load_pairs
from modeling import describe_gpu, load_model, load_tokenizer
from scoring import evaluate

PAPER_BASELINES={
    "gpt2": {"validation": 0.479, "test": 0.496},
    "Qwen/Qwen3-0.6B": {"validation": 0.497, "test": 0.498},
    "Qwen/Qwen2.5-1.5B-Instruct": {"validation": 0.519, "test": 0.496},
}

def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--adapter", default=None, help="optional trained LoRA adapter")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N pairs")
    ap.add_argument("--length_normalize", action="store_true",
                    help="divide by caption length (NOT what the paper does)")
    args=ap.parse_args()
    
    describe_gpu()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = load_tokenizer(args.model)
    model = load_model(args.model, args.dtype, args.load_4bit,
                       adapter_path=args.adapter, for_training=False)

    # Evaluation splits are left unfiltered so numbers match Table 2.
    ds = load_pairs(args.split, apply_filter=False)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"\nScoring {args.model} on {args.split} ({len(ds)} pairs)")
    results = evaluate(
        model, tok, ds, device=device, batch_size=args.batch_size,
        max_length=args.max_length, length_normalize=args.length_normalize,
    )
    
    if args.adapter:
        return  # paper baselines only apply to untrained models

    expected = PAPER_BASELINES.get(args.model, {}).get(args.split)
    if expected is not None:
        delta = results["accuracy"] - expected
        print(f"\nPaper reports {expected:.1%} here. "
              f"You got {results['accuracy']:.1%} ({delta:+.1%}).")
    if not 0.42 <= results["accuracy"] <= 0.58:
        print("\nWARNING: an untrained model this far from chance almost always "
              "means a scoring bug, not a strong prior. Re-check the completion mask.")

if __name__ == "__main__":
    main()