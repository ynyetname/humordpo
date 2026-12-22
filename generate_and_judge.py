from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
import torch
from data import load_pairs
from modeling import load_model, load_tokenizer

DEFAULT_JUDGE = "gpt-4o"

JUDGE_PROMPT = """Cartoon description: {description}

Caption A: {caption_a}
Caption B: {caption_b}

Which caption is funnier or more appropriate for this cartoon? \
Reply with exactly one of: A, B, or TIE."""


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader so python-dotenv isn't a dependency; never overrides real env vars."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


@torch.no_grad()
def generate_captions(
    model, tok, prompts: list[str], batch_size: int = 4,
    temperature: float = 0.7, max_new_tokens: int = 64,
) -> list[str]:
    """Sampled captions, first line only. Uses left padding for batched decoding."""
    original_side = tok.padding_side
    tok.padding_side = "left"
    device = next(model.parameters()).device
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=192).to(device)
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
        )
        for row in gen:
            text = tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outputs.append(text.strip().split("\n")[0].strip())
        print(f"  generated {min(start + batch_size, len(prompts))}/{len(prompts)}")
    tok.padding_side = original_side
    return outputs


def judge_pair(client, description: str, caption_a: str, caption_b: str,
               judge_model: str = DEFAULT_JUDGE) -> str:
    """Returns 'A', 'B' or 'TIE'; unparseable replies count as TIE."""
    resp = client.chat.completions.create(
        model=judge_model,
        max_tokens=8,
        temperature=0,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            description=description, caption_a=caption_a, caption_b=caption_b)}],
    )
    reply = (resp.choices[0].message.content or "").strip().upper()
    for token in ("TIE", "A", "B"):
        if reply.startswith(token):
            return token
    return "TIE"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--n", type=int, default=100, help="paper judged 100")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--judge_model", default=DEFAULT_JUDGE)
    ap.add_argument("--no_judge", action="store_true", help="generate only, no API calls")
    ap.add_argument("--swap_positions", action="store_true",
                    help="randomize the generated caption's slot to control judge position bias")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/generation_eval.json")
    args = ap.parse_args()

    load_dotenv()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = load_tokenizer(args.model, padding_side="left")
    model = load_model(args.model, args.dtype, args.load_4bit, adapter_path=args.adapter)
    test_ds = load_pairs("test", apply_filter=False)
    subset = test_ds.select(range(min(args.n, len(test_ds))))

    generated = generate_captions(model, tok, subset["prompt"], args.batch_size,
                                  args.temperature, args.max_new_tokens)
    records = [{"description": ex["description"], "generated": g, "human_winner": ex["chosen"]}
               for ex, g in zip(subset, generated)]
    for rec in records[:5]:
        print(f"  MODEL: {rec['generated'][:100]!r}")
        print(f"  HUMAN: {rec['human_winner'][:100]!r}\n")

    meta = {k: getattr(args, k) for k in ("model", "adapter", "load_4bit", "temperature",
                                          "max_new_tokens", "seed", "swap_positions")}
    out = {"config": meta, "records": records}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if not args.no_judge and not os.environ.get("OPENAI_API_KEY"):
        print("\nOPENAI_API_KEY not found in .env or environment -- skipping judge.")
        args.no_judge = True

    if not args.no_judge:
        from openai import OpenAI
        client = OpenAI()
        counts = {"generated": 0, "human": 0, "tie": 0}
        print(f"\nJudging with {args.judge_model}")
        for i, rec in enumerate(records):
            gen_is_a = random.random() < 0.5 if args.swap_positions else True
            a, b = ((rec["generated"], rec["human_winner"]) if gen_is_a
                    else (rec["human_winner"], rec["generated"]))
            verdict = judge_pair(client, rec["description"], a, b, args.judge_model)
            if verdict == "TIE":
                counts["tie"] += 1
            elif (verdict == "A") == gen_is_a:
                counts["generated"] += 1
            else:
                counts["human"] += 1
            rec["verdict"], rec["generated_was_a"] = verdict, gen_is_a
            if (i + 1) % 20 == 0:
                print(f"  judged {i + 1}/{len(records)}")

        score = (counts["generated"] + 0.5 * counts["tie"]) / len(records)
        print(f"{'Prefer generated (model)':<32}{counts['generated']:>8}")
        print(f"{'Prefer human winner':<32}{counts['human']:>8}")
        print(f"{'Tie':<32}{counts['tie']:>8}")
        print(f"{'Model score (ties = 0.5)':<32}{score:>7.1%}")
        meta["judge_model"] = args.judge_model
        out.update(counts=counts, score=score)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
