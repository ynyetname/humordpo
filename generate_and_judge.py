from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
import torch
from data import load_pairs
from modeling import load_model, load_tokenizer
from dotenv import load_dotenv

load_dotenv()

JUDGE_MODEL = "gpt-4o"

JUDGE_PROMPT = """Cartoon description: {description}

Caption A: {caption_a}
Caption B: {caption_b}

Which caption is funnier or more appropriate for this cartoon? \
Reply with exactly one of: A, B, or TIE."""

def load_dotenv(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

@torch.no_grad()
def generate_captions(
    model, tok, prompts: list[str], batch_size: int = 4,
    temperature: float = 0.7, max_new_tokens: int = 64, device: str = "cuda",
) -> list[str]:

    original_side = tok.padding_side
    tok.padding_side = "left"
    model.eval()

    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=192).to(device)

        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
        )
        for i in range(len(batch)):
            new_tokens = gen[i][enc["input_ids"].shape[1]:]
            text = tok.decode(new_tokens, skip_special_tokens=True)
            outputs.append(text.strip().split("\n")[0].strip())

        print(f"  generated {min(start + batch_size, len(prompts))}/{len(prompts)}")

    tok.padding_side = original_side
    return outputs


def judge_pair(client, description: str, caption_a: str, caption_b: str) -> str:
    """Ask the judge which caption wins. Returns 'A', 'B', or 'TIE'."""
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=8,
        temperature=0,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(
                description=description, caption_a=caption_a, caption_b=caption_b
            ),
        }],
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
    ap.add_argument("--no_judge", action="store_true", help="generate only, no API calls")
    ap.add_argument("--swap_positions", action="store_true",
                    help="randomize which slot the generated caption occupies, to "
                         "control for judge position bias. Not what the paper did.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/generation_eval.json")
    args = ap.parse_args()

    load_dotenv()
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = load_tokenizer(args.model, padding_side="left")
    model = load_model(args.model, args.dtype, args.load_4bit,
                       adapter_path=args.adapter, for_training=False)

    test_ds = load_pairs("test", apply_filter=False)
    n = min(args.n, len(test_ds))
    subset = test_ds.select(range(n))

    generated = generate_captions(
        model, tok, subset["prompt"], batch_size=args.batch_size,
        temperature=args.temperature, max_new_tokens=args.max_new_tokens,
        device=device,
    )

    records = []
    for i in range(n):
        description = subset[i]["prompt"].split("Cartoon description:")[-1]
        description = description.replace("Caption:", "").strip()
        records.append({
            "description": description,
            "generated": generated[i],
            "human_winner": subset[i]["chosen"],
        })

    for rec in records[:5]:
        print(f"  MODEL: {rec['generated'][:100]!r}")
        print(f"  HUMAN: {rec['human_winner'][:100]!r}\n")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.no_judge:
        with open(args.out, "w") as f:
            json.dump({"records": records}, f, indent=2)
        print(f"saved to {args.out} (judging skipped)")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nOPENAI_API_KEY not found in .env or environment -- skipping judge. "
              "Pass --no_judge to silence this.")
        return

    from openai import OpenAI

    client = OpenAI()
    counts = {"generated": 0, "human": 0, "tie": 0}

    print(f"\nJudging with {JUDGE_MODEL}")
    for i, rec in enumerate(records):
        gen_is_a = True
        if args.swap_positions:
            gen_is_a = random.random() < 0.5

        a, b = ((rec["generated"], rec["human_winner"]) if gen_is_a
                else (rec["human_winner"], rec["generated"]))
        verdict = judge_pair(client, rec["description"], a, b)

        if verdict == "TIE":
            counts["tie"] += 1
        elif (verdict == "A") == gen_is_a:
            counts["generated"] += 1
        else:
            counts["human"] += 1

        rec["verdict"] = verdict
        rec["generated_was_a"] = gen_is_a
        if (i + 1) % 20 == 0:
            print(f"  judged {i + 1}/{len(records)}")

    total = sum(counts.values())
    score = (counts["generated"] + 0.5 * counts["tie"]) / total

    print(f"{'Judge preference':<32}{'Count':>8}")
    print(f"{'Prefer generated (model)':<32}{counts['generated']:>8}")
    print(f"{'Prefer human winner':<32}{counts['human']:>8}")
    print(f"{'Tie':<32}{counts['tie']:>8}")
    print(f"{'Model score (ties = 0.5)':<32}{score:>7.1%}")

    with open(args.out, "w") as f:
        json.dump({"counts": counts, "score": score, "records": records}, f, indent=2)
    print(f"\nsaved to {args.out}")

if __name__ == "__main__":
    main()