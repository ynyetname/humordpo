from __future__ import annotations
import argparse
import inspect
import json
from pathlib import Path
import torch
from peft import LoraConfig
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from data import load_pairs
from modeling import describe_gpu, load_model, load_tokenizer, pick_target_modules

def build_kwargs(cls, **kwargs) -> dict:
    
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        params = inspect.signature(cls.__init__).parameters
    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        print(f"  note: {cls.__name__} in your TRL version ignores {dropped}")
    return accepted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float16", "float32", "bfloat16"])
    ap.add_argument("--load_4bit", action="store_true")
    # SFT hyperparameters. Note the LR is 10x lower than DPO's 2e-4:
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    describe_gpu()

    tag = args.model.split("/")[-1]
    out_dir = Path(args.output_dir or f"runs/sft_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(args.model, padding_side="right")

    pairs = load_pairs("train", tokenizer=tok, apply_filter=True)
    if args.train_size:
        pairs = pairs.shuffle(seed=args.seed).select(
            range(min(args.train_size, len(pairs)))
        )
        print(f"[train] subsampled to {len(pairs)} examples")
        
    sft_ds = pairs.map(
        lambda ex: {"prompt": ex["prompt"], "completion": " " + ex["chosen"]},
        remove_columns=pairs.column_names,
    )
    print(f"[sft] {len(sft_ds)} prompt/completion examples")
    print(f"\nExample completion: {sft_ds[0]['completion']!r}")

    model = load_model(args.model, args.dtype, args.load_4bit, for_training=True)
    target_modules = pick_target_modules(args.model)
    print(f"  LoRA targets: {target_modules}")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    use_bf16 = getattr(model, "dtype", None) == torch.bfloat16
    use_fp16 = getattr(model, "dtype", None) == torch.float16

    sft_config = SFTConfig(**build_kwargs(
        SFTConfig,
        output_dir=str(out_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        max_seq_length=args.max_length,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_torch",
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    ))

    trainer = SFTTrainer(**build_kwargs(
        SFTTrainer,
        model=model,
        args=sft_config,
        train_dataset=sft_ds,
        peft_config=peft_config,
        processing_class=tok,
        tokenizer=tok,
    ))

    trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    if hasattr(trainer.model, "save_pretrained"):
        trainer.model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))

    with open(out_dir / "sft_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"\n  SFT adapter saved to {out_dir / 'adapter'}")
    print("\nNext: check that generation is now caption-shaped, then run DPO on top.")

if __name__ == "__main__":
    main()