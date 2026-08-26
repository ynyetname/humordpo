from __future__ import annotations
import argparse
import gc
import inspect
import json
from pathlib import Path
import torch
from peft import LoraConfig
from transformers import set_seed
from trl import DPOConfig, DPOTrainer

from data import load_pairs
from modeling import (describe_gpu, load_model, load_tokenizer, pick_target_modules)
from scoring import evaluate


def build_kwargs(cls, **kwargs) -> dict:
    """Keep only kwargs this TRL version actually accepts.

    TRL's API churns between releases -- arguments move between DPOConfig
    and DPOTrainer, and `tokenizer` became `processing_class`. Filtering by
    the real signature means this script survives a version bump instead of
    dying on an unexpected-keyword error.
    """
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        params = inspect.signature(cls.__init__).parameters

    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        print(f"  note: {cls.__name__} in your TRL version ignores {dropped}")
    return accepted

# memory cleanup function
def free(*objects) -> None:
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float16", "float32", "bfloat16"])
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--init_adapter", default=None,
                    help="start DPO from an existing (SFT) adapter instead of "
                         "a fresh one -- this is stage 2 of the SFT->DPO pipeline")
    # paper hyperparameters
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--max_prompt_length", type=int, default=192)
    # memory knobs
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--no_grad_checkpointing", action="store_true")
    # ablations
    ap.add_argument("--train_size", type=int, default=None)
    ap.add_argument("--eval_before", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    set_seed(args.seed)
    describe_gpu()

    tag = args.model.split("/")[-1]
    out_dir = Path(args.output_dir or f"runs/{tag}_beta{args.beta}_n{args.train_size or 'full'}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(
        args.model,
        padding_side="right"
    )
    train_ds = load_pairs(
        "train",
        tokenizer=tok,
        apply_filter=True
    )
    if args.train_size:
        train_ds = train_ds.shuffle(seed=args.seed).select(
            range(min(args.train_size, len(train_ds)))
        )
        print(f"[train] subsampled to {len(train_ds)} pairs")

    train_ds = train_ds.select_columns(["prompt", "chosen", "rejected"])
    val_ds = load_pairs("validation", apply_filter=False)
    test_ds = load_pairs("test", apply_filter=False)

    results: dict = {
        "model": args.model,
        "beta": args.beta,
        "train_size": len(train_ds),
        "seed": args.seed,
        "load_4bit": args.load_4bit,
        "init_adapter": args.init_adapter,
    }

    if args.eval_before and not args.skip_eval:
        print("\nPre-DPO baseline")
       
        base = load_model(args.model, args.dtype, args.load_4bit,
                          adapter_path=args.init_adapter, for_training=False)
        results["val_pre"] = evaluate(base, tok, val_ds, batch_size=args.eval_batch_size,
                                      max_length=args.max_length, verbose=False)
        results["test_pre"] = evaluate(base, tok, test_ds, batch_size=args.eval_batch_size,
                                       max_length=args.max_length, verbose=False)
        print(f"  val  {results['val_pre']['accuracy']:.1%}"
              f"  |  test {results['test_pre']['accuracy']:.1%}"
              f"  |  gap {results['test_pre']['mean_gap']:+.3f}")
        free(base)

    model = load_model(args.model, args.dtype, args.load_4bit,
                       adapter_path=args.init_adapter, for_training=True)

    if args.init_adapter:
        # The adapter is already attached. Passing a fresh peft_config here
        # would stack a SECOND adapter on top and leave the SFT weights
        # frozen and unused -- silently discarding stage 1.
        print(f"  continuing from SFT adapter: {args.init_adapter}")
        peft_config = None
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
    else:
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

    dpo_config = DPOConfig(**build_kwargs(
        DPOConfig,
        output_dir=str(out_dir),
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not args.no_grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_torch",
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    ))
    # ref_model=None is the memory trick: with a PEFT model, TRL computes
    # reference log-probs by switching the adapters OFF, so the frozen
    # reference model costs nothing instead of a second full copy.
    trainer = DPOTrainer(**build_kwargs(
        DPOTrainer,
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=train_ds,
        peft_config=peft_config,
        processing_class=tok,
        tokenizer=tok,
    ))

    trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    if hasattr(trainer.model, "save_pretrained"):
        trainer.model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    print(f"\n  adapter saved to {out_dir / 'adapter'}")

    if not args.skip_eval:
        trained = trainer.model
        trained.eval()
        results["val_post"] = evaluate(trained, tok, val_ds, batch_size=args.eval_batch_size,
                                       max_length=args.max_length, verbose=False)
        results["test_post"] = evaluate(trained, tok, test_ds, batch_size=args.eval_batch_size,
                                        max_length=args.max_length, verbose=False)
        print(f"  val  {results['val_post']['accuracy']:.1%}"
              f"  |  test {results['test_post']['accuracy']:.1%}"
              f"  |  gap {results['test_post']['mean_gap']:+.3f}")

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"{'Model':<28}{'Val Pre':>9}{'Val Post':>10}{'Test Pre':>10}"
          f"{'Test Post':>11}{'Test gap':>10}")

    def pct(key):
        return f"{results[key]['accuracy']:.1%}" if key in results else "  --"

    gap = f"{results['test_post']['mean_gap']:+.3f}" if "test_post" in results else "  --"
    print(f"{tag:<28}{pct('val_pre'):>9}{pct('val_post'):>10}"
          f"{pct('test_pre'):>10}{pct('test_post'):>11}{gap:>10}")
    print(f"results written to {out_dir / 'results.json'}")

if __name__ == "__main__":
    main()