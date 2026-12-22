"""DPO + LoRA on caption preference pairs. With --init_adapter this is stage 2 of SFT->DPO."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from peft import LoraConfig
from transformers import set_seed
from trl import DPOConfig, DPOTrainer
from data import load_pairs
from modeling import (describe_gpu, filter_kwargs, free_cuda, load_model, load_tokenizer,
                      pick_target_modules, warmup_kwargs)
from scoring import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32", "bfloat16"])
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--init_adapter", default=None,
                    help="continue from an existing (SFT) adapter instead of a fresh one")
    # paper hyperparameters
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--max_length", type=int, default=256)
    # memory knobs
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--no_grad_checkpointing", action="store_true")
    # ablations
    ap.add_argument("--use_uncanny", action="store_true",
                    help="append the dataset's 'what is unusual' description to the prompt")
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

    tok = load_tokenizer(args.model, padding_side="right")
    train_ds = load_pairs("train", tokenizer=tok, use_uncanny=args.use_uncanny)
    if args.train_size:
        train_ds = train_ds.shuffle(seed=args.seed).select(range(min(args.train_size, len(train_ds))))
        print(f"[train] subsampled to {len(train_ds)} pairs")
    # Leading space matches scoring.encode_pair and SFT; without it TRL trains on " He" as "He"
    # and merges quotes into the prompt's ":".
    train_ds = train_ds.select_columns(["prompt", "chosen", "rejected"]).map(
        lambda ex: {"chosen": " " + ex["chosen"], "rejected": " " + ex["rejected"]})
    val_ds = load_pairs("validation", apply_filter=False, use_uncanny=args.use_uncanny)
    test_ds = load_pairs("test", apply_filter=False, use_uncanny=args.use_uncanny)

    results: dict = {k: getattr(args, k) for k in
                     ("model", "beta", "lr", "epochs", "seed", "load_4bit", "init_adapter", "use_uncanny")}
    results["train_size"] = len(train_ds)
    eval_kw = dict(batch_size=args.eval_batch_size, max_length=args.max_length, verbose=False)

    if args.eval_before and not args.skip_eval:
        print("\nPre-DPO baseline")
        base = load_model(args.model, args.dtype, args.load_4bit, adapter_path=args.init_adapter)
        results["val_pre"] = evaluate(base, tok, val_ds, **eval_kw)["logp"]
        results["test_pre"] = evaluate(base, tok, test_ds, **eval_kw)["logp"]
        print(f"  val {results['val_pre']['accuracy']:.1%} | test {results['test_pre']['accuracy']:.1%}")
        del base
        free_cuda()

    model = load_model(args.model, args.dtype, args.load_4bit,
                       adapter_path=args.init_adapter, for_training=True)
    if args.init_adapter:
        # A fresh peft_config here would stack a second adapter and leave the SFT weights frozen.
        print(f"  continuing from SFT adapter: {args.init_adapter}")
        peft_config = None
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
    else:
        target_modules = pick_target_modules(args.model)
        print(f"  LoRA targets: {target_modules}")
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                 lora_dropout=args.lora_dropout, target_modules=target_modules,
                                 bias="none", task_type="CAUSAL_LM")

    dpo_config = DPOConfig(**filter_kwargs(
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
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=model.dtype == torch.bfloat16,
        fp16=model.dtype == torch.float16,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        **warmup_kwargs(DPOConfig, 0.03),
    ))
    # ref_model=None: TRL gets reference log-probs from the same LoRA model, either with adapters
    # off (fresh adapter) or from a frozen "ref" copy of the SFT adapter (--init_adapter).
    trainer = DPOTrainer(**filter_kwargs(
        DPOTrainer, model=model, ref_model=None, args=dpo_config, train_dataset=train_ds,
        peft_config=peft_config, processing_class=tok,
    ))
    trainer.train()
    trainer.model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    print(f"\n  adapter saved to {out_dir / 'adapter'}")

    if not args.skip_eval:
        trained = trainer.model
        ref = "ref" if "ref" in getattr(trained, "peft_config", {}) else None
        for split, ds in (("val", val_ds), ("test", test_ds)):
            res = evaluate(trained, tok, ds, scorers=("logp", "reward"), ref_adapter=ref, **eval_kw)
            results[f"{split}_post"] = res["logp"]
            results[f"{split}_post_reward"] = res["reward"]
        print(f"  logp   val {results['val_post']['accuracy']:.1%} | test {results['test_post']['accuracy']:.1%}")
        print(f"  reward val {results['val_post_reward']['accuracy']:.1%} | "
              f"test {results['test_post_reward']['accuracy']:.1%}")

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"results written to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
