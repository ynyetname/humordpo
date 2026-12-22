from __future__ import annotations
import gc
import inspect
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = {
    "gpt2": ["c_attn"],
    "default": ["q_proj", "v_proj"],
}


def pick_target_modules(model_name: str) -> list[str]:
    return TARGET_MODULES["gpt2" if "gpt2" in model_name.lower() else "default"]


def pick_dtype(requested: str = "auto") -> torch.dtype:
    if requested != "auto":
        return getattr(torch, requested)
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_tokenizer(model_name: str, padding_side: str = "right"):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_model(
    model_name: str,
    dtype: str = "auto",
    load_4bit: bool = False,
    adapter_path: str | None = None,
    for_training: bool = False,
    device: str | None = None,
):
    """Base model, optionally NF4-quantized, with an optional LoRA adapter attached."""
    torch_dtype = pick_dtype(dtype)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Hub kernels default on in recent transformers; they need Triton (absent on Windows).
    kwargs: dict = {"dtype": torch_dtype, "use_kernels": False}

    if load_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("--load_4bit needs a CUDA GPU (bitsandbytes)")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not load_4bit:
        model = model.to(device)
    if load_4bit and for_training:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=for_training)
    if for_training:
        model.config.use_cache = False
    else:
        model.eval()
    return model


def attach_reference(model, adapter_path: str | None) -> str | None:
    """Load the DPO reference adapter TRL saves under `<adapter>/ref` (SFT->DPO runs).
    Returns its name, or None when the reference is the base model (adapters disabled)."""
    if not adapter_path or not (Path(adapter_path) / "ref" / "adapter_config.json").exists():
        return None
    model.load_adapter(str(Path(adapter_path) / "ref"), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    return "ref"


def filter_kwargs(cls, **kwargs) -> dict:
    """Drop kwargs this library version's `cls` doesn't accept (TRL moves them between releases)."""
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        params = inspect.signature(cls.__init__).parameters
    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        print(f"  note: {cls.__name__} in this TRL version ignores {dropped}")
    return accepted


def warmup_kwargs(cls, ratio: float) -> dict:
    """transformers 5 dropped warmup_ratio; warmup_steps takes a float ratio instead."""
    params = inspect.signature(cls).parameters
    return {"warmup_ratio": ratio} if "warmup_ratio" in params else {"warmup_steps": ratio}


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def describe_gpu() -> None:
    if not torch.cuda.is_available():
        print("No CUDA device, running on CPU. Fine for GPT-2, painful above that.")
        return
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024**3
    print(f"GPU: {props.name} | {total_gb:.1f} GB | bf16 supported: {torch.cuda.is_bf16_supported()}")
    if total_gb < 8:
        print("small card: use --load_4bit for models above ~1B parameters")
