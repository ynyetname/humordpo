from __future__ import annotations
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = {
    "gpt2": ["c_attn"],
    "default": ["q_proj", "v_proj"],
}

def pick_target_modules(model_name: str) -> list[str]:
    if "gpt2" in model_name.lower():
        return TARGET_MODULES["gpt2"]
    return TARGET_MODULES["default"]

def pick_dtype(requested: str="auto") -> torch.dtype:
    if requested != "auto":
        return getattr(torch, requested)
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def load_tokenizer(model_name: str, padding_side:str="right"):
    tok=AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token=tok.eos_token
    tok.padding_side=padding_side
    return tok

def load_model(model_name, dtype="auto", load_4bit=False, adapter_path=None, for_training=False, device=None):
    torch_dtype = pick_dtype(dtype)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # the model is loaded with the chosen numerical precision
    kwargs: dict = {"torch_dtype": torch_dtype}

    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            # nf4 = "normal float 4", a 4-bit format designed for NN weights
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        # put the quantized model on GPU 0
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if not load_4bit:
        model = model.to(device)
    if load_4bit and for_training:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path,
                                            is_trainable=for_training)
        if not for_training:
            model.eval()
    if for_training:
        model.config.use_cache = False
    return model 

def describe_gpu() -> None:
    if not torch.cuda.is_available():
        print("No CUDA device, running on CPU. Fine for GPT-2, painful above that.")
        return
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024**3
    print(
        f"GPU: {props.name} | {total_gb:.1f} GB | "
        f"bf16 supported: {torch.cuda.is_bf16_supported()}"
    )
    if total_gb < 8:
        print("small card: use --load_4bit for models above ~1B parameters")
