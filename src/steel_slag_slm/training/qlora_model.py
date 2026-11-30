"""Load the base model in 4-bit with LoRA adapters (QLoRA), to train or to answer with."""

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from steel_slag_slm.config import SftTrainingSettings


def load_qlora_model(settings: SftTrainingSettings) -> Any:
    """Return the base model, frozen in 4-bit NF4, with BF16 LoRA adapters to train.

    Needs a CUDA GPU (bitsandbytes' 4-bit layers).
    """
    model = _load_4bit_base(settings.base_model)
    # Recomputes activations in the backward pass instead of storing them: slower, but
    # batches of 1,000+ token examples fit in 24 GB
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=settings.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def load_finetuned_model(base_model: str, adapter_dir: Path) -> Any:
    """Return the 4-bit base model with trained adapters, ready to generate.

    The adapters can be switched off (model.disable_adapter()) to answer as the base
    model, the same 4-bit weights the adapters were trained on. Needs a CUDA GPU.
    """
    model = PeftModel.from_pretrained(_load_4bit_base(base_model), str(adapter_dir))
    model.eval()
    return model


def _load_4bit_base(base_model: str) -> Any:
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # 4-bit levels spaced for normally distributed weights
        bnb_4bit_use_double_quant=True,  # also quantizes the scales: about 0.4 GB less
        bnb_4bit_compute_dtype=torch.bfloat16,  # weights are unpacked to BF16 for each matmul
    )
    return AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
