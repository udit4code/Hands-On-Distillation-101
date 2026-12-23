"""Load a three-class decoder and create or restore its LoRA adapter."""

import torch

from .config import CLASSES
from .runtime import require_gpu, seed_all


def configure_tokenizer(tok):
    """Use a distinct pad ID so the classifier can pool the last real token."""
    if tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id:
        tok.add_special_tokens({"pad_token": "<|miniblackpearl_pad|>"})
    tok.padding_side = "right"
    return tok


def _check_head(model):
    if not any(
        "score" in name and param.requires_grad for name, param in model.named_parameters()
    ):
        raise RuntimeError("Classification head is frozen")


def attach_adapter(model, rank, checkpointing=True):
    """Train the LoRA weights and save the classification head alongside them."""
    from peft import LoraConfig, TaskType, get_peft_model

    head = getattr(model, "score", None)
    if not isinstance(head, torch.nn.Linear) or head.out_features != 3:
        raise ValueError("Expected a three-output linear sequence-classification score head")
    settings = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        modules_to_save=["score"],
    )
    model = get_peft_model(model, settings)
    if checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    _check_head(model)
    return model


def _load_classifier(name, revision, tokenizer, bits):
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        BitsAndBytesConfig,
    )

    config = AutoConfig.from_pretrained(name, revision=revision)
    if config.model_type not in ("qwen3", "qwen2", "llama"):
        raise ValueError(f"Unverified classifier architecture: {config.model_type}")

    options = {}
    if bits:
        options["device_map"] = {"": 0}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=bits == 4,
            load_in_8bit=bits == 8,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["score"],
        )
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        revision=revision,
        num_labels=3,
        pad_token_id=tokenizer.pad_token_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        id2label=dict(enumerate(CLASSES)),
        label2id={label: index for index, label in enumerate(CLASSES)},
        **options,
    )
    if model.get_input_embeddings().num_embeddings < len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    if not bits:
        model.to("cuda")
    return model


def load_model(
    name, revision, cfg, teacher=False, train=False, adapter=None, quant_override=None
):
    """Restore the saved tokenizer and adapter together when resuming or scoring."""
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    require_gpu()
    seed_all(cfg.seed)
    if adapter:
        tokenizer = AutoTokenizer.from_pretrained(str(adapter))
    else:
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    configure_tokenizer(tokenizer)

    bits = cfg.student_quant
    if teacher:
        bits = 4 if cfg.qlora_teachers else None
    if quant_override is not None:
        bits = quant_override
    model = _load_classifier(name, revision, tokenizer, bits)

    if train and bits:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
        if train and cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if train:
            _check_head(model)
    elif train:
        rank = cfg.teacher_rank if teacher else cfg.student_rank
        model = attach_adapter(model, rank, cfg.gradient_checkpointing)
    return model, tokenizer
