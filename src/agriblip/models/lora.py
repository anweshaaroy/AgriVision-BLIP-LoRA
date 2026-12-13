"""LoRA injection for BLIP's BERT-based text encoder/decoder (Hu et al., ICLR 2022).

Following GeoChat's recipe (a frozen vision encoder + LoRA on the language
side), the ViT-B/16 image encoder stays frozen and LoRA adapters are added to
linear layers of the text encoder (VQA model only) and the text decoder.  Module
names follow transformers' BLIP port, e.g.
``text_decoder.bert.encoder.layer.3.crossattention.self.value``.
"""
from __future__ import annotations

from peft import LoraConfig, get_peft_model

_LAYER = r".*text_(encoder|decoder)(\.bert)?\.encoder\.layer\.\d+\."

TARGET_PRESETS = {
    # W_q, W_v of the self-attention only (the setting recommended in the LoRA paper)
    "qv_self": _LAYER + r"attention\.self\.(query|value)",
    # W_q, W_v of self- AND image/question cross-attention (default)
    "qv_self_cross": _LAYER + r"(attention|crossattention)\.self\.(query|value)",
    # every linear layer of every block: q, k, v, o of both attentions + FFN
    "all_linear": _LAYER + r"((attention|crossattention)\.(self\.(query|key|value)|output\.dense)"
                           r"|intermediate\.dense|output\.dense)",
}


def apply_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05, targets: str = "qv_self_cross"):
    """Freeze ``model`` and wrap it with LoRA adapters; returns the PEFT model."""
    pattern = TARGET_PRESETS.get(targets, targets)  # a preset name or a raw regex
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=pattern, bias="none")
    peft_model = get_peft_model(model, cfg)
    return peft_model


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
