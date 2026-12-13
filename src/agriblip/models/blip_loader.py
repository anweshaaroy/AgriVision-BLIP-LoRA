"""Load the original Salesforce BLIP checkpoints into Hugging Face BLIP classes.

The checkpoints released with the BLIP paper (Li et al., ICML 2022) are plain
PyTorch ``.pth`` files hosted on Salesforce's public bucket.  We map their
parameter names onto ``transformers``' ``BlipForConditionalGeneration`` (caption
model) and ``BlipForQuestionAnswering`` (VQA model).  The renaming rules follow
``transformers/models/blip/convert_blip_original_pytorch_to_hf.py``; doing the
conversion ourselves means the project does not depend on the Hugging Face Hub.

Checkpoints used (both "BLIP w/ ViT-B, CapFilt-L"):
  * caption: COCO-caption fine-tuned, 384x384 input
  * vqa:     VQAv2 fine-tuned at 480x480; positional embeddings are bicubically
             resized to 384x384 exactly as BLIP's own ``interpolate_pos_embed``.
"""
from __future__ import annotations

import logging
import re
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizer,
    BlipConfig,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
)

log = logging.getLogger(__name__)

BLIP_BUCKET = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/models"
CHECKPOINTS = {
    "caption": f"{BLIP_BUCKET}/model_base_caption_capfilt_large.pth",
    "vqa": f"{BLIP_BUCKET}/model_base_vqa_capfilt_large.pth",
}
BERT_VOCAB_URL = "https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-uncased-vocab.txt"

DEC_TOKEN, ENC_TOKEN = "[DEC]", "[ENC]"
DEC_ID, ENC_ID = 30522, 30523  # ids BLIP's init_tokenizer() assigns to the two extra tokens


def download(url: str, dest: Path) -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s -> %s", url, dest)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def build_tokenizer(ckpt_dir: str | Path) -> BertTokenizer:
    """bert-base-uncased + BLIP's two special tokens ([DEC] = bos, [ENC] = encoder cls)."""
    vocab = download(BERT_VOCAB_URL, Path(ckpt_dir) / "bert-base-uncased-vocab.txt")
    with open(vocab, encoding="utf-8") as fh:
        vocab_map = {line.rstrip("\n"): i for i, line in enumerate(fh)}
    tok = BertTokenizer(vocab=vocab_map, do_lower_case=True)
    tok.add_special_tokens({"bos_token": DEC_TOKEN})
    tok.add_special_tokens({"additional_special_tokens": [ENC_TOKEN]})
    assert tok.convert_tokens_to_ids(DEC_TOKEN) == DEC_ID
    assert tok.convert_tokens_to_ids(ENC_TOKEN) == ENC_ID
    return tok


def blip_base_config(image_size: int = 384) -> BlipConfig:
    """Architecture of BLIP ViT-B/16 + BERT-base (the released ``model_base_*`` files)."""
    text = dict(
        vocab_size=30524, hidden_size=768, encoder_hidden_size=768, intermediate_size=3072,
        num_hidden_layers=12, num_attention_heads=12, max_position_embeddings=512,
        layer_norm_eps=1e-12, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        bos_token_id=DEC_ID, pad_token_id=0, sep_token_id=102, eos_token_id=102,
        label_smoothing=0.0,
    )
    vision = dict(
        hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
        image_size=image_size, patch_size=16, layer_norm_eps=1e-6,
    )
    return BlipConfig(text_config=text, vision_config=vision)


def _rename_key(key: str) -> str:
    # Same rules as transformers' convert_blip_original_pytorch_to_hf.py
    if "visual_encoder" in key:
        key = re.sub("visual_encoder*", "vision_model.encoder", key)
    if "blocks" in key:
        key = re.sub(r"blocks", "layers", key)
    if "attn" in key:
        key = re.sub(r"attn", "self_attn", key)
    if "norm1" in key:
        key = re.sub(r"norm1", "layer_norm1", key)
    if "norm2" in key:
        key = re.sub(r"norm2", "layer_norm2", key)
    if "encoder.norm" in key:
        key = re.sub(r"encoder.norm", "post_layernorm", key)
    if "encoder.patch_embed.proj" in key:
        key = re.sub(r"encoder.patch_embed.proj", "embeddings.patch_embedding", key)
    if "encoder.pos_embed" in key:
        key = re.sub(r"encoder.pos_embed", "embeddings.position_embedding", key)
    if "encoder.cls_token" in key:
        key = re.sub(r"encoder.cls_token", "embeddings.class_embedding", key)
    if "self_attn" in key:
        key = re.sub(r"self_attn.proj", "self_attn.projection", key)
    return key


def interpolate_pos_embed(pos_embed: torch.Tensor, image_size: int, patch_size: int = 16) -> torch.Tensor:
    """Bicubic resize of ViT position embeddings (BLIP's ``interpolate_pos_embed``)."""
    n_new = (image_size // patch_size) ** 2
    n_old = pos_embed.shape[1] - 1
    if n_old == n_new:
        return pos_embed
    dim = pos_embed.shape[-1]
    old, new = int(n_old ** 0.5), int(n_new ** 0.5)
    cls_tok, grid = pos_embed[:, :1], pos_embed[:, 1:]
    grid = grid.reshape(1, old, old, dim).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new, new), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).flatten(1, 2)
    log.info("resized position embeddings %dx%d -> %dx%d", old, old, new, new)
    return torch.cat([cls_tok, grid], dim=1)


def convert_state_dict(sd: dict, image_size: int) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith("position_ids"):
            continue  # buffer, recreated by transformers
        if k == "visual_encoder.pos_embed":
            v = interpolate_pos_embed(v, image_size)
        out[_rename_key(k)] = v
    return out


def load_blip(task: str, ckpt_dir: str | Path = "checkpoints", image_size: int = 384):
    """Return ``(model, tokenizer)`` for ``task`` in {"caption", "vqa"}.

    The converted model is cached as ``<ckpt_dir>/hf_blip_<task>`` so the
    (slow) conversion only happens once.
    """
    assert task in CHECKPOINTS, task
    ckpt_dir = Path(ckpt_dir)
    tok = build_tokenizer(ckpt_dir)
    cls = BlipForConditionalGeneration if task == "caption" else BlipForQuestionAnswering
    hf_dir = ckpt_dir / f"hf_blip_{task}_{image_size}"
    if (hf_dir / "config.json").exists():
        model = cls.from_pretrained(hf_dir, attn_implementation="eager")
        return model.eval(), tok

    pth = download(CHECKPOINTS[task], ckpt_dir / Path(CHECKPOINTS[task]).name)
    sd = torch.load(pth, map_location="cpu", weights_only=False)["model"]
    sd = convert_state_dict(sd, image_size)
    config = blip_base_config(image_size)
    # The original checkpoints store LM-head and word-embedding matrices separately;
    # keep them untied unless they are identical.
    dec_emb = sd["text_decoder.bert.embeddings.word_embeddings.weight"]
    dec_out = sd["text_decoder.cls.predictions.decoder.weight"]
    tied = torch.equal(dec_emb, dec_out)
    config.tie_word_embeddings = tied
    config.text_config.tie_word_embeddings = tied
    model = cls(config)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Unused BLIP heads (ITM/ITC projections) are absent from these checkpoints.
    missing = [m for m in missing if not m.startswith(("text_projection", "visual_projection", "logit_scale"))]
    if missing or unexpected:
        raise RuntimeError(f"BLIP conversion mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir)
    log.info("saved converted %s model to %s (tied lm head: %s)", task, hf_dir, tied)
    return cls.from_pretrained(hf_dir, attn_implementation="eager").eval(), tok
