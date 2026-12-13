"""Captioning and VQA forward passes that work on cached image embeddings.

The ViT image encoder is frozen in every experiment, so its output for each
tile is computed once (``embedding_cache.py``) and re-used for zero-shot
inference, LoRA training and LoRA inference.  The functions below reproduce
the original BLIP heads:

* caption: text decoder conditioned on the image, prompt "a picture of ",
  [CLS] replaced by [DEC], prompt tokens excluded from the loss.
* VQA: question encoded by the text encoder ([CLS] replaced by [ENC]) with
  cross-attention to the image; the answer is decoded by the text decoder
  with cross-attention to the encoded question.

VQA questions are processed several tiles at a time with *packed*
cross-attention (``install_packed_cross_attention``): the image keys/values of
a tile are projected once and shared by all of that tile's questions, which
is mathematically identical to the per-question computation but several times
faster on CPU.
"""
from __future__ import annotations

import threading

import torch
import torch.nn.functional as F

from .blip_loader import DEC_ID, ENC_ID

PROMPT = "a picture of "


def _base(model):
    """Unwrap a PEFT model to the underlying BLIP model."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def lm_loss(logits, targets, label_smoothing=0.0, reduction="mean"):
    """Next-token cross-entropy (targets already contain -100 for ignored positions)."""
    logits = logits[:, :-1].float()
    targets = targets[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           ignore_index=-100, label_smoothing=label_smoothing, reduction="none")
    loss = loss.view(targets.shape)
    if reduction == "none":
        return loss.sum(1)
    return loss.sum() / (targets != -100).sum().clamp(min=1)


class CaptionHead:
    def __init__(self, model, tok, prompt: str = PROMPT, max_len: int = 64):
        self.model, self.tok, self.prompt, self.max_len = model, tok, prompt, max_len
        self.prompt_len = len(tok(prompt).input_ids) - 1  # [CLS] a picture of

    def _decoder(self):
        return _base(self.model).text_decoder

    def loss(self, image_embeds, captions, label_smoothing=0.1):
        t = self.tok([self.prompt + c for c in captions], padding="longest", truncation=True,
                     max_length=self.max_len, return_tensors="pt")
        ids = t.input_ids.clone()
        ids[:, 0] = DEC_ID
        targets = ids.masked_fill(ids == self.tok.pad_token_id, -100)
        targets[:, : self.prompt_len] = -100
        logits = self._decoder()(input_ids=ids, attention_mask=t.attention_mask,
                                 encoder_hidden_states=image_embeds).logits
        return lm_loss(logits, targets, label_smoothing)

    @torch.no_grad()
    def generate(self, image_embeds, num_beams=3, max_new_tokens=40, min_new_tokens=3, **gen_kwargs):
        b = image_embeds.size(0)
        t = self.tok([self.prompt] * b, return_tensors="pt")
        ids = t.input_ids[:, :-1].clone()  # drop trailing [SEP]
        ids[:, 0] = DEC_ID
        out = self._decoder().generate(
            input_ids=ids, attention_mask=t.attention_mask[:, :-1],
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=torch.ones(image_embeds.shape[:2], dtype=torch.long),
            eos_token_id=self.tok.sep_token_id, pad_token_id=self.tok.pad_token_id,
            num_beams=num_beams, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            do_sample=False, **gen_kwargs,
        )
        texts = self.tok.batch_decode(out[:, ids.size(1):], skip_special_tokens=True)
        return [s.strip() for s in texts]


# ----------------------------------------------------------------------------- packed cross-attention
_PACK = threading.local()


def _packed_cross_attention(orig_forward):
    """Wrap a BLIP text-encoder cross-attention so questions of several tiles share one image K/V.

    Cross-attention treats every query token independently, so the question
    tokens of tile b (shape [n_b, L, D]) can be laid out as ONE sequence of
    n_b*L tokens that attends to tile b's image tokens.  The image keys/values
    are then projected once per tile instead of once per question, and many
    tiles are processed in a single batched call.  The result is identical to
    the per-question computation.
    """
    def forward(hidden_states, attention_mask=None, encoder_hidden_states=None, past_key_values=None, **kw):
        layout = getattr(_PACK, "layout", None)
        if layout is None:
            return orig_forward(hidden_states, attention_mask=attention_mask,
                                encoder_hidden_states=encoder_hidden_states, past_key_values=past_key_values, **kw)
        tile, slot, n_tiles, n_slots = layout
        nq, length, dim = hidden_states.shape
        packed = hidden_states.new_zeros(n_tiles, n_slots, length, dim).index_put((tile, slot), hidden_states)
        out, _ = orig_forward(packed.view(n_tiles, n_slots * length, dim), attention_mask=None,
                              encoder_hidden_states=encoder_hidden_states, past_key_values=None)
        return out.view(n_tiles, n_slots, length, dim)[tile, slot], None
    return forward


def install_packed_cross_attention(model):
    enc = _base(model).text_encoder
    if not getattr(enc, "_agriblip_packed", False):
        for layer in enc.encoder.layer:
            layer.crossattention.forward = _packed_cross_attention(layer.crossattention.forward)
        enc._agriblip_packed = True


class VQAHead:
    """BLIP VQA: questions of several tiles are encoded in one packed batch (see above)."""

    def __init__(self, model, tok, max_q_len: int = 35):
        self.model, self.tok, self.max_q_len = model, tok, max_q_len
        install_packed_cross_attention(model)

    def encode(self, image_embeds, questions_per_tile):
        """image_embeds: [T, N, D]; questions_per_tile: T lists of questions -> question states (flat)."""
        assert image_embeds.size(0) == len(questions_per_tile)
        flat = [q for qs in questions_per_tile for q in qs]
        tile = torch.tensor([t for t, qs in enumerate(questions_per_tile) for _ in qs])
        slot = torch.tensor([j for qs in questions_per_tile for j in range(len(qs))])
        n_slots = max(len(qs) for qs in questions_per_tile)
        q = self.tok(flat, padding="longest", truncation=True, max_length=self.max_q_len, return_tensors="pt")
        ids = q.input_ids.clone()
        ids[:, 0] = ENC_ID
        _PACK.layout = (tile, slot, image_embeds.size(0), n_slots)
        try:
            states = _base(self.model).text_encoder(input_ids=ids, attention_mask=q.attention_mask,
                                                    encoder_hidden_states=image_embeds).last_hidden_state
        finally:
            _PACK.layout = None
        return states, q.attention_mask

    def _answers(self, answers):
        a = self.tok(answers, padding="longest", return_tensors="pt")
        ids = a.input_ids.clone()
        ids[:, 0] = DEC_ID
        return ids, a.attention_mask, ids.masked_fill(ids == self.tok.pad_token_id, -100)

    def loss(self, image_embeds, questions_per_tile, answers_per_tile, label_smoothing=0.1):
        """Mean token loss over all answers of all tiles in the batch."""
        states, qmask = self.encode(image_embeds, questions_per_tile)
        ids, amask, targets = self._answers([a for ans in answers_per_tile for a in ans])
        logits = _base(self.model).text_decoder(input_ids=ids, attention_mask=amask,
                                                encoder_hidden_states=states,
                                                encoder_attention_mask=qmask).logits
        return lm_loss(logits, targets, label_smoothing)

    @torch.no_grad()
    def generate(self, states, qmask, max_new_tokens=10):
        bos = torch.full((states.size(0), 1), DEC_ID, dtype=torch.long)
        out = _base(self.model).text_decoder.generate(
            input_ids=bos, encoder_hidden_states=states, encoder_attention_mask=qmask,
            eos_token_id=self.tok.sep_token_id, pad_token_id=self.tok.pad_token_id,
            max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
        )
        return [s.strip() for s in self.tok.batch_decode(out[:, 1:], skip_special_tokens=True)]

    @torch.no_grad()
    def score(self, states, qmask, candidate_sets):
        """Exact log-probability of every candidate answer (incl. the end token) per question.

        Returns a list of 1-D tensors; entry i holds log p(candidate | image, question_i).
        """
        flat, owner = [], []
        for i, cands in enumerate(candidate_sets):
            flat += list(cands)
            owner += [i] * len(cands)
        owner = torch.tensor(owner)
        ids, amask, targets = self._answers(flat)
        logits = _base(self.model).text_decoder(input_ids=ids, attention_mask=amask,
                                                encoder_hidden_states=states[owner],
                                                encoder_attention_mask=qmask[owner]).logits
        logp = torch.log_softmax(logits[:, :-1].float(), -1)
        tgt = targets[:, 1:]
        tok_lp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (tgt != -100)
        seq_lp = tok_lp.sum(1)
        out, k = [], 0
        for cands in candidate_sets:
            out.append(seq_lp[k:k + len(cands)])
            k += len(cands)
        return out

    @torch.no_grad()
    def answer(self, image_embeds, questions_per_tile, candidate_sets=None, max_new_tokens=10):
        """Generated answers (+ candidate log-probs) for all questions, flattened in tile order."""
        states, qmask = self.encode(image_embeds, questions_per_tile)
        gen = self.generate(states, qmask, max_new_tokens)
        lps = self.score(states, qmask, candidate_sets) if candidate_sets else None
        return gen, lps
