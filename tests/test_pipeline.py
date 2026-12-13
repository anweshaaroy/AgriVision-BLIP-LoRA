"""Fast unit tests (no dataset or checkpoints needed):  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.constants import CLASSES  # noqa: E402
from agriblip.data.qa_generation import (captions_for_tile, identification_label, questions_for_tile,  # noqa: E402
                                         severity_label)
from agriblip.data.splits import dynamic_group_folds, stratified_sample  # noqa: E402
from agriblip.eval.metrics import canonical_answer, mentioned_classes, score_vqa_item  # noqa: E402

QA_CFG = dict(severity_thresholds=[0.10, 0.35], ambiguity_ratio=1.2, ident_ambiguity_ratio=1.5,
              max_presence_yes=3, max_severity=2, max_location=2, p_absent_severity=0.25)


def tile(image_id="ABC123_0-0-512-512", **cov):
    row = {"image_id": image_id, "field_id": image_id.split("_")[0]}
    for c in CLASSES:
        row[f"cov_{c}"] = cov.get(c, 0.0)
        row[f"loc_{c}"] = "center" if cov.get(c, 0.0) > 0 else ""
    return row


def test_severity_bins_and_ambiguity():
    t, r = QA_CFG["severity_thresholds"], QA_CFG["ambiguity_ratio"]
    assert severity_label(0.0, t, r)[:3] == ("none", "none", False)
    assert severity_label(0.02, t, r)[:3] == ("mild", "mild", False)
    assert severity_label(0.20, t, r)[:3] == ("moderate", "moderate", False)
    assert severity_label(0.60, t, r)[:3] == ("severe", "severe", False)
    ans, hard, amb, acc = severity_label(0.095, t, r)  # just below the 10% threshold
    assert (ans, hard, amb) == ("mild or moderate", "mild", True) and set(acc) == {"mild or moderate", "mild",
                                                                                   "moderate"}
    assert severity_label(0.37, t, r)[:3] == ("moderate or severe", "severe", True)


def test_identification_hedges_close_calls_in_canonical_order():
    a = identification_label(tile(weed_cluster=0.30, drydown=0.25), 1.5)
    assert a[0] == "drydown or weed cluster" and a[1] == "weed cluster" and a[2]
    b = identification_label(tile(weed_cluster=0.30, drydown=0.05), 1.5)
    assert b[:3] == ("weed cluster", "weed cluster", False)


def test_questions_are_deterministic_and_balanced():
    row = tile(drydown=0.5, water=0.04)
    q1 = questions_for_tile(row, QA_CFG, seed=1)
    q2 = questions_for_tile(row, QA_CFG, seed=1)
    assert [q.question for q in q1] == [q.question for q in q2]
    pres = [q for q in q1 if q.qtype == "presence"]
    assert sum(q.answer == "yes" for q in pres) == sum(q.answer == "no" for q in pres) == 2
    assert all(q.paraphrase != q.question for q in q1)
    caps = captions_for_tile(row, QA_CFG)
    assert len(caps) == 4 and "severe drydown in the center" in caps[0]


def test_dynamic_folds_are_grouped_and_fresh():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"image_id": [f"F{i // 5}_{i}" for i in range(300)],
                       "field_id": [f"F{i // 5}" for i in range(300)],
                       "dominant": rng.choice(["a", "b", "c"], 300)})
    s1, f1 = dynamic_group_folds(df, 3, "auto")
    s2, f2 = dynamic_group_folds(df, 3, "auto")
    for tr, te in f1:
        assert not set(df.field_id[tr]) & set(df.field_id[te])
    assert s1 != s2  # a new seed (=> new folds) on every call
    assert len(stratified_sample(df, 60, rng)) == 60


def test_answer_normalisation_and_scoring():
    assert canonical_answer("Weeds", "identification") == "weed cluster"
    assert canonical_answer("flooding", "identification") == "standing water"
    assert canonical_answer("not very", "severity") == "mild"
    assert canonical_answer("upper left corner", "location") == "top left"
    item = {"answer": "mild or moderate", "acceptable": ["mild or moderate", "mild", "moderate"], "qtype": "severity"}
    assert score_vqa_item("moderate", item) == {"em": 0.0, "acc": 1.0, "lenient": 1.0}
    assert mentioned_classes("severe drydown and a waterway, standing water") == {"drydown", "waterway", "water"}


def test_packed_cross_attention_is_exact():
    """Packing questions of several tiles into one cross-attention call must not change the result."""
    from transformers import BlipConfig, BlipForQuestionAnswering

    from agriblip.models.blip_loader import ENC_ID
    from agriblip.models.blip_tasks import VQAHead, _base

    torch.manual_seed(0)
    cfg = BlipConfig(text_config=dict(vocab_size=30524, hidden_size=64, encoder_hidden_size=32, num_hidden_layers=2,
                                      num_attention_heads=4, intermediate_size=128),
                     vision_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                                        intermediate_size=64, image_size=32, patch_size=16))
    model = BlipForQuestionAnswering(cfg).eval()

    class Tok:  # minimal tokenizer stub
        pad_token_id, sep_token_id = 0, 102

        def __call__(self, texts, **kw):
            ids = [[101] + [1000 + len(w) for w in t.split()] + [102] for t in texts]
            n = max(map(len, ids))

            class Out:
                input_ids = torch.tensor([i + [0] * (n - len(i)) for i in ids])
                attention_mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids])
            return Out

    head = VQAHead(model, Tok())
    img = torch.randn(2, 5, 32)
    qs = [["is there water", "where is it located now"], ["how severe"]]
    with torch.no_grad():
        packed, _ = head.encode(img, qs)
        q = Tok()([x for xs in qs for x in xs])
        ids = q.input_ids.clone()
        ids[:, 0] = ENC_ID
        ref = _base(model).text_encoder(input_ids=ids, attention_mask=q.attention_mask,
                                        encoder_hidden_states=img[torch.tensor([0, 0, 1])]).last_hidden_state
    m = q.attention_mask.bool()
    assert torch.allclose(packed[m], ref[m], atol=1e-5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
