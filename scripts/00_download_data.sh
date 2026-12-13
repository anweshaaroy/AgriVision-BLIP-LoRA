#!/usr/bin/env bash
# Step 0 - download what the pipeline needs.
#
#  (a) Agriculture-Vision 2021 (supervised release, 21 GB .tar.gz on the public
#      intelinair S3 bucket).  The archive is *streamed* and only the label masks,
#      field boundaries and valid-pixel masks of the two labelled splits (train,
#      val) are written to disk (~3 GB).  RGB/NIR images are extracted later, only
#      for the tiles that are actually used (scripts/02_select_and_extract.py).
#      By downloading you accept the Agriculture-Vision terms of use:
#      https://www.agriculture-vision.com
#  (b) The original Salesforce BLIP checkpoints + bert-base-uncased vocabulary
#      (converted to transformers format on first use, see
#      src/agriblip/models/blip_loader.py).
set -euo pipefail
cd "$(dirname "$0")/.."

ARCHIVE="https://intelinair-data-releases.s3.amazonaws.com/agriculture-vision/cvpr_challenge_2021/supervised/Agriculture-Vision-2021.tar.gz"
BLIP="https://storage.googleapis.com/sfr-vision-language-research/BLIP/models"

mkdir -p data checkpoints
if [ ! -d data/Agriculture-Vision-2021/val/labels ]; then
  echo "streaming Agriculture-Vision-2021.tar.gz (labels / boundaries / masks only) ..."
  curl -sS "$ARCHIVE" | tar -xz -C data --wildcards --no-anchored \
    "Agriculture-Vision-2021/train/labels/*" "Agriculture-Vision-2021/train/masks/*" \
    "Agriculture-Vision-2021/train/boundaries/*" "Agriculture-Vision-2021/val/labels/*" \
    "Agriculture-Vision-2021/val/masks/*" "Agriculture-Vision-2021/val/boundaries/*"
fi

for f in model_base_caption_capfilt_large.pth model_base_vqa_capfilt_large.pth; do
  [ -f "checkpoints/$f" ] || curl -sS -o "checkpoints/$f" "$BLIP/$f"
done
[ -f checkpoints/bert-base-uncased-vocab.txt ] || curl -sS -o checkpoints/bert-base-uncased-vocab.txt \
  https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-uncased-vocab.txt
echo "done."
