#!/usr/bin/env bash
# Run the OFFICIAL baseline unmodified, to obtain an independent reference number.
#
# Why this matters: every result so far is relative to our own pipeline, and five of
# today's bugs lived inside it. Without a reference we cannot say whether a change helped
# or merely undid damage we introduced.
#
# Prerequisites (all present): fairseq in envs/fs, xlsr2_300m.pt in ckpt/, data extracted.
# Only the hard-coded checkpoint path in the baseline needs patching -- nothing else.
set -e
ROOT=/mnt/rtc-sdd
ENV=$ROOT/envs/fs/bin/python
BASE=$ROOT/project/baseline/xlsr_aasist

# The baseline hard-codes cp_path; point it at our checkpoint without touching anything else
sed -i "s|cp_path = '/path/to/pretrained/xlsr2_300m.pt'|cp_path = '$ROOT/ckpt/xlsr2_300m.pt'|" \
  "$BASE/model/model.py"
grep -n "cp_path =" "$BASE/model/model.py"

# The baseline expects protocols beside the wav tree; its ids are relative to wav/<split>
cd "$BASE"
$ENV main_train.py \
  --track xlsr_aasist_reference \
  --train_data_path "$ROOT/data/rtcfake/data/wav/train" \
  --dev_data_path   "$ROOT/data/rtcfake/data/wav/dev" \
  --train_protocol  "$ROOT/data/rtcfake/data/train_label.txt" \
  --dev_protocol    "$ROOT/data/rtcfake/data/dev_label.txt" \
  --out_path        "$ROOT/exp/reference" \
  --device cuda:0 --batch_size 16 --num_epochs 100
