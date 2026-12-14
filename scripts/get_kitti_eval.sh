#!/usr/bin/env bash
# Fetch the standard Python KITTI evaluator (AP_R40 for 2D / BEV / 3D) from OpenPCDet.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=third_party/kitti_object_eval_python
if [ -f "$DEST/eval.py" ]; then echo "evaluator already in $DEST"; exit 0; fi
TMP=$(mktemp -d)
git clone --depth 1 --filter=blob:none --sparse https://github.com/open-mmlab/OpenPCDet.git "$TMP/OpenPCDet"
git -C "$TMP/OpenPCDet" sparse-checkout set pcdet/datasets/kitti/kitti_object_eval_python
mkdir -p third_party
cp -r "$TMP/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python" "$DEST"
touch third_party/__init__.py "$DEST/__init__.py"
rm -rf "$TMP"
echo "evaluator installed in $DEST"
