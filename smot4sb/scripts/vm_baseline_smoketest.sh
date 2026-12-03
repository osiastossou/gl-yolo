#!/usr/bin/env bash
# Smoke-test de la baseline SMOTP4SB (Track 1, inference seule) sur la VM GCP.
# N'a besoin QUE d'une seule séquence de pub_test (pas tout le dataset).
#
# Usage (sur la VM, après avoir copié UNE séquence de pub_test, ex: 0001/ avec ses .jpg):
#   bash smot4sb/scripts/vm_baseline_smoketest.sh /path/to/une_sequence_dir
#
# Exemple si tu as copié: ~/data/pub_test_sample/0001/*.jpg
#   bash smot4sb/scripts/vm_baseline_smoketest.sh ~/data/pub_test_sample
#
set -euo pipefail

SEQ_INPUT="${1:?Usage: $0 /path/to/dossier_contenant_une_ou_plusieurs_sequences}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASELINE_DIR="$(cd "$SCRIPT_DIR/../baseline" && pwd)"

cd "$BASELINE_DIR"

if [ ! -d ".venv" ]; then
    echo "==> création du venv (python 3.10)"
    uv venv --python 3.10
fi
source .venv/bin/activate

echo "==> torch + requirements"
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt

echo "==> OpenMMLab (mmcv/mmdet/mmyolo) -- nécessaire pour Track 1"
bash scripts/setup_openmmlab.sh

mkdir -p weights
if [ ! -f weights/yolov8_s.pth ]; then
    echo "==> téléchargement des poids publiés (YOLOv8-SMOT-S, ~93 Mo)"
    curl -L "https://huggingface.co/abandoned/YOLOv8-SMOT/resolve/main/yolov8_s.pth?download=true" \
        -o weights/yolov8_s.pth
fi

echo "==> lancement du pipeline complet (detect -> track -> predict -> submission) sur: $SEQ_INPUT"
bash scripts/run_pipeline.sh \
    --input "$SEQ_INPUT" \
    --checkpoint weights/yolov8_s.pth \
    --output-dir "$BASELINE_DIR/runs/smoketest" \
    --gpu 0

echo
echo "OK -- vérifie:"
echo "  $BASELINE_DIR/runs/smoketest/tracking/*.txt"
echo "  $BASELINE_DIR/runs/smoketest/prediction/*.txt"
echo "  $BASELINE_DIR/runs/smoketest/submission/track1_submission.zip"
echo "  $BASELINE_DIR/runs/smoketest/submission/track2_submission.zip"
