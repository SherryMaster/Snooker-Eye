#!/usr/bin/env bash
# Phase 2 orchestrator. Local stages: 01-03,05,06,08,09. Colab stages (04,07) are manual via notebooks.
set -euo pipefail

if [[ -f /etc/os-release ]] && grep -q "NixOS" /etc/os-release 2>/dev/null; then
  export LD_LIBRARY_PATH="/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:${LD_LIBRARY_PATH:-}"
fi

export SNE="${SNE:-local}"
echo "[run_phase2] SNE=$SNE"

PY="${PYTHON:-python}"

$PY src/phase2/01_freeze_split.py
$PY src/phase2/02_dataset_audit.py
$PY src/phase2/03_annotation_qa.py

cat <<'EOF'

[run_phase2] Local pre-training stages (01-03) complete.
Now switch to Colab:
  1. Open notebooks/phase2_train_E0.ipynb (and E1, E2), run top-to-bottom.
  2. Copy runs/detect/phase2_E*/weights/best.pt back locally (via Drive).
  3. Copy results.csv + plots PNGs back into results/phase2/E*/ .
  4. Re-run this script with the --posttrain flag.
EOF

if [[ "${1:-}" == "--posttrain" ]]; then
  echo "[run_phase2] --posttrain: running stages 05, 06, 08, 09 locally"
  for r in E0 E1 E2; do
    $PY src/phase2/05_eval_lock.py --run "$r"
  done
  BEST=$($PY -c "import yaml; c=yaml.safe_load(open('configs/phase2.yaml')); print((c['selection_rule'].get('chosen_run_for_tracking') or 'E0').replace('phase2_',''))")
  echo "[run_phase2] chosen detector run: $BEST"
  $PY src/phase2/06_track_eval.py --run "$BEST"
  $PY src/phase2/08_make_plots.py
  $PY src/phase2/09_experiment_log.py
  echo "[run_phase2] Done. Inspect results/phase2/ and docs/phase2/."
fi
