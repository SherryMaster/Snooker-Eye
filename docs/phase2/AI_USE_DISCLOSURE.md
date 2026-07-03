# AI Assistance & Tool-Use Disclosure — Phase 2

Per Phase 2 Guidelines Section 8.4 ("AI assistance and code verification"), the team discloses all AI/generative tools used and lists what was manually verified.

## Tools used
- Ultralytics YOLOv8 official documentation (ultralytics.com) — for training/val/export API.
- Deep SORT realtime library documentation (deep_sort_realtime README).
- motmetrics library documentation (py-motmetrics) — for MOTA/IDF1 definitions.
- opencode / generative AI coding assistant — used to draft pipeline scripts in `src/phase2/`.
- Roboflow Universe — dataset retrieval.

## Manual verification checklist (student to fill)
- [ ] Every equation/metric formula (IoU, precision, recall, F1, mAP, MOTA, IDF1, counting MAE) verified against definitions in the guidelines.
- [ ] `phase1_baseline_metrics` constants in `configs/phase2.yaml` cross-checked against `docs/PHASE1_SUMMARY.md` lines 173–201.
- [ ] Frozen split test set (`results/phase2/freeze_manifest.json`) audited for near-duplicate group leakage.
- [ ] `test_metrics.json` per-class values sanity-checked against Ultralytics' val printed output.
- [ ] Best detector chosen by **validation** metric, NOT test metric (selection_rule in config).
- [ ] Native vs ONNX consistency IoU ≥ 0.95 visually confirmed on 10 sample test images.
- [ ] Tracker sweep table cross-checked; "best" config = highest IDF1, reported honestly.
- [ ] Every non-trivial code block in `src/phase2/` explained in commit messages or inline.

## What the AI assistant did NOT do
- Did not choose the final detector — selection is by validation metric per the locked rule.
- Did not write the qualitative error analysis or final report narrative (manual student work).
- Did not annotate the tracking GT (manual CVAT labeling step).
