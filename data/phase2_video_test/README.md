# Phase 2 video tracking test set (LOCKED)

This directory holds the manually-annotated broadcast clip used for tracker evaluation (stage 06).

Files:
- clip.mp4 — 1-2 short broadcast clips (~300-500 frames). PLACE MANUALLY (gitignored).
- cvat_export.json — CVAT JSON 1.1 export after manual annotation. PLACE MANUALLY.
- gt.json — produced by `python src/phase2/label_video_gt.py`.

Locking rule (per spec Section 2): once clip.mp4 is placed and gt.json is generated, this set is FROZEN.
Do not add/remove frames or re-annotate after tracker tuning begins.
