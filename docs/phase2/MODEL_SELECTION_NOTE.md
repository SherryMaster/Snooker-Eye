# Model Selection Note — Phase 2

Each criterion scored 1 (poor) to 5 (excellent). The selected model has the highest justified total.

| Criterion | YOLOv8 | YOLO-NAS | Notes |
|---|---|---|---|
| Task compatibility (detection; masks not required) | 5 | 4 | Both do detection; YOLOv8 also offers -seg variant if needed in future. |
| Annotation readiness (existing YOLO-format labels) | 5 | 2 | Our 6,280-image dataset is already in YOLO text format; YOLO-NAS prefers COCO → conversion work. |
| Expected accuracy | 4 | 4 | Comparable; YOLOv8 baseline is already ≥99% mAP50. |
| Expected latency | 4 | 5 | YOLO-NAS designed for quantization; but YOLOv8n is already fast on T4. |
| Available hardware (Colab T4 16GB) | 5 | 4 | Both fit; Ultralytics/PyTorch stack is proven on Colab. |
| Export needs (ONNX required) | 5 | 5 | Both export to ONNX; YOLOv8 export is a one-liner. |
| Licensing | 5 | 3 | Ultralytics AGPL; YOLO-NAS pretrained weights have separate commercial restrictions. |
| Maintainability | 5 | 3 | Ultralytics ecosystem is broad and well-maintained. SuperGradients adds complexity. |
| Team skill | 5 | 3 | We already have a YOLOv8n Phase 1 baseline and running workflow. |
| **TOTAL** | **43** | **33** | **Selected: YOLOv8.** |

## Justification

We choose **YOLOv8** because: (1) our dataset is already in Ultralytics YOLO format — no annotation conversion needed; (2) we have a working trained YOLOv8n Phase 1 baseline to reuse; (3) the Ultralytics CLI/Python workflow is proven on Colab with our existing scripts; (4) YOLOv8 supports instance segmentation as a future option if mask-level comparison becomes needed.

YOLO-NAS would be valid if quantization/INT8 deployment were the central research question, which it is not — our Phase 1 research gap is tracking identity preservation, addressed through tracker tuning on locked video, not architecture choice.
