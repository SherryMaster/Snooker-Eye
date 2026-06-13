# Snooker Eye - Literature & Code Review Matrix

## Summary Table

| # | Source | Type | Algorithm | Dataset | Key Result | Metrics | Code Available | Limitations |
|---|--------|------|-----------|---------|------------|---------|----------------|-------------|
| 1 | Real-Time Ball Detection (IEEE 2020) | Paper | YOLOv3 + Deep SORT | Custom broadcast | mAP: 92% | mAP, FPS | No | Red ball clustering |
| 2 | Billiard Ball Tracking (arXiv 2021) | Paper | Faster R-CNN + Kalman | Pool (overhead) | mAP: 89% | mAP, FPS | Partial | Pool-specific |
| 3 | Multi-Object Tracking (Springer 2022) | Paper | YOLOv5 + ByteTrack | Custom billiard | MOTA: 78% | MOTA, IDF1 | No | 8-ball only |
| 4 | Deep Learning Sports (ACM 2023) | Paper | Transformer tracking | Multi-sport | mAP: 94% | mAP | No | Generic |
| 5 | Snooker Robot Vision (2019) | Paper | SVM + Color Hist | Lab images | Acc: 85% | Accuracy | No | Outdated |
| 6 | Ball Detection Low-Res (MDPI 2024) | Paper | EfficientNet + Attention | Cricket/baseball | mAP: 88% | mAP | No | Different sport |
| 7 | Roboflow Snooker | Notebook | YOLOv8 | Roboflow dataset | mAP: 99.5% | mAP | Yes | No tracking |
| 8 | billiard-tracker | GitHub | OpenCV + HSV | Custom pool | N/A | N/A | Yes | Pool only |
| 9 | snooker-vision | Roboflow | YOLO | Custom | mAP: 95.3% | mAP | Yes | **Excluded:** Only 1 generic "Ball" class |
| 10 | pooltool | GitHub | Physics sim | Synthetic | N/A | N/A | Yes | No real video |

## Detailed Analysis

### Paper 1: Real-Time Ball Detection (2020)

**Methodology:**
- YOLOv3 for ball detection
- Deep SORT for tracking
- Custom Hungarian algorithm for association

**Results:**
- Detection mAP: 92%
- Tracking FPS: 25
- Dataset: 500 annotated frames from broadcast

**Relevance to Snooker Eye:**
- Directly applicable architecture
- Limited by older YOLO version
- No class-wise analysis provided

**Code Availability:** No public code

### Paper 2: Billiard Ball Tracking (2021)

**Methodology:**
- Faster R-CNN for detection
- Kalman filter for motion prediction
- Custom feature extraction

**Results:**
- Detection mAP: 89%
- Tracking accuracy: 85%
- Dataset: Pool table (overhead camera)

**Relevance to Snooker Eye:**
- Overhead view is different from broadcast
- Pool balls have simpler color distribution
- Kalman filter useful for motion prediction

**Code Availability:** Partial (detection only)

### Paper 3: Multi-Object Tracking (2022)

**Methodology:**
- YOLOv5 for detection
- ByteTrack for association
- Color-based re-identification

**Results:**
- MOTA: 78%
- IDF1: 72%
- Dataset: 8-ball pool videos

**Relevance to Snooker Eye:**
- ByteTrack is state-of-the-art
- Color re-ID applicable to snooker
- Limited to 8-ball (no red balls)

**Code Availability:** No public code

### Paper 4: Deep Learning Sports Analytics (2023)

**Methodology:**
- Transformer-based tracking
- Self-supervised pretraining
- Multi-sport fine-tuning

**Results:**
- mAP: 94%
- Dataset: Multi-sport (football, basketball, etc.)

**Relevance to Snooker Eye:**
- Transformer architecture promising
- Pretraining strategy applicable
- Not sport-specific

**Code Availability:** No public code

### Notebook 7: Roboflow Snooker Detection

**Methodology:**
- YOLOv8n pretrained on COCO
- Fine-tuned on Roboflow snooker dataset
- Default hyperparameters

**Results:**
- mAP@50: 99.5%
- FPS: 45
- Dataset: 2,416 images

**Relevance to Snooker Eye:**
- Direct baseline for detection
- No tracking component
- Published model available

**Code Availability:** Yes (Roboflow API)

### Repository 8: billiard-tracker

**Methodology:**
- OpenCV HSV color segmentation
- Contour detection
- Centroid tracking

**Results:**
- Real-time (60+ FPS)
- Fragile to lighting changes
- Pool-specific colors

**Relevance to Snooker Eye:**
- Simple baseline implementation
- HSV ranges need adaptation
- Limited tracking capability

**Code Availability:** Yes (GitHub)

### Repository 9: snooker-vision (EXCLUDED)

**Methodology:**
- YOLO for multi-class detection
- Ball, table, pocket classes
- Custom training

**Results:**
- mAP@50: 95.3%
- Good table detection
- No ball color distinction

**Relevance to Snooker Eye:**
- **Excluded:** Only has 1 generic "Ball" class
- No color classification capability
- Not useful for our 8-class detection task

### Repository 10: pooltool

**Methodology:**
- Physics-based simulation
- 2D/3D table rendering
- Python API

**Results:**
- Realistic ball physics
- Customizable table parameters
- Frame export capability

**Relevance to Snooker Eye:**
- Synthetic data generation
- Track ID ground truth
- Domain randomization

**Code Availability:** Yes (GitHub, Apache-2.0)

## Gap Analysis Summary

| Aspect | Current State | Gap | Our Approach |
|--------|---------------|-----|--------------|
| Detection Accuracy | >95% mAP | Minor | Fine-tune YOLOv8s |
| Tracking | MOTA: 78% | Significant | ByteTrack + cluster-aware |
| Dataset | Static images only | Critical | Synthetic + real hybrid |
| Game Statistics | Not addressed | Complete | LSTM temporal analysis |
| Real-time | 25-45 FPS | Minor | Optimize pipeline |

## Recommendations for Phase 2

1. **Use YOLOv8s** as detection backbone (proven on snooker data)
2. **Implement ByteTrack** for tracking (best public MOTA)
3. **Generate synthetic data** using pooltool (no public tracking dataset)
4. **Add LSTM** for temporal game state inference
5. **Create cluster-aware association** for red ball tracking
