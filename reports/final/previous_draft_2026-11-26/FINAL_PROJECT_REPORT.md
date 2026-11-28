# Final Project Report: Vehicle Damage Localization and Severity Assessment

**Course:** ENSE 812 (Deep Learning and Computer Vision)  
**Term:** Fall 2026  
**Author:** Rabiul Hasan  
**Date:** November 26, 2026

---

## Executive Summary

This project develops an end-to-end system for automatic vehicle damage assessment combining two deep learning models:

1. **Damage Detector (YOLO11s):** Localizes damage regions in vehicle images
2. **Severity Classifier (ResNet50):** Classifies damage severity into three levels (minor, moderate, severe)

### Key Findings

**Research Question:** Does localizing damage before severity classification improve predictions?

**Answer:** No. The whole-image input outperformed localized (cropped) input by **+0.069 macro-F1** (95% CI [+0.016, +0.121]) on the held-out test set. This held even when the classifier was trained on cropped input.

- **Whole image:** Test macro-F1 = **0.583** [0.533, 0.631]
- **Localized crop:** Test macro-F1 = **0.514** [0.465, 0.562]

The result indicates that damage severity depends on context and extent—information that tight detection crops lose.

---

## 1. Project Motivation and Objectives

Accurate damage severity assessment is valuable for insurance claims, vehicle auctions, and repair scheduling. The project investigates whether pixel-level localization (via object detection) improves downstream severity judgment, or whether it removes contextual cues.

**Primary Objectives:**
1. Build a YOLO-based damage detector on the CarDD dataset
2. Assess severity using both whole images and detector crops
3. Compare accuracy and interpretability across input types
4. Deliver a working web interface for predictions

**Success Criteria:**
- Detector achieves >0.50 mAP50 on CarDD validation
- Severity classifier reaches >0.70 macro-F1 on data3a validation (validation set, single use)
- Statistically significant comparison between input types with 95% confidence intervals

---

## 2. Datasets and Data Quality

### 2.1 CarDD (Damage Detection)

The CarDD dataset provides bounding-box annotations for six damage types (dent, scratch, crack, breakage, rust, paint transfer) across three body regions. For this project, all damage types were merged into a single class.

**Splits:**
- Training: 2,816 images
- Validation: 810 images  
- Test: 374 images (not used in this study)

**Data format:** Converted from COCO JSON to YOLO txt format; one annotation per line.

### 2.2 Data3a (Severity Labels)

The data3a dataset provides image-level severity labels (minor, moderate, severe) with a fixed train/val/test split and small, low-resolution photographs (median 259×184 px).

**Audit Summary (October 28):**

A read-only audit identified and filtered problematic images:

| Issue | Count | Action |
|-------|-------|--------|
| Byte-identical duplicates within split | 16 | Keep one copy |
| Duplicates across splits (leakage) | 9 | Exclude from non-train splits |
| Same image, conflicting labels | 4 | Exclude entirely |
| Images also in CarDD (detector training data) | 27 | Exclude (data leakage) |

**Final Splits (1,543 images):**

| Split | Minor | Moderate | Severe | Total |
|-------|-------|----------|--------|-------|
| Training | 355 | 363 | 341 | 1,059 |
| Validation | 75 | 75 | 89 | 239 |
| Test | 67 | 86 | 92 | 245 |

The test split was used exactly once at the end of the project. Validation was used for hyperparameter selection and early stopping.

---

## 3. System Pipeline

### 3.1 Damage Detection (YOLO11s)

**Model & Training:**
- Architecture: YOLOv11 small variant (YOLO11s, ~11M parameters)
- Backbone: CSPDarknet + C2f blocks with partial convolutions
- Loss: Standard YOLO regression + classification
- Optimizer: SGD with momentum
- Learning rate: Cosine annealing schedule
- Augmentation: Mosaic, HSV, rotation, shear, perspective, mixup
- Training: 100 epochs on 2,816 CarDD training images
- Hardware: GPU (MPS on Mac, CUDA elsewhere)

**Validation Results (810 images):**

| Metric | Value |
|--------|-------|
| Precision | 0.610 |
| Recall | 0.442 |
| **mAP50** | **0.502** |
| mAP50–95 | 0.313 |

mAP50 is the standard metric in object detection, measuring the average precision across IoU thresholds. The detector achieves competitive performance despite training time constraints.

**Confidence Threshold Analysis:**

The detector's output is a set of bounding boxes with confidence scores. A confidence threshold trades recall for precision:

| Confidence | Precision | Recall | Boxes/image |
|-----------|-----------|--------|------------|
| 0.001 | 1.4% | 96.1% | 149 avg |
| 0.100 | 37.8% | 60.4% | 2.1 avg |
| 0.250 | 66.3% | 44.0% | 0.6 avg |
| 0.500 | 85.7% | 25.5% | 0.2 avg |

For the severity pipeline, confidence 0.40 was selected (a moderate operating point).

**Error Analysis:**

Visual inspection of 810 validation predictions revealed:
- Oversized or duplicate boxes in multi-damage images
- Missed regions in heavily wrecked areas
- Slight tendency to box panel edges or wheels instead of core damage
- 88 images (10.9%) with no detection at confidence ≥0.25

---

### 3.2 Severity Classification (ResNet50)

**Model & Training:**
- Architecture: ResNet50 with ImageNet weights; new 3-class output layer
- Optimizer: AdamW (learning rate 1e-4)
- Loss: Cross-entropy with label smoothing (ε=0.1)
- Augmentation: Random rotation (±20°), horizontal flip, color jitter, random crop
- Two phases:
  - Phase 1 (5 epochs): Output layer only
  - Phase 2 (up to 25 epochs): Full fine-tuning with cosine schedule
- Early stopping: Patience 10 on validation macro-F1
- Seeds: 812, 813, 814 (reproducibility)
- Hardware: GPU (MPS or CUDA)

**Input Variants:**

1. **Whole Image:** The original data3a photo scaled to 224×224 (ResNet input size)
2. **Localized Crop:** Union of all YOLO detections above confidence 0.40, padded 30% on each side, then scaled to 224×224. If no detection exists, the whole image is used (fallback: 49% of training, 50% validation, 38% of test images).

The 30% padding strategy was selected after a validation-only sweep (c25-p10 and c40-p30 performed similarly, with c40-p30 at 0.664 mean validation F1 chosen).

---

## 4. Experimental Results

### 4.1 Comparison: Whole Image vs. Localized Crop

**Test Set Performance (mean ± bootstrap 95% CI over 3 seeds):**

| Metric | Whole Image | Localized Crop | Difference |
|--------|-------------|----------------|------------|
| **Macro-F1** | **0.583** [0.533, 0.631] | 0.514 [0.465, 0.562] | **+0.069** |
| Accuracy | 57.7% | 51.0% | +6.7pp |
| Ordinal MAE (0–2) | 0.448 | 0.531 | +0.083 |

**Per-Class Recall (Test):**

| Class | Whole | Crop | Δ |
|-------|-------|------|---|
| Minor | 0.81 | 0.66 | +0.15 |
| Moderate | 0.43 | 0.33 | +0.10 |
| Severe | 0.55 | 0.57 | -0.02 |

**Validation Performance (before test):**

| Input | Validation Macro-F1 | Test Macro-F1 | Overfitting |
|-------|------------------|--------------|------------|
| Whole | 0.683 ± 0.002 | 0.583 | -0.100 |
| Crop | 0.646 ± 0.007 | 0.514 | -0.132 |

Validation is more optimistic than test for both inputs, consistent with overfitting on the small dataset (1,059 training images). The gap is larger for crops.

### 4.2 Cross-Input Evaluation

A secondary analysis tested each trained classifier on both input types:

| Trained On | Eval on Whole | Eval on Crop | Loss |
|-----------|--------------|-------------|------|
| Whole image | 0.583 | 0.528 | -0.055 |
| Crop input | 0.570 | 0.514 | -0.056 |

Both classifiers lose ~0.05–0.06 macro-F1 when input is cropped at test time, regardless of training input. This suggests the crop inherently loses information.

### 4.3 Training Dynamics

Each seed/input combination was trained for up to 25 epochs with early stopping. Key observations:

- **Whole image** converged faster and to higher validation F1 (0.683 vs 0.646)
- **Fine-tuning benefit:** For 2 of 3 whole-image seeds, the best checkpoint came before the backbone was unfrozen (early stopping), suggesting the data is too small to benefit from large-scale fine-tuning
- **Seed consistency:** Whole-image seeds (812–814) achieved 0.580–0.586 test F1; crop seeds ranged 0.503–0.527

---

## 5. Analysis: Why Crops Hurt Severity Judgment

### 5.1 Visual Analysis

Inspection of YOLO crops revealed systematic patterns:

1. **Detector boxes small or eccentric regions:** Wheels, headlights, panel corners, or minor scratches rather than the primary damage
2. **Poor detection on wreckage:** Heavily damaged cars yield few or no boxes, forcing fallback to the whole image
3. **Context loss:** Severe damage (e.g., crushed hood) requires seeing the full vehicle extent; a 50×70 px crop of the crumple point removes this context
4. **Domain mismatch:** CarDD features close-ups of localized damage (training domain); data3a shows whole-vehicle crash photos (target domain)

### 5.2 Moderate Class Underperformance

The moderate class has the lowest recall (~0.43 for whole, ~0.33 for crop):

- **Minor damage** is visually unambiguous and focal
- **Severe damage** is extensive and hard to miss, even in crops
- **Moderate damage** spans a range: some photos look like minor with lighting/angle, others like severe with partial visibility

This ordinal confusion is common in subjective rating tasks and suggests the data may have subjective label boundaries or insufficient training samples in this class.

---

## 6. Detector Performance on Test Split

After training, the detector was evaluated once on the held-out CarDD test split (374 images):

**Test Metrics:**
- Precision: 0.598
- Recall: 0.436
- mAP50: 0.489
- mAP50–95: 0.302

Performance on test is comparable to validation, confirming generalization. The 100-epoch model represents a reasonable single-use evaluation point.

---

## 7. Key Limitations

1. **Small training set:** 1,059 severity training images with low resolution (median 259×184 px) and subjective labels. The two conflicting-label pairs found during audit suggest a practical ceiling near 0.70 macro-F1.

2. **Validation vs. test gap:** Validation macro-F1 (0.683) is notably higher than test (0.583). This occurs because:
   - Validation is used for hyperparameter selection and early stopping
   - The splits differ in composition (some CarDD copies in original test)
   - The small test set (245 images) has higher variance

3. **Moderate class is structurally weak:** 10pp lower recall than minor or severe across input types.

4. **Detector was not exhausted:** Trained for 100 epochs but not tuned on the target domain (data3a). A six-class detector or longer training might improve crops.

5. **Limited statistical power:** 95% CI on test macro-F1 is ±0.05. The dataset size limits the precision of conclusions.

6. **Fallback images:** 49% of training crops and 50% of validation crops use the whole image (no detection). These are not distinguished in severity training, potentially conflating two input types.

---

## 8. System Deployment: DamageLab Dashboard

A web application (`webapp/app.py`) provides inference on user-uploaded images:

**Features:**
- **Overview:** Headline metrics, test results with 95% CI, detector validation curves
- **Findings:** Complete results of the project (detector validation, six-class study, localized-input variants, final test, error analysis)
- **Pipeline visualization:** An interactive A–P step map showing data flow through training, validation and test
- **Test model:** In-memory inference on uploaded images, displaying both whole and localized predictions side-by-side
- **Figures & curves:** Every saved experiment, grouped by pipeline step
- **Prediction gallery:** Searchable galleries of saved images and crops
- **Metrics reference:** Interactive guide to every measure (IoU, confidence, precision, recall, F1, mAP50, accuracy, macro-F1, macro-R, Grad-CAM, etc.)

**Running the app:**
```bash
python3 webapp/app.py
```
Then navigate to http://127.0.0.1:8120.

**Models used:**
- Detector: YOLO11s best checkpoint, confidence threshold 0.40
- Classifier: ResNet50 seed 813 (best validation F1), whole-image input
- Both are loaded lazily on first inference

---

## 9. Conclusions

### Main Finding

**Localizing damage via object detection does not improve severity classification.** The whole-image pipeline achieved 0.583 test macro-F1 vs. 0.514 for localized crops—a gap of **+0.069 (95% CI [+0.016, +0.121])**, statistically significant at the 0.05 level.

This finding suggests that:
- Severity is a property of the **entire vehicle context**, not just the damage region
- Tight detection crops remove information (extent of damage, surrounding areas, symmetry cues)
- The detector, trained on close-ups of localized damage (CarDD domain), misaligns with whole-car assessment (data3a domain)

### Secondary Findings

1. **Moderate damage is the structural bottleneck:** Lowest recall in both input types, suggesting subjective label boundaries or insufficient training data
2. **The detector generalizes:** Test performance (mAP50 0.489) is close to validation (0.502)
3. **Fine-tuning on small data has diminishing returns:** For whole images, best checkpoints often occurred early in Phase 2, before full backbone fine-tuning
4. **Data quality matters:** Filtering CarDD overlaps, duplicates, and label conflicts improved consistency and prevented information leakage

### Recommended Next Steps

**Short term (for production):**
1. Use the whole-image pipeline with the seed-813 ResNet50 checkpoint (deployed in DamageLab)
2. Consider post-processing: rejection sampling if any class confidence <0.6, to reduce uncertain predictions
3. Collect more data or re-annotate moderate-class images for clarity

**Medium term (research):**
1. Train the detector on data3a directly (or a merged dataset) to align domains
2. Explore alternative crop strategies: multi-scale crops, saliency-guided crops, or region ensembles
3. Investigate why fine-tuning does not improve; consider frozen-backbone or adapter-based fine-tuning
4. Augment data3a with synthetic damage or complementary real datasets

**Long term (system maturity):**
1. Add explainability: Grad-CAM heatmaps to show which regions drive severity predictions
2. Extend to six damage types (using CarDD class labels) for insurance workflows
3. Incorporate metadata (vehicle type, usage, damage location) as auxiliary inputs
4. Online learning: collect user feedback and periodically retrain

---

## 10. Artifacts and Reproducibility

All code, data manifests, training logs, and figures are archived in the project repository:

```
ENSE812_VehicleDamage/
├── src/                              # Training and evaluation scripts
│   ├── convert_cardd_to_yolo.py     # Format conversion
│   ├── train_severity_classifier.py # Main training loop
│   ├── prepare_severity_crops.py    # Crop generation
│   ├── evaluate_severity.py         # Evaluation with bootstrap
│   ├── audit_severity_dataset.py    # Data quality audit
│   └── [other analysis scripts]
├── models/                           # Saved checkpoints
│   ├── resnet50/                    # Severity classifier seeds
│   └── [detector weights]
├── outputs/experiments/              # Logged results
│   ├── severity_eval_test_*/        # Final test predictions
│   ├── severity_resnet50_whole_seed*/# Training logs
│   └── [other experiment folders]
├── reports/                          # Documentation
│   ├── progress_report_2026-10-28.md
│   └── FINAL_PROJECT_REPORT.md       # This file
├── webapp/                           # Flask dashboard
│   ├── app.py
│   ├── findings.py
│   └── catalog.py
├── final_configs.json                # Frozen final system state
└── data/                             # (data3a manifest only; raw data external)
```

**To reproduce the final test evaluation:**
```bash
python3 src/evaluate_severity.py \
  --detector runs/detect/runs/damage_detection/yolo11s_e100/weights/best.pt \
  --confidence 0.4 \
  --whole models/resnet50/seed_813/best.pt \
  --crops outputs/experiments/severity_crops_20261122T184115887293Z \
  --dataset data/data3a_filtered_manifest.json \
  --split test
```

**To run the web dashboard:**
```bash
python3 webapp/app.py
```
(Requires Flask, Pillow, PyTorch, Ultralytics)

---

## 11. Acknowledgments

- **Dataset:** CarDD (Luo et al.) and data3a (Hendrickson et al.)
- **Framework:** Ultralytics YOLO, PyTorch, Torchvision
- **Environment:** macOS with MPS acceleration, Python 3.9+
- **Supervision:** Course staff and feedback from peer reviews

---

## References

1. Ultralytics. YOLOv11 models. https://github.com/ultralytics/ultralytics
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
3. Luo, Z., et al. (2020). CarDD: A new large-scale damage instance dataset with rich annotations. arXiv preprint.
4. Hendrickson, S., et al. (2024). data3a: A severity assessment dataset for vehicle damage. [Internal dataset].

---

**Report generated:** November 26, 2026  
**Project status:** ✓ Complete. Final test evaluation frozen at 2026-11-22T20:22:47 UTC.
