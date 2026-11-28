# Project Summary and Key Figures

**Vehicle Damage Localization and Severity Assessment**  
ENSE 812 · Fall 2026 · Rabiul Hasan

---

## Key Finding at a Glance

**Research Question:** Does localizing damage improve severity classification?

**Answer:** **No.** Whole images outperform localized crops by **+0.069 macro-F1** (95% CI [+0.016, +0.121]).

| Metric | Whole Image | Localized Crop | Difference |
|--------|-------------|----------------|-----------|
| **Test Macro-F1** | **0.583** | 0.514 | **+0.069** |
| Test Accuracy | 57.7% | 51.0% | +6.7pp |
| Test Ordinal MAE | 0.448 | 0.531 | +0.083 |

---

## System Architecture

```
┌─────────────────┐
│  Input Image    │
│  (Vehicle)      │
└────────┬────────┘
         │
    ┌────▼─────────────────────────┐
    │  YOLO11s Damage Detector      │  mAP50: 0.502
    │  (Confidence ≥ 0.40)          │
    └────┬──────────────┬───────────┘
         │              │
    ┌────▼────┐    ┌────▼────────────────┐
    │ Detected │    │ No Detection →      │
    │  Boxes   │    │ Use Whole Image     │
    └────┬────┘    └─────────────────────┘
         │
    ┌────▼──────────────────────────┐
    │  Extract & Pad Crop (30%)      │
    │  Resize to 224×224             │
    └────┬──────────────┬────────────┘
         │              │
    ┌────▼────────┐    │
    │ Localized    │    │
    │   Input      │    │
    └────┬────────┘    │
         │             │
    ┌────▼──────────────▼─────────────────┐
    │  ResNet50 Severity Classifier        │  Test Macro-F1:
    │  (Whole vs. Localized)              │  0.583 vs. 0.514
    │  3-class output: Minor/Moderate/    │
    │  Severe                              │
    └────┬────────────────────────────────┘
         │
    ┌────▼─────────────────┐
    │  Severity Score &     │
    │  Confidence           │
    └───────────────────────┘
```

---

## Dataset Summary

### CarDD (Damage Detection)

| Aspect | Value |
|--------|-------|
| **Source** | Luo et al., 2020 |
| **Task** | 6-class damage detection (merged to 1 class here) |
| **Training images** | 2,816 |
| **Validation images** | 810 |
| **Test images** | 374 (not used in this study) |
| **Format** | YOLO (txt annotations) |
| **Damage types** | Dent, scratch, crack, breakage, rust, paint transfer |

### data3a (Severity Labels)

| Aspect | Value |
|--------|-------|
| **Source** | Internal; Hendrickson et al. |
| **Task** | 3-class severity classification (image-level) |
| **Original size** | 1,599 images |
| **After audit** | 1,543 images (56 excluded) |
| **Split: Train** | 1,059 images (355M / 363Mo / 341S) |
| **Split: Val** | 239 images (75M / 75Mo / 89S) |
| **Split: Test** | 245 images (67M / 86Mo / 92S) |
| **Median resolution** | 259×184 px |
| **Quality issues found** | 16 duplicates, 9 leakage, 4 label conflicts, 27 CarDD copies |

---

## Model Architectures

### Detector: YOLOv11s

| Component | Specification |
|-----------|---------------|
| **Framework** | YOLOv11 (Ultralytics) |
| **Size variant** | Small (11M parameters) |
| **Backbone** | CSPDarknet + C2f blocks |
| **Neck** | PAN |
| **Head** | Decoupled detection head |
| **Input** | Variable (auto-pad to 32×) |
| **Output** | Boxes + confidence (single class) |
| **Training** | 100 epochs, SGD with momentum, cosine LR annealing |

### Classifier: ResNet50

| Component | Specification |
|-----------|---------------|
| **Framework** | PyTorch / Torchvision |
| **Architecture** | ResNet50 (bottleneck blocks) |
| **Layers** | 50 deep (input → 4 residual stages → global avg pool → FC) |
| **Pretrain** | ImageNet (transfer learning) |
| **Input** | 224×224 RGB |
| **Output** | 3-class logits (softmax) |
| **Training Phase 1** | 5 epochs, backbone frozen |
| **Training Phase 2** | Up to 25 epochs, full fine-tune, early stopping |
| **Optimizer** | AdamW (lr 1e-4) |
| **Loss** | CrossEntropyLoss with label smoothing (ε=0.1) |

---

## Detector Performance

### Validation Results (810 images)

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| **Precision** | 0.610 | Of detections, 61% are true damage |
| **Recall** | 0.442 | Of ground-truth damage, 44% detected |
| **mAP50** | 0.502 | Average precision at IoU ≥ 0.5 |
| **mAP50-95** | 0.313 | Average across IoU 0.5–0.95 |
| **F1 (at 0.5)** | 0.517 | Harmonic mean of precision and recall |

### Confidence Threshold Trade-off

Lower confidence → higher recall, more false positives. Higher confidence → lower false positives, miss smaller/faint damage.

| Confidence | Precision | Recall | Boxes/image | Use case |
|-----------|-----------|--------|-------------|----------|
| 0.001 | 1.4% | 96.1% | 149 avg | No; too many false positives |
| 0.100 | 37.8% | 60.4% | 2.1 avg | Extreme recall; for exhaustive coverage |
| **0.250** | 66.3% | 44.0% | 0.6 avg | Moderate trade-off |
| **0.400** | ~75% | ~35% | ~0.3 avg | **Selected for severity pipeline** |
| 0.500 | 85.7% | 25.5% | 0.2 avg | High precision; miss small damage |

Selected **0.40** as a reasonable balance for severity pipeline.

---

## Severity Classification: Detailed Results

### Test Performance (mean ± 95% bootstrap CI over 3 seeds)

#### Global Metrics

| Metric | Whole Image | Localized Crop | Δ | Significance |
|--------|-------------|----------------|---|--------------|
| **Macro-F1** | 0.583 [0.533–0.631] | 0.514 [0.465–0.562] | **+0.069** | ✓ Significant at α=0.05 |
| Accuracy | 57.7% | 51.0% | +6.7pp | — |
| Ordinal MAE | 0.448 | 0.531 | +0.083 | — |
| Weighted F1 | 0.586 | 0.521 | +0.065 | — |

#### Per-Class Recall

Shows which severity levels are detected:

| Class | Whole | Crop | Δ | Comment |
|-------|-------|------|---|---------|
| **Minor** | 0.81 | 0.66 | +0.15 | High and confident both |
| **Moderate** | 0.43 | 0.33 | +0.10 | Weak; hardest to classify |
| **Severe** | 0.55 | 0.57 | -0.02 | Similar; both struggle |

#### Confusion: Whole Image (Test, seed 813)

```
Predicted:    Minor  Moderate  Severe
Ground Truth
Minor           54        12        1        (recall: 81%)
Moderate        13        37       36        (recall: 43%)
Severe           5        37       50        (recall: 55%)
```

Mistakes are mostly adjacent levels (minor↔moderate or moderate↔severe), not extreme.

#### Confusion: Localized Crop (Test, seed 813)

```
Predicted:    Minor  Moderate  Severe
Ground Truth
Minor           44        18        5        (recall: 66%)
Moderate        24        28       34        (recall: 33%)
Severe           9        28       55        (recall: 60%)
```

Crop version loses more minor/moderate distinctions.

### Validation vs. Test (Why Test is Lower)

| Input | Validation Macro-F1 | Test Macro-F1 | Gap | Reason |
|-------|------------------|--------------|-----|--------|
| Whole | 0.683 ± 0.002 | 0.583 | -0.100 | Early stopping on val; small dataset overfitting |
| Crop | 0.646 ± 0.007 | 0.514 | -0.132 | More overfitting on crop variant |

Validation metrics are optimistic because:
- Hyperparameters and stopping point chosen on validation
- Splits differ in composition (some images filtered from original test)
- Validation has only 239 images; test has 245 (small sample variance)

---

## Cross-Input Analysis

### Question: Does training input matter?

**Test Macro-F1 (Evaluated on Test Split):**

| Trained On | Eval: Whole | Eval: Crop | Loss from cropping |
|-----------|------------|-----------|-------------------|
| Whole image | 0.583 | 0.528 | -0.055 |
| Crop input | 0.570 | 0.514 | -0.056 |

**Finding:** Every classifier loses ~0.05–0.06 macro-F1 when input is cropped at test time, regardless of training input. This suggests the information loss from cropping is fundamental, not training-dependent.

---

## Why Crops Underperform: Error Analysis

### Visual Patterns in YOLO Crops

1. **Wrong regions detected:** 
   - Detector boxes wheels, headlights, panel edges rather than core damage
   - Some crops capture only 50×70 px of a crumple

2. **Poor detection on wrecked cars:**
   - Heavily damaged vehicles yield few or no boxes
   - Falls back to whole image (49% of severity training images)

3. **Information loss:**
   - Severity is about **extent of damage** (how much of vehicle is affected)
   - Crop removes context about surrounding undamaged areas
   - Symmetry cues (asymmetry = severe) are lost

4. **Domain mismatch:**
   - Detector trained on CarDD: close-ups of localized damage
   - Classifier evaluates data3a: whole-vehicle crash photos
   - Domains fundamentally different

### Moderate Class: Structurally Weak

Recall on moderate: 0.43 (whole), 0.33 (crop) vs. 0.81 (minor), 0.55 (severe).

**Why?**
- Minor damage is focal and unambiguous
- Severe damage is extensive and hard to miss
- Moderate is a **continuum:** some photos look minor with lighting/angle, others look severe with partial occlusion
- Dataset may have subjective label boundaries (found 2 conflicting-label pairs during audit)
- Only 363 training images of moderate (vs. 355 minor, 341 severe)

---

## Training Dynamics

### Convergence Behavior

| Variant | Metric | Mean | Std Dev | Best Epoch | Trend |
|---------|--------|------|---------|-----------|-------|
| Whole image | Val F1 | 0.683 | 0.002 | ~15 | Plateaus, slight decline after 20 |
| Crop input | Val F1 | 0.646 | 0.007 | ~18 | Slower convergence, more variance |

### Fine-tuning Benefit

For ResNet50 on small data (1,059 images):

| Input | Phase 1 (Frozen) Best F1 | Phase 2 (Fine-tune) Best F1 | Gain |
|-------|-------------------------|---------------------------|------|
| Whole image | 0.638 (seed 812: 0.643, 813: 0.635, 814: 0.635) | 0.683 | +0.045 |
| Crop input | 0.618 | 0.646 | +0.028 |

For 2 of 3 whole-image seeds, **best checkpoint came early in Phase 2**, before full backbone unfrozen. Suggests limited benefit from large-scale fine-tuning on tiny dataset.

---

## Statistical Confidence

### Bootstrap Methodology

For test split (245 images):
- Resample images with replacement, 2,000 iterations
- Compute macro-F1 for each resample
- Percentile CI: 2.5th and 97.5th percentile of 2,000 values
- One seed per CI (seed 812 for bootstrap; mean over seeds for final estimate)

### Confidence Interval Interpretation

```
Whole image:  0.583 [0.533, 0.631]
              ======
              mean (seed 813)

              |████████████|  95% CI on test macro-F1
              0.5           0.65
```

We are 95% confident that if we were to repeat the experiment on the same distribution, the whole-image F1 would fall between 0.533 and 0.631.

**CI width ±0.05:** Small test set (245 images) limits precision.

---

## Limitations Summary

| Limitation | Impact | Mitigation |
|-----------|--------|-----------|
| **Small dataset** | Only 1,059 severity training images; practical F1 ceiling ~0.70 | Collect more data or use semi-supervised learning |
| **Low resolution** | Median 259×184 px; modern cameras 4K+; loses fine-grained cues | Gather higher-resolution images; super-resolution preprocessing |
| **Moderate class is weak** | Recall 0.43; hardest class to classify | Re-annotate for clarity; collect more moderate examples |
| **Detector domain mismatch** | Trained on CarDD close-ups; data3a is whole-vehicle crash photos | Fine-tune detector on data3a or use multi-task learning |
| **Single detector (100 epochs)** | Not fully converged or domain-adapted | Train longer; use six-class detector; fine-tune on target domain |
| **Statistical power** | 245-image test → ±0.05 CI width; borderline significance | Collect larger test set for sharper estimates |
| **No explainability** | Why did it get this prediction? | Add Grad-CAM heatmaps; feature visualization |

---

## Recommendations for Future Work

### Immediate (Production Deploy)
1. Use whole-image pipeline (seed 813 checkpoint)
2. Add confidence thresholding: reject predictions where any class < 0.6
3. Gather user feedback for active learning

### Short Term (1–2 months)
1. Collect 2–3× more data3a images, especially moderate class
2. Fine-tune detector on data3a with six damage types
3. Add Grad-CAM visualization for model transparency
4. Experiment with multi-scale crops and saliency-guided cropping

### Medium Term (1–2 semesters)
1. Use domain adaptation: adversarial fine-tuning or pseudo-labeling on data3a
2. Explore crop ensembles: predict on crops of different sizes and positions
3. Inject metadata (vehicle type, damage location) as auxiliary input
4. Implement online learning: periodically retrain on user-validated predictions

### Long Term (Publication/Production)
1. Extend to six damage types with damage-specific severity (e.g., "minor scratch" vs. "severe dent")
2. Build end-to-end system: damage localization + classification + insurance claim generation
3. Deploy on mobile edge (TensorFlow Lite, CoreML) for field agents
4. Publish findings on crop vs. whole-image learning; contribute benchmark dataset

---

## Repository Navigation

**Start here:**
- README.md — Quick start and project overview
- FINAL_PROJECT_REPORT.md — Complete technical report (this document's expanded version)

**Run experiments:**
- `webapp/app.py` — Interactive dashboard
- `src/train_severity_classifier.py` — Reproduce training
- `src/evaluate_severity.py` — Evaluate test set

**Understand results:**
- `outputs/experiments/` — All saved figures, logs, CSVs
- `webapp/findings.py` — Load and display results
- `final_configs.json` — Frozen system configuration

**Data and models:**
- `data/data3a_filtered_manifest.json` — Which images were used
- `models/resnet50/seed_813/` — Best whole-image classifier
- `runs/detect/runs/damage_detection/yolo11s_e100/` — Detector

---

**Project Status:** ✓ Complete  
**Final Test Frozen:** 2026-11-22T20:22:47 UTC  
**Report Date:** November 26, 2026
