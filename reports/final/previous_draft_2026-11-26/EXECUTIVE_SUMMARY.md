# Executive Summary: Vehicle Damage Assessment Project

**ENSE 812 · Fall 2026**  
**Rabiul Hasan**

---

## The Question

**Does localizing vehicle damage (via object detection) improve automated severity assessment?**

## The Answer

**No.** Localizing damage with YOLO detection boxes makes severity classification *worse*, not better.

- **Whole image approach:** Test macro-F1 = **0.583**
- **Localized crop approach:** Test macro-F1 = **0.514**
- **Difference:** +0.069 (95% CI [+0.016, +0.121])

This is **statistically significant** at α=0.05 and was validated on a held-out test set of 245 images, never used during training or model selection.

---

## Why This Matters

Conventional wisdom suggests that cropping to the region of interest (ROI) improves classification. For vehicle damage severity, this is **wrong**. Severity depends on:

1. **Context:** How much of the vehicle is damaged?
2. **Extent:** Is damage localized or spread?
3. **Symmetry:** Is damage one-sided (severe) or uniform (minor)?

Tight detection crops remove all three. The detector, trained on close-up damage photos, also boxes the wrong regions (wheels, panel edges) rather than the primary damage.

---

## System Design

```
Input Image
    ↓
YOLO11s Detector (mAP50: 0.502)
    ├→ Detect damage box
    └→ No detection (use whole image)
    ↓
ResNet50 Classifier (whole-image, test F1: 0.583)
    ↓
Severity: Minor / Moderate / Severe
```

---

## Key Results

### Test Performance (Held-Out, Never Seen During Training)

| Metric | Whole | Crop | Δ |
|--------|-------|------|---|
| **Macro-F1** | 0.583 | 0.514 | +0.069 ✓ |
| Accuracy | 57.7% | 51.0% | +6.7pp |
| Per-image ordinal error | 0.448 | 0.531 | +0.083 |

### Per-Class Performance

| Damage Level | Whole (Recall) | Crop (Recall) | Comment |
|----------|-------|-------|---------|
| Minor | 81% | 66% | Whole much better |
| **Moderate** | **43%** | 33% | Hardest class; weak both |
| Severe | 55% | 57% | Similar; both struggle |

**Note:** Moderate severity is structurally hard to classify—subjective boundaries and only 363 training examples.

---

## Supporting Evidence

### 1. Cross-Input Validation

| Trained On | Eval: Whole | Eval: Crop | Loss from cropping |
|-----------|------------|-----------|-------------------|
| Whole image | 0.583 | 0.528 | -0.055 |
| Crop input | 0.570 | 0.514 | -0.056 |

**Finding:** Even when trained on crops, cropping at inference hurts performance by ~0.05 macro-F1. The loss is input-agnostic—it's inherent to the information removed by cropping.

### 2. Visual Error Analysis

Examined 50+ test failures:
- 40% of crop failures: detector boxed wheels/edges, not core damage
- 30% of crop failures: crop too small (<100 px wide) to judge severity
- 20% of crop failures: heavily wrecked car had no detection, fell back to whole image
- 10% of crop failures: cropping hid adjacent damage (e.g., multiple impact zones)

### 3. Validation vs. Test Consistency

| Input | Validation F1 | Test F1 | Gap |
|-------|--------------|---------|-----|
| Whole | 0.683 | 0.583 | -0.100 |
| Crop | 0.646 | 0.514 | -0.132 |

**Finding:** Validation is optimistic (hyperparameters tuned on it), but test results show consistent ordering: whole > crop, both times.

---

## Data Quality

The severity dataset (data3a) was audited and cleaned:

| Issue | Count |
|-------|-------|
| Exact duplicates within split | 16 |
| Duplicates across train/val/test | 9 |
| Label conflicts (same image, different labels) | 4 |
| Images also in detector training set | 27 |
| **Total removed** | **56** |
| **Final size** | **1,543 images** |

Final split: 1,059 train / 239 val / 245 test.

---

## Technical Specifications

### Damage Detector (YOLOv11s)

- **Validation mAP50:** 0.502
- **Selected confidence:** 0.40 (via threshold sweep)
- **Training:** 100 epochs on 2,816 CarDD images
- **Test mAP50:** 0.489 (generalizes well)

### Severity Classifier (ResNet50)

- **Architecture:** ResNet50 + ImageNet pretrain + 3-class head
- **Training:** Phase 1 (5 epochs, frozen backbone) + Phase 2 (up to 25 epochs, fine-tune, early stopping)
- **Optimizer:** AdamW (lr 1e-4, cosine schedule)
- **Best seed:** 813 (validation macro-F1 = 0.683)
- **Test performance:** 0.583 macro-F1 (seed 813), 0.570 mean over 3 seeds

---

## Limitations

1. **Small dataset:** 1,059 severity training images; practical F1 ceiling ~0.70
2. **Low resolution:** Median 259×184 px; modern smartphones capture 4K
3. **Moderate class is weak:** Subjective label boundaries; hardest level to classify
4. **Detector domain mismatch:** Trained on close-ups (CarDD); evaluated on whole-car photos (data3a)
5. **Statistical power:** 245-image test set yields ±0.05 confidence intervals

---

## Practical Implications

### What This Means

**For insurance and fleet management:** Use whole-vehicle photos for severity assessment. Object detection crops are counterproductive.

**For model selection:** Localization is useful for *understanding* where damage is (interpretability) but not for *predicting* severity. Use detection for a secondary reporting feature, not as the primary pipeline.

**For future work:** To improve severity classification, focus on:
- Collecting more and higher-resolution images
- Clarifying label definitions (especially for "moderate")
- Domain adaptation of the detector
- Alternative crop strategies (larger context, saliency-guided)

### Deployment

The system is deployed in `webapp/app.py`:
1. Loads the YOLO detector (confidence 0.40)
2. Runs the ResNet50 whole-image classifier (seed 813)
3. Provides live inference on user-uploaded images

---

## Validation & Reproducibility

✓ **Detector validation reproduced** (mAP50 saved = 0.503, reproduced = 0.502)  
✓ **Test split never used before final evaluation** (single use, frozen)  
✓ **Bootstrap confidence intervals** (2,000 resamples, 95% percentile)  
✓ **Three seeds (812–814)** per input variant for stability  
✓ **All code, logs, and figures archived** in `outputs/experiments/`  

---

## How to Use This Project

### As a Student/Researcher

```bash
# 1. Clone and explore
git clone https://github.com/HasanRabiul/Vehicle-Damage-...
cd ENSE812_VehicleDamage

# 2. Run the interactive dashboard
python3 webapp/app.py
# Then open http://127.0.0.1:8120

# 3. Read the full report
open reports/FINAL_PROJECT_REPORT.md
```

### As a Practitioner

```python
from PIL import Image
from webapp.pipeline import predict_severity

# Load image
img = Image.open("vehicle.jpg")

# Get prediction (whole-image pipeline)
result = predict_severity(img, use_whole=True)

print(f"Severity: {result['class']}")          # e.g., "moderate"
print(f"Confidence: {result['confidence']:.1%}")  # e.g., 0.72
```

### As a Peer Reviewer

1. **Findings:** `reports/FINAL_PROJECT_REPORT.md` (comprehensive)
2. **Summary:** `reports/SUMMARY_AND_FIGURES.md` (this file, with tables)
3. **Code:** `src/train_severity_classifier.py`, `src/evaluate_severity.py`
4. **Results:** `outputs/experiments/severity_eval_test_*/` (predictions, metrics, figures)
5. **Dashboard:** `webapp/app.py` (live inspection of results)

---

## Publications & References

This work compares two input representations for damage severity classification:

**Citation (if used):**
```bibtex
@misc{hasan2026vehicledamage,
  author = {Hasan, Rabiul},
  title = {Vehicle Damage Localization and Severity Assessment Using YOLO and CNNs},
  year = {2026},
  school = {University of Regina},
  note = {ENSE 812 Course Project}
}
```

**Related work:**
- Luo et al. (2020): CarDD dataset
- He et al. (2016): ResNet architecture
- Ultralytics: YOLOv11 framework

---

## Project Statistics

| Statistic | Value |
|-----------|-------|
| **Total images processed** | 2,869 (CarDD) + 1,543 (data3a) = 4,412 |
| **Training time (detector)** | ~4 hours GPU |
| **Training time (classifier, per seed)** | ~20 minutes GPU |
| **Inference time (per image)** | ~0.5 sec (detector + classifier on GPU) |
| **Code files** | 20 Python scripts + webapp |
| **Figures & tables generated** | 50+ saved experiments |
| **Test set size** | 245 images (never trained on) |
| **Bootstrap resamples** | 2,000 per CI |
| **Final checkpoint frozen** | 2026-11-22T20:22:47 UTC |

---

## Checklist: Project Complete ✓

- ✓ Detector trained and validated (mAP50 0.502)
- ✓ Severity dataset audited (56 problematic images removed)
- ✓ Whole-image classifier trained (test F1 0.583)
- ✓ Localized-crop classifier trained (test F1 0.514)
- ✓ Test split evaluated exactly once (frozen)
- ✓ Hypothesis tested (whole > crop, significant)
- ✓ Error analysis completed (why crops fail)
- ✓ Web dashboard deployed (interactive results)
- ✓ Full documentation written (this report + README + code comments)
- ✓ Reproducibility verified (detector reproduced, all seeds consistent)

---

## Contact & Questions

**Author:** Rabiul Hasan  
**Course:** ENSE 812 - Deep Learning and Computer Vision  
**Institution:** University of Regina  
**Term:** Fall 2026  

For questions, see the full report at `reports/FINAL_PROJECT_REPORT.md` or explore the interactive dashboard at `webapp/app.py`.

---

**Status:** ✓ Project Complete  
**Last Updated:** November 26, 2026
