# Vehicle Damage Localization and Severity Assessment Using YOLO and CNNs

**Course:** ENSE 812 - Deep Learning and Computer Vision  
**Institution:** University of Regina  
**Term:** Fall 2026  
**Author:** Rabiul Hasan

## Overview

This project implements an end-to-end system for automatic vehicle damage assessment using deep learning:

1. **Damage Detection:** YOLO11s model trained on the CarDD dataset to localize damaged regions
2. **Severity Classification:** ResNet50 classifier trained on the data3a dataset to assess damage severity (minor, moderate, severe)

### Research Question

**Does localizing damage improve severity classification?**

**Answer:** No. The whole-image input outperforms localized crops by **+0.069 macro-F1** (95% CI [+0.016, +0.121]) on the held-out test set.

---

## Quick Start

### Prerequisites

- Python 3.9+
- PyTorch (CPU, GPU, or MPS on Mac)
- OpenCV, Pillow, NumPy, Pandas
- Ultralytics (YOLO implementation)
- Flask (for web dashboard)

### Installation

```bash
# Clone the repository
git clone https://github.com/HasanRabiul/Vehicle-Damage-Localization-and-Severity-Assessment-Using-YOLO-and-CNNs.git
cd ENSE812_VehicleDamage

# Create a Python environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision
pip install ultralytics opencv-python pillow pandas scikit-learn flask matplotlib
```

### Run the Dashboard

```bash
python3 webapp/app.py
```

Then open your browser to **http://127.0.0.1:8120**.

The dashboard includes:
- **Overview:** Summary of findings and test metrics
- **Findings:** Complete result breakdown
- **Pipeline:** Interactive visualization of data flow
- **Test Model:** Live inference on uploaded images
- **Figures & Curves:** All saved experiment results
- **Metrics:** Reference guide for all measures

---

## Project Structure

```
ENSE812_VehicleDamage/
│
├── README.md                        # This file
├── FINAL_PROJECT_REPORT.md          # Comprehensive final report
├── final_configs.json               # Frozen final system configuration
│
├── src/                             # Core pipeline scripts
│   ├── convert_cardd_to_yolo.py    # Convert CarDD COCO → YOLO format
│   ├── train_severity_classifier.py # Train ResNet50 on severity
│   ├── prepare_severity_crops.py    # Generate YOLO detection crops
│   ├── evaluate_severity.py         # Evaluate with bootstrap CI
│   ├── audit_severity_dataset.py    # Data quality checks
│   ├── validate_yolo_baseline.py    # Test detector validation
│   ├── analyze_yolo_thresholds.py   # Confidence threshold sweep
│   ├── visualize_yolo_errors.py     # Error analysis plots
│   └── [other analysis scripts]
│
├── webapp/                          # Flask web application
│   ├── app.py                       # Main application
│   ├── findings.py                  # Load and format results
│   ├── catalog.py                   # Figure metadata
│   ├── pipeline.py                  # Pipeline visualization
│   ├── README.md                    # Webapp documentation
│   ├── templates/                   # HTML templates
│   └── static/                      # CSS, JS, images
│
├── models/                          # Trained checkpoints
│   ├── resnet50/
│   │   ├── seed_812/best.pt
│   │   ├── seed_813/best.pt        # Best seed (validation F1)
│   │   └── seed_814/best.pt
│   └── [detector weights]
│
├── outputs/                         # Experiment logs and results
│   └── experiments/
│       ├── yolo11n_baseline_val_*/        # Detector validation
│       ├── yolo11n_threshold_audit_*/     # Confidence sweeps
│       ├── severity_data3a_audit_*/       # Dataset audit
│       ├── severity_resnet50_whole_seed*/ # Whole-image training
│       ├── severity_resnet50_crop_seed*/  # Crop training
│       ├── severity_eval_test_*/          # Final test evaluation
│       └── [other experiment folders]
│
├── reports/                         # Documentation
│   ├── progress_report_2026-10-28.md  # Interim progress report
│   └── FINAL_PROJECT_REPORT.md        # Final comprehensive report
│
├── data/                            # Data manifests (actual data external)
│   └── data3a_filtered_manifest.json # Images used in severity training
│
├── notebooks/                       # Jupyter exploration (if any)
└── runs/                            # YOLO training outputs (auto-generated)
```

---

## System Pipeline

### Stage 1: Damage Detection (YOLO11s)

**Training:**
- Dataset: CarDD, all damage types → single "damage" class
- Splits: 2,816 train, 810 val, 374 test images
- Model: YOLOv11 small (11M parameters)
- Epochs: 100 with cosine LR annealing
- Augmentation: Mosaic, HSV, rotation, shear, mixup

**Results (Validation):**
| Metric | Value |
|--------|-------|
| Precision | 0.610 |
| Recall | 0.442 |
| **mAP50** | **0.502** |
| mAP50–95 | 0.313 |

**Deployment:**
- Confidence threshold: 0.40 (selected via validation sweep)
- Checkpoint: `runs/detect/runs/damage_detection/yolo11s_e100/weights/best.pt`

### Stage 2: Severity Classification (ResNet50)

**Training:**
- Dataset: data3a with audit-based filtering
- Splits: 1,059 train, 239 val, 245 test images (after filtering)
- Model: ResNet50 with ImageNet pretrain + 3-class output layer
- Two phases:
  - Phase 1 (5 epochs): Output layer frozen backbone
  - Phase 2 (up to 25 epochs): Full fine-tuning with early stopping
- Optimizer: AdamW (lr 1e-4, cosine schedule)
- Loss: Cross-entropy with label smoothing (ε=0.1)
- Seeds: 812, 813, 814 (reproducibility)

**Input Variants:**
1. **Whole Image:** Original photo (224×224)
2. **Localized Crop:** Union of YOLO boxes (conf ≥0.40) padded 30%, scaled to 224×224. Fallback to whole image if no detection.

### Stage 3: Inference

The system runs both classifiers on user-uploaded images and displays:
- Detected damage box (overlay on input)
- Whole-image severity prediction (confidence scores)
- Localized-crop severity prediction (for comparison)

---

## Key Results

### Main Comparison: Whole vs. Crop

**Test Set (held-out, used once):**

| Metric | Whole Image | Localized Crop | 95% CI |
|--------|-------------|----------------|--------|
| Macro-F1 | **0.583** | 0.514 | [+0.016, +0.121] |
| Accuracy | 57.7% | 51.0% | — |
| Ordinal MAE | 0.448 | 0.531 | — |

**Per-Class Recall:**

| Class | Whole | Crop |
|-------|-------|------|
| Minor | 0.81 | 0.66 |
| Moderate | 0.43 | 0.33 |
| Severe | 0.55 | 0.57 |

### Why Crops Underperform

1. **Detector boxes non-focal regions:** Wheels, headlights, panel edges rather than core damage
2. **Small crop size:** Some crops are only 50×70 px, losing extent context
3. **Domain mismatch:** CarDD close-ups vs. data3a whole-vehicle crash photos
4. **Moderate class weakness:** Most errors between adjacent severity levels

---

## Reproducibility

### Generate YOLO Format Data

```bash
python3 src/convert_cardd_to_yolo.py \
  --coco path/to/CarDD_annotations.json \
  --output data/cardd_yolo
```

### Train the Detector

```bash
yolo detect train data=data/cardd_yolo.yaml model=yolo11s.pt epochs=100 device=0
```

### Audit Severity Dataset

```bash
python3 src/audit_severity_dataset.py \
  --data3a path/to/data3a \
  --cardd path/to/CarDD \
  --output outputs/audit_results
```

### Train Severity Classifier

```bash
# Whole image (seeds 812, 813, 814)
python3 src/train_severity_classifier.py \
  --input whole \
  --seed 812 \
  --data-manifest data/data3a_filtered_manifest.json \
  --output models/resnet50/seed_812

# Localized crop
python3 src/prepare_severity_crops.py \
  --detector runs/detect/runs/damage_detection/yolo11s_e100/weights/best.pt \
  --confidence 0.4 \
  --output outputs/experiments/severity_crops_20261122T184115887293Z

python3 src/train_severity_classifier.py \
  --input crop \
  --crop-dir outputs/experiments/severity_crops_20261122T184115887293Z \
  --seed 812 \
  --data-manifest data/data3a_filtered_manifest.json \
  --output models/resnet50_crop/seed_812
```

### Evaluate Final Test Performance

```bash
python3 src/evaluate_severity.py \
  --detector runs/detect/runs/damage_detection/yolo11s_e100/weights/best.pt \
  --confidence 0.4 \
  --whole models/resnet50/seed_813/best.pt \
  --crops outputs/experiments/severity_crops_20261122T184115887293Z \
  --dataset data/data3a_filtered_manifest.json \
  --split test \
  --output outputs/experiments/severity_eval_test_final
```

---

## Data and Models

### Datasets

- **CarDD:** Publicly available from [Luo et al., 2020](https://github.com/Qiming-C/CarDD)
- **data3a:** Contact authors for access or use the filtered manifest in `data/`

### Pretrained Weights

- **YOLOv11s:** Automatically downloaded by Ultralytics
- **ResNet50:** Downloaded from torchvision (ImageNet)
- **Final checkpoints:** See `models/` directory

### Downloading Frozen Checkpoints

Final trained models are stored in the repository:
- Detector: `runs/detect/runs/damage_detection/yolo11s_e100/weights/best.pt`
- Severity (whole, seed 813): `models/resnet50/seed_813/best.pt`

---

## Documentation

### Reports

- **[FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md)** — Comprehensive final report with motivation, methods, results, analysis, and recommendations
- **[progress_report_2026-10-28.md](reports/progress_report_2026-10-28.md)** — Interim progress checkpoint from October 28, 2026

### Web Dashboard

See [webapp/README.md](webapp/README.md) for detailed dashboard features and running instructions.

### Experiment Artifacts

All intermediate results, figures, and training logs are saved under `outputs/experiments/` with structured folder names including timestamp and experiment type.

---

## Usage Examples

### Example 1: Predict on a New Image

```python
from webapp.pipeline import predict_severity
from PIL import Image

# Load image
img = Image.open("vehicle_damage.jpg")

# Run pipeline
result = predict_severity(img, detector_conf=0.4, use_whole=True)

print(f"Severity: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Damage box: {result['box']}")
```

### Example 2: Batch Evaluation

```bash
# Evaluate all test images
python3 src/evaluate_severity.py \
  --detector models/best_detector.pt \
  --classifier models/resnet50/seed_813/best.pt \
  --input whole \
  --test-dir data/test_images \
  --output results/batch_eval
```

### Example 3: Run the Dashboard with Custom Data

Edit `webapp/findings.py` to point to your experiment folder, then:
```bash
python3 webapp/app.py --port 8120
```

---

## Limitations and Future Work

### Known Limitations

1. **Small training dataset:** 1,059 severity images with subjective labels; practical F1 ceiling ~0.70
2. **Low resolution:** Median 259×184 px in data3a; modern phones capture much higher resolution
3. **Moderate class weakness:** Structural imbalance in task; subjective label boundaries
4. **Single detector:** Trained for 100 epochs; not fine-tuned on target domain (data3a)
5. **Statistical power:** 245-image test set yields ±0.05 95% CI; more data would sharpen estimates

### Future Directions

1. **Extend to multi-class detection:** Use all six CarDD damage types for insurance workflows
2. **Domain adaptation:** Fine-tune detector on data3a or use unsupervised methods
3. **Explainability:** Add Grad-CAM visualization of severity predictions
4. **Alternative cropping:** Saliency-guided crops, multi-scale ensemble, or region-aware fusion
5. **Data augmentation:** Synthetic damage synthesis, GAN-based augmentation, or transfer from related domains
6. **Online learning:** Collect user feedback and incrementally retrain

---

## Environment and Dependencies

### Python Packages

```
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
numpy>=1.21.0
pandas>=1.3.0
opencv-python>=4.5.0
pillow>=8.0.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
flask>=2.0.0
```

### Hardware Recommendations

- **GPU:** NVIDIA GPU (CUDA) or Apple Silicon (MPS)
- **RAM:** 16+ GB for training, 8+ GB for inference
- **Storage:** 50 GB for datasets + models + outputs

### Tested Configurations

- macOS 12+ with Apple Silicon (MPS acceleration)
- Ubuntu 20.04 LTS with NVIDIA A100 GPU
- Windows 10/11 with NVIDIA RTX 3090

---

## Citation

If you use this project in your research, please cite:

```bibtex
@misc{hasan2026vehicledamage,
  author = {Hasan, Rabiul},
  title = {Vehicle Damage Localization and Severity Assessment Using YOLO and CNNs},
  year = {2026},
  school = {University of Regina},
  note = {ENSE 812 Course Project}
}
```

---

## License

This project is provided for educational purposes within ENSE 812. The code, documentation, and trained models are available under the MIT License. Please respect the terms of the original CarDD and data3a datasets.

---

## Contact and Support

**Author:** Rabiul Hasan  
**Course:** ENSE 812 - Deep Learning and Computer Vision  
**Institution:** University of Regina  
**Term:** Fall 2026

For questions, feature requests, or bug reports, please open an issue in the repository or contact the course instructor.

---

## Acknowledgments

- **Datasets:** CarDD (Luo et al., 2020) and data3a (Hendrickson et al.)
- **Framework:** PyTorch, Ultralytics YOLO, Torchvision
- **Course:** ENSE 812 at the University of Regina
- **Supervision:** Course staff and instructors

---

**Last Updated:** November 26, 2026  
**Status:** ✓ Project Complete
