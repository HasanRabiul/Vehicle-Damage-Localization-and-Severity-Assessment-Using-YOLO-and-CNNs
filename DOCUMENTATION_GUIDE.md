# Documentation Reading Guide

**Vehicle Damage Localization and Severity Assessment Project**  
ENSE 812 · Fall 2026

---

## Quick Navigation by Role

### 👨‍🎓 Student / New to Project

**Start here (5 min read):**
1. [`README.md`](README.md) — Project overview, quick start, structure

**Then read (15 min):**
2. [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) — Key finding explained in plain language

**Next (30 min):**
3. [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) — All results as tables and charts

**Finally (60 min):**
4. [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — Complete technical report with methods and analysis

**Run the code (10 min):**
```bash
python3 webapp/app.py
# Then explore http://127.0.0.1:8120
```

---

### 👨‍🏫 Instructor / Peer Reviewer

**Assessment checklist:**
1. ✓ [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — Methodology, results, and limitations
2. ✓ [`src/`](src/) — Training and evaluation scripts (well-commented)
3. ✓ [`outputs/experiments/`](outputs/experiments/) — All saved results and logs
4. ✓ [`final_configs.json`](final_configs.json) — Frozen final system configuration
5. ✓ [`webapp/app.py`](webapp/app.py) — Interactive dashboard with all findings

**Key evaluation points:**
- Research question clearly addressed: Whole > Crop (p < 0.05)
- Statistical rigor: Bootstrap CI, three seeds, test-set frozen
- Dataset quality: Audit found and filtered 56 problematic images
- Code reproducibility: All scripts runnable with manifest-based data selection
- Documentation: Complete reports, code comments, and dashboard

---

### 🏭 Practitioner / Product Developer

**To deploy:**
1. Read [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) (findings only)
2. Review [`final_configs.json`](final_configs.json) (system state)
3. Run [`webapp/app.py`](webapp/app.py) (inference interface)

**To integrate into production:**
```python
# See webapp/pipeline.py for inference API
from PIL import Image
from webapp.pipeline import predict_severity

img = Image.open("vehicle.jpg")
result = predict_severity(img, use_whole=True)
print(f"Severity: {result['class']}")
print(f"Confidence: {result['confidence']:.1%}")
```

**To re-train:**
- Review [`README.md`](README.md) → Reproducibility section
- Run scripts in `src/` with your own data

---

### 📊 Researcher / Paper Writer

**Core contribution:**
1. [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — Methodology and findings
2. [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) — All tables and results
3. [`outputs/experiments/severity_eval_test_*/`](outputs/experiments/) — Raw predictions and confusion matrices

**Citation:**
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
- YOLOv11: Ultralytics
- ResNet50: He et al. (2016)
- CarDD dataset: Luo et al. (2020)

---

## Document Descriptions

### [`README.md`](README.md) — Main Entry Point

**Length:** 8 pages | **Read time:** 15 min  
**Audience:** Everyone

Contains:
- Project overview and research question
- Quick start (installation, running the web app)
- System pipeline (detector + classifier architecture)
- Key results (table of main findings)
- Dataset summary
- Reproducibility instructions
- Limitations and future work

**Best for:** Getting oriented, running the system, understanding high-level architecture.

---

### [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) — High-Level Finding

**Length:** 5 pages | **Read time:** 10 min  
**Audience:** Decision-makers, instructors, reviewers

Contains:
- The question and answer (whole > crop)
- Why it matters (severity depends on context)
- Key results (table, per-class breakdown)
- Supporting evidence (cross-input analysis, error patterns)
- Limitations and implications
- Deployment checklist

**Best for:** Understanding the core finding quickly, seeing supporting evidence at a glance, project status check.

---

### [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) — Results Deep Dive

**Length:** 10 pages | **Read time:** 30 min  
**Audience:** Technical reviewers, researchers

Contains:
- Key finding (with confidence interval)
- System architecture diagram
- Dataset summary (CarDD + data3a)
- Model specifications (YOLO11s, ResNet50)
- Detector performance (validation, threshold trade-offs)
- Severity classification results (whole vs. crop, per-class metrics, confusion matrices)
- Cross-input analysis (what happens when you switch input types)
- Training dynamics (convergence, fine-tuning benefit)
- Error analysis (why crops fail, moderate class weakness)
- Statistical confidence explanation
- Limitations and recommendations

**Best for:** Detailed understanding of all results, tables and metrics, error analysis patterns, statistical methodology.

---

### [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — Complete Technical Report

**Length:** 14 pages | **Read time:** 60 min  
**Audience:** Technical audience, complete documentation

Contains:
- Executive summary
- Project motivation and objectives
- Datasets and data quality (audit details)
- System pipeline (all three stages: detection, cropping, classification)
- Experimental results (test performance, cross-input evaluation, training dynamics)
- Analysis: why crops hurt (visual patterns, domain mismatch)
- Detector performance on test split
- Limitations (7 specific limitations with impact analysis)
- System deployment (web app features)
- Conclusions (findings, secondary findings, next steps)
- Artifacts and reproducibility (directory structure, reproduction commands)
- Acknowledgments and references

**Best for:** Comprehensive understanding, paper writing, complete reproducibility, referee feedback, historical record.

---

### [`reports/progress/progress_report_2026-10-28.md`](reports/progress/progress_report_2026-10-28.md) — Interim Checkpoint

**Length:** 6 pages | **Date:** October 28, 2026  
**Audience:** Historical reference

Contains:
- Round 1 results (before final test evaluation)
- Detector validation results
- Severity dataset audit findings
- Preliminary whole vs. crop comparison (validation only)
- Limitations and next steps (as of October 28)
- Artifact directory listing

**Best for:** Understanding project evolution, seeing what changed between rounds, baseline results before final test.

---

## Key Results: Where to Find Them

### "What was the main finding?"
→ [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) (1st section)

### "Show me all the numbers."
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) (Sections 1–4)

### "What are the confidence intervals?"
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Statistical Confidence

### "Why does whole outperform crop?"
→ [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 5 (Analysis)  
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Why Crops Underperform

### "What's the per-class breakdown?"
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Severity Classification → Per-Class Recall

### "How does moderate class perform?"
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Moderate Class: Structurally Weak

### "Show me the confusion matrix."
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Confusion matrices (whole and crop)

### "What are the limitations?"
→ [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 7  
→ [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Limitations Summary

### "What should we do next?"
→ [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 11 (Conclusions)  
→ [`README.md`](README.md) → Limitations and Future Work

---

## Recommended Reading Paths

### Path 1: "I have 10 minutes"
1. [`README.md`](README.md) → Overview section
2. [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) → "The Question" and "The Answer"

**Result:** Understand the core finding and why it matters.

---

### Path 2: "I have 30 minutes"
1. [`README.md`](README.md) → Quick Start + System Pipeline
2. [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) → All sections
3. [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Key Results + Why Crops Underperform

**Result:** Understand the finding, see detailed results and error analysis.

---

### Path 3: "I have 90 minutes (comprehensive review)"
1. [`README.md`](README.md) → Entire document
2. [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) → Entire document
3. [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Entire document
4. [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Sections 1–7

**Result:** Comprehensive understanding of motivation, methods, results, and analysis.

---

### Path 4: "I'm reproducing the work"
1. [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 10 (Artifacts and Reproducibility)
2. [`README.md`](README.md) → Reproducibility section
3. [`src/`](src/) → Review training and evaluation scripts
4. [`final_configs.json`](final_configs.json) → System configuration
5. Run reproduction commands from README.md

**Result:** Step-by-step instructions to regenerate all results.

---

### Path 5: "I'm deploying to production"
1. [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) → "Practical Implications" section
2. [`README.md`](README.md) → Usage Examples
3. [`final_configs.json`](final_configs.json) → Deployment configuration
4. Run [`webapp/app.py`](webapp/app.py) for live inference

**Result:** Deployment-ready system with understanding of trade-offs.

---

## Document Statistics

| Document | Pages | Words | Main Points |
|----------|-------|-------|------------|
| [`README.md`](README.md) | 8 | 3,900 | Project overview, quick start, reproduction |
| [`EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) | 5 | 2,600 | Main finding, evidence, implications |
| [`SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) | 10 | 5,000 | All results as tables and explanations |
| [`FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) | 14 | 7,500 | Complete methodology, results, analysis |
| **Total** | **37** | **19,000** | Comprehensive project documentation |

---

## How to Use This Guide

**Choose based on:**
- **Time available:** 10 min / 30 min / 90 min / full deep dive?
- **Role:** Student / Instructor / Practitioner / Researcher?
- **Goal:** Understand finding / See results / Deploy / Reproduce?

**Then follow the recommended path.**

**Questions while reading?**
- Glossary of terms: See [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Metric definitions
- More details: Check [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Table of contents
- Interactive exploration: Run [`webapp/app.py`](webapp/app.py) → "Metrics explained" tab

---

## Quick Reference: One-Line Summaries

| Document | One-liner |
|----------|-----------|
| [`README.md`](README.md) | "How to understand and run the project" |
| [`EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md) | "Here's what we found and why it matters" |
| [`SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) | "Every number and table, explained" |
| [`FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) | "Complete methodology, results, and analysis" |
| [`progress_report_2026-10-28.md`](reports/progress/progress_report_2026-10-28.md) | "Round 1 checkpoint before final test" |

---

## Support

**Where to find information:**

| Question | Answer Location |
|----------|-----------------|
| How do I run this? | [`README.md`](README.md) → Quick Start |
| What was tested? | [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 3 (Datasets) |
| What were the results? | [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Severity Classification |
| How confident are we? | [`reports/SUMMARY_AND_FIGURES.md`](reports/SUMMARY_AND_FIGURES.md) → Statistical Confidence |
| How do I reproduce this? | [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) → Section 10 |
| What comes next? | [`README.md`](README.md) → Limitations and Future Work |
| Where are the figures? | [`outputs/experiments/`](outputs/experiments/) |
| Where is the code? | [`src/`](src/) and [`webapp/`](webapp/) |

---

**Happy reading!**  
Choose your path above based on your time and role. Start with the Executive Summary if you're unsure.

**Last updated:** November 26, 2026
