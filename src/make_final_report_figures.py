"""Figures for the final report, drawn only from saved outputs."""
import csv, json, shutil, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'reports/final/figures'; E = ROOT/'outputs/experiments'; R = ROOT/'runs/detect/runs/damage_detection'
sys.path.insert(0, str(ROOT/'webapp')); from findings import findings
F = findings(ROOT)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
C = {'yolo11n_initial': '#8a958f', 'yolo11n_e100': '#2a78d6', 'yolo11s_e100': '#067568', 'yolo11s_e100_repeat': '#7fb8ae', 'yolo11s_6cls_e100': '#eb6834'}

# 1. Detector training curves
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for name, label in [('yolo11n_initial', 'YOLO11n, 10 epochs (round 1)'), ('yolo11n_e100', 'YOLO11n, 100 epochs'), ('yolo11s_e100', 'YOLO11s, 100 epochs (chosen)'),
                    ('yolo11s_e100_repeat', 'YOLO11s, identical repeat'), ('yolo11s_6cls_e100', 'YOLO11s six-class (mean over types)')]:
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader((R/name/'results.csv').open())]
    ax.plot([int(float(r['epoch'])) for r in rows], [float(r['metrics/mAP50(B)']) for r in rows], color=C[name], lw=1.6, ls='--' if '6cls' in name else '-', label=label)
ax.set_xlabel('epoch'); ax.set_ylabel('validation mAP50'); ax.set_ylim(0, 0.8); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=7.5, loc='lower right')
fig.savefig(OUT/'detector_curves.png'); plt.close(fig)

# 2. Recall by damages per image, CarDD test
t = {r['model']: r for r in F['detector_test']['results']}
keys = ['1', '2', '3', '4', '5+']; import numpy as np; x = np.arange(len(keys))
fig, ax = plt.subplots(figsize=(5.2, 2.8))
for i, (m, lab, c) in enumerate([('yolo11n_e10', 'YOLO11n, 10 epochs (conf 0.25)', '#8a958f'), ('yolo11s_e100', 'YOLO11s, 100 epochs (conf 0.40)', '#067568')]):
    v = [t[m]['recall_by_damages'][k] for k in keys]; b = ax.bar(x + (i - .5)*.38, v, .36, color=c, label=lab)
    ax.bar_label(b, labels=[f'{a:.2f}' for a in v], fontsize=7, padding=1)
ax.set_xticks(x, keys); ax.set_xlabel('annotated damages per image'); ax.set_ylabel('recall'); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7.5)
fig.savefig(OUT/'recall_by_damages_test.png'); plt.close(fig)

# 3. Six-class per-type AP50, validation and test
types = F['six_class_test']['types']
fig, ax = plt.subplots(figsize=(6.4, 2.8)); x = np.arange(len(types))
for i, (split, c) in enumerate([('six_class_val', '#7fb8ae'), ('six_class_test', '#067568')]):
    pt = F[split]['results']['yolo11s_6cls_e100']['per_type']; v = [pt[k]['AP50'] for k in types]
    b = ax.bar(x + (i - .5)*.38, v, .36, color=c, label='CarDD ' + split.split('_')[-1].replace('val', 'validation'))
    ax.bar_label(b, labels=[f'{a:.2f}' for a in v], fontsize=7, padding=1)
ax.set_xticks(x, [t.replace(' ', '\n') for t in types]); ax.set_ylabel('AP50'); ax.set_ylim(0, 1.1); ax.legend(frameon=False, fontsize=7.5, loc='upper left')
fig.savefig(OUT/'six_class_ap50.png'); plt.close(fig)

# 4. Forest plot of the pre-registered differences
sev = F['severity_test']; fin = [s for s in sev if s.get('final_comparison')][-1]; r1 = sev[0]
rows = [('Round 1: $\\Delta F1$ (YOLO11n crops)', r1['delta_f1'], r1['delta_f1_ci']), ('Final: $\\Delta F1$ (YOLO11s crops)', fin['delta_f1'], fin['delta_f1_ci']),
        ('Final: $\\Delta R_{moderate}$', fin['delta_r_moderate'], fin['delta_r_moderate_ci'])]
fig, ax = plt.subplots(figsize=(6.0, 1.9))
for i, (lab, est, ci) in enumerate(rows):
    y = len(rows) - 1 - i; c = '#b5452a' if ci['high'] < 0 else '#172b2a'
    ax.plot([ci['low'], ci['high']], [y, y], color=c, lw=2); ax.plot(est, y, 'o', color=c, ms=6)
    ax.text(ci['high'] + .005, y, f"{est:+.3f}  [{ci['low']:+.3f}, {ci['high']:+.3f}]", va='center', fontsize=7.5)
ax.axvline(0, color='#8a958f', ls='--', lw=1); ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1]); ax.set_xlim(-.15, .17)
ax.set_xlabel('localized $-$ whole image (95% paired bootstrap interval)'); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig.savefig(OUT/'forest.png'); plt.close(fig)

# 5. Crop-size and detection subsets (post hoc)
sub = list(csv.DictReader((E/'severity_error_analysis_20261122T213715710996Z/subsets.csv').open()))[1:]
fig, ax = plt.subplots(figsize=(5.6, 2.6)); y = np.arange(len(sub))[::-1]
v = [float(s['crop_minus_whole_f1']) for s in sub]
ax.barh(y, v, color=['#0f7a54' if a > 0 else '#b5452a' for a in v], height=.6)
for yy, a in zip(y, v): ax.text(a + (.004 if a > 0 else -.004), yy, f'{a:+.3f}', va='center', ha='left' if a > 0 else 'right', fontsize=7)
ax.set_yticks(y, [f"{s['subset']} (n={s['n']})" for s in sub]); ax.axvline(0, color='#172b2a', lw=.8); ax.set_xlim(-.16, .16)
ax.set_xlabel('crop $-$ whole macro-F1 on the test subset (mean of 3 seeds)')
fig.savefig(OUT/'subsets.png'); plt.close(fig)

# Copies of saved figures
for src, dst in [(E/'detector_selection_20261122T180428259278Z/threshold_selection.png', 'threshold_selection.png'),
                 (E/'six_class_val_20261123T191727768655Z/yolo11s_6cls_e100_per_type/confusion_matrix_normalized.png', 'six_class_confusion_val.png'),
                 (E/'severity_crops_20261122T184115887293Z/crop_samples.png', 'crop_samples.png'),
                 (E/'severity_eval_test_20261122T203029685325Z/confusion_matrices.png', 'test_confusion.png'),
                 (E/'severity_eval_test_20261122T203029685325Z/cross_input_macro_f1.png', 'cross_input.png'),
                 (E/'severity_error_analysis_20261122T213715710996Z/gradcam.png', 'gradcam.png'),
                 (E/'severity_error_analysis_20261122T213715710996Z/moderate_errors.png', 'moderate_errors.png'),
                 (ROOT/'reports/progress/figures/audit_cross_split.png', 'audit_cross_split.png'),
                 (ROOT/'reports/progress/figures/curves_whole_seed812.png', 'curves_whole_seed812.png')]:
    shutil.copy(src, OUT/dst)
print(sorted(p.name for p in OUT.iterdir()))
