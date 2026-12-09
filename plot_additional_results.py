"""Plot paired test-set statistics from the experiment's per-utterance CSV."""
import csv
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = ROOT / 'results'
METHODS = ['Noisy', 'Wiener', 'Spectral subtraction', 'Ablated', 'Proposed']
SHORT = ['Noisy', 'Wiener', 'Spec. sub.', 'Ablated', 'Proposed']
COLORS = ['#788894', '#4f7fa8', '#5aa795', '#e1a847', '#bd6259']
METRICS = [('pesq', 'PESQ'), ('stoi', 'STOI'), ('si_sdr_db', 'SI-SDR (dB)')]

with (OUT / 'scores.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
data = {m: {} for m in METHODS}
for row in rows:
    data[row['method']][row['file']] = {key: float(row[key]) for key, _ in METRICS}
files = sorted(set.intersection(*(set(data[m]) for m in METHODS)))
assert len(files) == 824, f'Expected 824 matched recordings; found {len(files)}'
values = {m: {key: np.array([data[m][f][key] for f in files]) for key, _ in METRICS} for m in METHODS}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 120})

fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout='constrained')
for ax, (key, label) in zip(axes, METRICS):
    series = [values[m][key][np.isfinite(values[m][key])] for m in METHODS]
    boxes = ax.boxplot(series, tick_labels=SHORT, patch_artist=True, showfliers=False)
    for box, color in zip(boxes['boxes'], COLORS): box.set_facecolor(color); box.set_alpha(.8)
    ax.set_title(label); ax.tick_params(axis='x', rotation=35); ax.grid(axis='y', alpha=.25)
fig.suptitle('Distribution of scores across 824 test recordings\nBoxes: middle 50%; line: median; whiskers: up to 1.5 × IQR; outliers hidden')
fig.savefig(OUT / 'Fig3_Score_Distributions.png', dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout='constrained')
for ax, (key, label) in zip(axes, METRICS):
    diffs = [values[m][key] - values['Noisy'][key] for m in METHODS[1:]]
    diffs = [d[np.isfinite(d)] for d in diffs]
    boxes = ax.boxplot(diffs, tick_labels=SHORT[1:], patch_artist=True, showfliers=False)
    for box, color in zip(boxes['boxes'], COLORS[1:]): box.set_facecolor(color); box.set_alpha(.8)
    ax.axhline(0, color='black', lw=1); ax.set_title('Change in ' + label)
    ax.tick_params(axis='x', rotation=35); ax.grid(axis='y', alpha=.25)
fig.suptitle('Per-recording change relative to noisy input\nAbove zero means improvement; outliers hidden')
fig.savefig(OUT / 'Fig4_Change_From_Noisy.png', dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
for ax, (key, label) in zip(axes, METRICS):
    props = []
    for m in METHODS[1:]:
        a, b = values[m][key], values['Noisy'][key]
        valid = np.isfinite(a) & np.isfinite(b)
        props.append(100 * np.mean(a[valid] > b[valid]))
    bars = ax.bar(SHORT[1:], props, color=COLORS[1:])
    ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
    ax.set_ylim(0, 110); ax.set_title(label); ax.set_ylabel('Recordings improved (%)')
    ax.tick_params(axis='x', rotation=35); ax.grid(axis='y', alpha=.25)
fig.suptitle('How often each method improves on the noisy input\nStrictly higher score on matched recordings; ties are not counted')
fig.savefig(OUT / 'Fig5_Improvement_Rate.png', dpi=300)
plt.close(fig)
print('Generated three figures using', len(files), 'matched recordings.')
