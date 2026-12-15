"""Build the figures and the numbers file used by the report and the slides.

Reads only stored results (baseline CSVs of the original project and the
summary/per-video files written by deep.evaluate); nothing is re-run.

Usage:  python -m deep.report_figures
"""
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from detection.utils import ROOT
from .data import SPLITS

OUT = ROOT / 'report' / 'figures'
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
FINAL = 'cv_ens4'
BASELINES = [('noise', 'Noise'), ('ssim', 'SSIM'), ('stc', 'STC'), ('stc_bidir', 'STC-Bidir'),
             ('fusion', 'Fusion'), ('ela', 'ELA + Wavelet'), ('astfd', 'ASTFD V5')]
ABLATION = [('cv_rgb', 'RGB stream only'), ('cv_forensic', 'Forensic stream only'),
            ('cv_both', 'Gated fusion (both streams)'), ('cv_syn', 'Gated fusion + synthetic data'),
            (FINAL, 'ASTFD-Net (average of the four)')]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})


def read_csv(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def summary(run):
    return json.loads((ROOT / 'runs' / run / 'summary.json').read_text(encoding='utf-8'))


def hbars(ax, labels, values, title, highlight):
    y = range(len(labels))
    bars = ax.barh(y, values, height=0.62, color=[BLUE if l in highlight else '#9dc8f7' for l in labels])
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for bar, v in zip(bars, values):
        ax.text(v + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f'{v:.1f}', va='center', fontsize=8.5, color=INK)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figures = ROOT / 'detection_results' / 'figures'
    micro = {r['method']: r for r in read_csv(figures / 'test_micro_metrics.csv')}
    macro = {r['method']: r for r in read_csv(figures / 'test_macro_metrics.csv')}
    final = summary(FINAL)
    numbers = {'baselines': {}, 'ablation': {}, 'per_video': {}, 'video_level': {}}
    keys = ('precision', 'recall', 'f1', 'iou', 'fpr')
    for key, name in BASELINES:
        numbers['baselines'][name] = dict(micro={k: 100 * float(micro[key][k]) for k in keys},
                                          macro={k: 100 * float(macro[key][k]) for k in keys})
    for run, name in ABLATION + [('official_both', 'Gated fusion, trained on 10 videos (official split)')]:
        s = summary(run)
        numbers['ablation'][name] = {g: dict(micro={k: 100 * s[g]['micro'][k] for k in keys},
                                            macro={k: 100 * s[g]['macro'][k] for k in keys},
                                            original_fpr=100 * s[g]['original_only_fpr']) for g in s if g in ('test15', 'all')}
    for run in ('v5_ref', 'cv_rgb', 'cv_forensic', 'cv_both', 'cv_syn', FINAL):
        path = ROOT / 'runs' / run / 'video_level.json'
        if path.is_file():
            v = json.loads(path.read_text(encoding='utf-8'))
            numbers['video_level'][run] = dict(auc=100 * v['auc'], accuracy=100 * v['accuracy_loso'])

    # 1. method comparison on the 15 held-out test videos
    labels = [n for _, n in BASELINES] + ['ASTFD-Net (ours)']
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, scope, title in zip(axes, ('micro', 'macro'), ('Micro F1 (%), pooled pixels', 'Macro F1 (%), mean over videos')):
        values = [numbers['baselines'][n][scope]['f1'] for _, n in BASELINES] + [100 * final['test15'][scope]['f1']]
        hbars(ax, labels, values, title, {'ASTFD-Net (ours)'})
    fig.savefig(OUT / 'f1_comparison.png'); plt.close(fig)

    # 2. per-video F1, V5 against ASTFD-Net
    v5 = {r['video']: 100 * float(r['f1'] or 0) for r in read_csv(figures / 'test_per_video_metrics.csv') if r['method'] == 'astfd'}
    net = {r['video']: 100 * float(r['f1'] or 0) for r in read_csv(ROOT / 'runs' / FINAL / 'per_video_metrics.csv')}
    ids = SPLITS['test']
    numbers['per_video'] = {v: dict(v5=v5[v], net=net[v]) for v in ids}
    numbers['per_video_all'] = net
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    x = range(len(ids)); w = 0.38
    ax.bar([i - w / 2 - 0.01 for i in x], [v5[v] for v in ids], width=w, color=ORANGE, label='ASTFD V5 (classical)')
    ax.bar([i + w / 2 + 0.01 for i in x], [net[v] for v in ids], width=w, color=BLUE, label='ASTFD-Net (ours)')
    ax.set_xticks(list(x), ids); ax.set_xlabel('Test video ID'); ax.set_ylabel('F1 (%)'); ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.legend(frameon=False, loc='upper left', ncol=2)
    ax.set_title('Per-video F1 on the 15 test videos', loc='left', fontsize=10)
    fig.savefig(OUT / 'per_video_f1.png'); plt.close(fig)

    # 3. ablation
    labels = [n for _, n in ABLATION]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.5), sharey=True)
    for ax, scope, title in zip(axes, ('micro', 'macro'), ('Micro F1 (%)', 'Macro F1 (%)')):
        hbars(ax, labels, [numbers['ablation'][n]['test15'][scope]['f1'] for n in labels], title, {labels[-1]})
    fig.savefig(OUT / 'ablation.png'); plt.close(fig)

    # 4. training loss of the four models (fold 0)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for (run, name), colour in zip(ABLATION[:4], (BLUE, ORANGE, '#00b894', '#f2a600')):
        log = json.loads((ROOT / 'runs' / run / 'fold0' / 'train_log.json').read_text(encoding='utf-8'))
        ax.plot([p['step'] for p in log], [p['loss'] for p in log], color=colour, linewidth=1.8, label=name)
    ax.set_xlabel('Training step'); ax.set_ylabel('BCE + Dice loss'); ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7.5); ax.set_title('Training loss, fold 0', loc='left', fontsize=10)
    fig.savefig(OUT / 'training_loss.png'); plt.close(fig)

    # 5. qualitative stills from the rendered result videos
    for video, second in (('19', 6), ('17', 8), ('25', 6), ('9', 6), ('20', 7), ('5', 6), ('3', 8)):
        src = ROOT / 'runs' / FINAL / 'videos' / f'{video}_manipulated.mp4'
        if src.is_file():
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', str(second), '-i', str(src), '-frames:v', '1',
                            '-q:v', '2', str(OUT / f'qualitative_{video}.jpg')], check=True)
    (ROOT / 'report' / 'numbers.json').write_text(json.dumps(numbers, indent=2), encoding='utf-8')
    print('figures and numbers written to', ROOT / 'report')


if __name__ == '__main__':
    main()
