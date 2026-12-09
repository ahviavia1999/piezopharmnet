#!/usr/bin/env python3
"""Comprehensive evaluation across Full CSD, Drug-Like (Ro5), ChEMBL Clinical/Approved Drugs, Achiral Subgroups, COD External, and Ablations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def tie_keys(ids: list[str], seed: int = 2026) -> np.ndarray:
    return np.asarray([hashlib.sha256(f'{seed}:{k}'.encode()).hexdigest() for k in ids])


def compute_binary_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    ids: list[str],
    threshold: float,
    fractions: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20),
    top_ks: tuple[int, ...] = (25, 50, 100),
) -> dict:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    if n == 0:
        return {'n': 0}
    pos = int(y.sum())
    prevalence = pos / n
    both_classes = len(set(y.tolist())) == 2

    ap = float(average_precision_score(y, scores)) if both_classes else None
    auc = float(roc_auc_score(y, scores)) if both_classes else None

    pred = scores >= threshold
    tp = int(np.sum(pred & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    fp = int(pred.sum()) - tp
    fn = pos - tp
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    ties = tie_keys(ids, 2026)
    order = np.lexsort((ties, -scores))
    ranking = {}
    for frac in fractions:
        k = max(1, math.ceil(frac * n))
        hits = int(y[order[:k]].sum())
        ranking[f'top_{100 * frac:g}%'] = {
            'k': k,
            'hits': hits,
            'precision': hits / k,
            'recall': hits / pos if pos > 0 else 0.0,
            'enrichment_factor': (hits / k) / prevalence if prevalence > 0 else 0.0,
        }
    for k in top_ks:
        if k <= n:
            hits = int(y[order[:k]].sum())
            ranking[f'P@{k}'] = {
                'k': k,
                'hits': hits,
                'precision': hits / k,
                'enrichment_factor': (hits / k) / prevalence if prevalence > 0 else 0.0,
            }

    return {
        'n': n,
        'positives': pos,
        'prevalence': round(prevalence, 5),
        'AP': ap,
        'ROC_AUC': auc,
        'threshold': threshold,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'MCC': mcc,
        'confusion_matrix': [[tn, fp], [fn, tp]],
        'ranking': ranking,
    }


def evaluate_prediction_file(pred_csv: Path, thresh_json: Path) -> dict[str, dict]:
    rows = read_csv(pred_csv)
    t_info = json.loads(thresh_json.read_text(encoding='utf-8'))
    global_t = float(t_info['threshold'])
    achiral_t = float(t_info.get('achiral_threshold', global_t))
    chiral_t = float(t_info.get('chiral_threshold', global_t))

    subsets = {
        'all': (rows, global_t),
        'chiral_has_pot_tet': ([r for r in rows if str(r.get('has_potential_tetrahedral')) == '1'], chiral_t),
        'achiral_no_pot_tet_global_thresh': ([r for r in rows if str(r.get('has_potential_tetrahedral')) == '0'], global_t),
        'achiral_no_pot_tet_calibrated_thresh': ([r for r in rows if str(r.get('has_potential_tetrahedral')) == '0'], achiral_t),
        'ro5_druglike_all': ([r for r in rows if str(r.get('ro5_druglike')) == '1'], global_t),
        'ro5_druglike_chiral': (
            [r for r in rows if str(r.get('ro5_druglike')) == '1' and str(r.get('has_potential_tetrahedral')) == '1'],
            chiral_t,
        ),
        'ro5_druglike_achiral': (
            [r for r in rows if str(r.get('ro5_druglike')) == '1' and str(r.get('has_potential_tetrahedral')) == '0'],
            achiral_t,
        ),
        'chembl_clinical_all': ([r for r in rows if r.get('clinical_match_level', 'none') != 'none'], global_t),
        'chembl_clinical_exact_stereo': ([r for r in rows if r.get('clinical_match_level') == 'exact_stereo'], global_t),
        'chembl_approved_all': ([r for r in rows if r.get('approved_match_level', 'none') != 'none'], global_t),
        'chembl_approved_exact_stereo': ([r for r in rows if r.get('approved_match_level') == 'exact_stereo'], global_t),
        'chembl_clinical_achiral': (
            [r for r in rows if r.get('clinical_match_level', 'none') != 'none' and str(r.get('has_potential_tetrahedral')) == '0'],
            achiral_t,
        ),
    }

    report = {}
    for name, (sub_rows, thresh) in subsets.items():
        if not sub_rows:
            continue
        y = np.asarray([int(r['observed_label']) for r in sub_rows], dtype=int)
        scores = np.asarray([float(r['score']) for r in sub_rows], dtype=float)
        ids = [r['canonical_smiles'] for r in sub_rows]
        report[name] = compute_binary_metrics(y, scores, ids, thresh)

    # Also evaluate subgroup-calibrated composite prediction across all entities
    if rows:
        y_all = np.asarray([int(r['observed_label']) for r in rows], dtype=int)
        s_all = np.asarray([float(r['score']) for r in rows], dtype=float)
        is_chiral = np.asarray([str(r.get('has_potential_tetrahedral')) == '1' for r in rows], dtype=bool)
        pred_comp = np.where(is_chiral, s_all >= chiral_t, s_all >= achiral_t)
        tp = int(np.sum(pred_comp & (y_all == 1)))
        tn = int(np.sum((~pred_comp) & (y_all == 0)))
        fp = int(pred_comp.sum()) - tp
        fn = int(y_all.sum()) - tp
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        report['all_subgroup_calibrated_threshold'] = {
            'n': len(y_all),
            'Precision': tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            'Recall': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            'F1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
            'MCC': (tp * tn - fp * fn) / denom if denom > 0 else 0.0,
        }

    return report


def summarize_across_seeds(seed_reports: list[dict[str, dict]]) -> dict:
    if not seed_reports:
        return {}
    all_keys = seed_reports[0].keys()
    summary = {}
    for sub_name in all_keys:
        sub_list = [sr[sub_name] for sr in seed_reports if sub_name in sr]
        if not sub_list or sub_list[0].get('n', 0) == 0:
            continue
        entry = {'n': sub_list[0]['n'], 'positives': sub_list[0].get('positives')}
        for metric in ('AP', 'ROC_AUC', 'Precision', 'Recall', 'F1', 'MCC'):
            vals = [s[metric] for s in sub_list if s.get(metric) is not None]
            if vals:
                entry[metric] = {
                    'mean': round(float(np.mean(vals)), 5),
                    'std': round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
                    'values': [round(float(v), 5) for v in vals],
                }
        if 'ranking' in sub_list[0]:
            entry['ranking'] = {}
            for r_key in sub_list[0]['ranking']:
                hits_vals = [s['ranking'][r_key]['hits'] for s in sub_list]
                prec_vals = [s['ranking'][r_key]['precision'] for s in sub_list]
                entry['ranking'][r_key] = {
                    'k': sub_list[0]['ranking'][r_key]['k'],
                    'hits_mean': round(float(np.mean(hits_vals)), 2),
                    'precision_mean': round(float(np.mean(prec_vals)), 5),
                    'precision_std': round(float(np.std(prec_vals, ddof=1)), 5) if len(prec_vals) > 1 else 0.0,
                }
        summary[sub_name] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, required=True, help='Directory containing seed or variant subdirectories')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    results = {}
    for child in sorted(args.runs_dir.iterdir()):
        if not child.is_dir():
            continue
        # Either child is a seed directory (e.g. 42) or a variant directory containing seed subdirectories
        seed_dirs = [child] if (child / 'threshold.json').exists() else [
            d for d in sorted(child.iterdir()) if d.is_dir() and (d / 'threshold.json').exists()
        ]
        if not seed_dirs:
            continue

        variant_name = child.name
        results[variant_name] = {}
        for split_file, split_key in (
            ('validation_predictions.csv', 'validation'),
            ('test_predictions.csv', 'test'),
            ('cod_predictions.csv', 'cod_external'),
        ):
            seed_reps = []
            for sd in seed_dirs:
                pred_p = sd / split_file
                if pred_p.exists():
                    seed_reps.append(evaluate_prediction_file(pred_p, sd / 'threshold.json'))
            if seed_reps:
                results[variant_name][split_key] = summarize_across_seeds(seed_reps)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote evaluation summary to {args.output}', flush=True)


if __name__ == '__main__':
    main()
