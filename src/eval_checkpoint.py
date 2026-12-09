#!/usr/bin/env python3
"""Evaluate a saved PiezoPharmNet checkpoint on validation, test, and COD external sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import PiezoPharmDataset, collate_piezopharm_batch
from evaluate import evaluate_prediction_file
from model import PiezoPharmNet
from train import mcc_threshold, predict_loader, write_predictions_csv

BASE_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=BASE_DIR / 'data' / 'cache' / 'csd_main')
    parser.add_argument('--cod-cache', type=Path, default=BASE_DIR / 'data' / 'cache' / 'cod_external')
    parser.add_argument('--cpu-threads', type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    device = torch.device('cpu')

    ckpt = torch.load(args.run_dir / 'model.pt', map_location='cpu', weights_only=False)
    print(f'Evaluating saved checkpoint: epoch={ckpt["best_epoch"]}, best_val_AP={ckpt["best_validation_AP"]:.5f}', flush=True)

    dataset = PiezoPharmDataset(args.cache, preprocessor=ckpt['preprocessor'])
    rows = dataset.rows
    splits = {sp: [i for i, r in enumerate(rows) if r.get('split') == sp] for sp in ('validation', 'test')}

    model = PiezoPharmNet(
        cfg=ckpt['config'],
        d2d_dim=dataset.d2d.shape[1],
        d3d_dim=dataset.d3d.shape[1],
        stereo_scaled_dim=dataset.stereo_scaled.shape[1],
        stereo_raw_dim=dataset.stereo_raw.shape[1],
    ).to(device)
    model.load_state_dict(ckpt['model'])

    val_loader = DataLoader(Subset(dataset, splits['validation']), batch_size=256, shuffle=False, collate_fn=collate_piezopharm_batch)
    val_preds = predict_loader(model, val_loader, device)
    val_y = np.asarray([int(rows[i]['observed_label']) for i in val_preds['indices']], dtype=int)
    global_thresh = mcc_threshold(val_y, val_preds['score'])

    achiral_mask = np.asarray([int(rows[i].get('has_potential_tetrahedral', 1)) == 0 for i in val_preds['indices']])
    chiral_mask = ~achiral_mask
    achiral_thresh = mcc_threshold(val_y[achiral_mask], val_preds['score'][achiral_mask])
    chiral_thresh = mcc_threshold(val_y[chiral_mask], val_preds['score'][chiral_mask])

    thresh_info = {
        'threshold': global_thresh,
        'achiral_threshold': achiral_thresh,
        'chiral_threshold': chiral_thresh,
        'rule': 'validation_MCC_highest_threshold_tie',
        'best_epoch': ckpt['best_epoch'],
        'best_validation_AP': ckpt['best_validation_AP'],
    }
    thresh_path = args.run_dir / 'threshold.json'
    thresh_path.write_text(json.dumps(thresh_info, indent=2) + '\n', encoding='utf-8')
    write_predictions_csv(args.run_dir / 'validation_predictions.csv', rows, val_preds, 'validation')

    test_loader = DataLoader(Subset(dataset, splits['test']), batch_size=256, shuffle=False, collate_fn=collate_piezopharm_batch)
    test_preds = predict_loader(model, test_loader, device)
    write_predictions_csv(args.run_dir / 'test_predictions.csv', rows, test_preds, 'test')

    if args.cod_cache.exists():
        cod_ds = PiezoPharmDataset(args.cod_cache, preprocessor=ckpt['preprocessor'])
        cod_loader = DataLoader(cod_ds, batch_size=256, shuffle=False, collate_fn=collate_piezopharm_batch)
        cod_preds = predict_loader(model, cod_loader, device)
        write_predictions_csv(args.run_dir / 'cod_predictions.csv', cod_ds.rows, cod_preds, 'cod_external')

    report = {
        'validation': evaluate_prediction_file(args.run_dir / 'validation_predictions.csv', thresh_path),
        'test': evaluate_prediction_file(args.run_dir / 'test_predictions.csv', thresh_path),
        'cod_external': evaluate_prediction_file(args.run_dir / 'cod_predictions.csv', thresh_path),
    }
    (args.run_dir / 'checkpoint_evaluation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'validation_all': report['validation']['all'],
        'test_all': report['test']['all'],
        'test_ro5_druglike': report['test']['ro5_druglike_all'],
        'test_chembl_clinical': report['test']['chembl_clinical_all'],
        'test_chembl_approved': report['test']['chembl_approved_all'],
        'test_chembl_achiral': report['test']['chembl_clinical_achiral'],
        'cod_all': report['cod_external']['all'],
        'cod_ro5_druglike': report['cod_external']['ro5_druglike_all'],
    }, indent=2))


if __name__ == '__main__':
    main()
