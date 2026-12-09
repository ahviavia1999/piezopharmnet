#!/usr/bin/env python3
"""Unified training, validation selection, and inference script for PiezoPharmNet and its ablation variants."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset import PiezoPharmDataset, collate_piezopharm_batch
from loss import HierarchicalSymmetryLoss
from model import PiezoPharmNet

BASE_DIR = Path(__file__).resolve().parents[1]

VARIANT_OVERRIDES = {
    'full': {},
    'wo_stereo_graph': {'use_stereo_graph': False},
    'wo_3d_multipole': {'use_3d_multipole': False},
    'wo_2d_descriptors': {'use_2d_descriptors': False},
    'wo_symmetry_moe': {'use_symmetry_moe': False},
    'wo_hierarchical_loss': {'use_hierarchical_loss': False},
}


def set_deterministic_seed(seed: int, cpu_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(cpu_threads)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def mcc_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_y = scores[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp = np.r_[0, np.cumsum(sorted_y)[ends]].astype(float)
    selected = np.r_[0, ends + 1].astype(float)
    fp, fn = selected - tp, y.sum() - tp
    tn = len(y) - y.sum() - fp
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[ends]]
    return float(thresholds[np.argmax(mcc)])


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    tcfg = cfg['training']
    lr = float(tcfg['learning_rate'])
    wd = float(tcfg['weight_decay'])
    norm_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.LayerNorm)
        for p in m.parameters(recurse=False)
    }
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith('bias') or id(p) in norm_ids or 'context_alpha' in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {'params': decay_params, 'lr': lr, 'weight_decay': wd},
            {'params': no_decay_params, 'lr': lr, 'weight_decay': 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def predict_loader(model: PiezoPharmNet, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    indices, scores, sohncke_scores, polar_scores, achiral_scores, ratio_scores, weights_list = [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            indices.extend(batch['entity_indices'].tolist())
            b_dev = to_device(batch, device)
            out = model.forward_components(b_dev)
            scores.extend(out['logits'].sigmoid().cpu().tolist())
            sohncke_scores.extend(out['logit_sohncke'].sigmoid().cpu().tolist())
            polar_scores.extend(out['logit_polar'].sigmoid().cpu().tolist())
            achiral_scores.extend(out['logit_achiral_pg'].sigmoid().cpu().tolist())
            ratio_scores.extend(out['logit_ratio'].sigmoid().cpu().tolist())
            weights_list.append(out['expert_weights'].cpu().numpy())

    return {
        'indices': np.asarray(indices, dtype=np.int64),
        'score': np.asarray(scores, dtype=np.float64),
        'score_sohncke': np.asarray(sohncke_scores, dtype=np.float64),
        'score_polar': np.asarray(polar_scores, dtype=np.float64),
        'score_achiral_pg': np.asarray(achiral_scores, dtype=np.float64),
        'score_ratio': np.asarray(ratio_scores, dtype=np.float64),
        'expert_weights': np.concatenate(weights_list, axis=0) if weights_list else np.zeros((0, 4)),
    }


def write_predictions_csv(path: Path, rows: list[dict], pred_dict: dict[str, np.ndarray], split_label: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'canonical_smiles', 'split', 'observed_label', 'has_potential_tetrahedral',
        'ro5_druglike', 'clinical_match_level', 'approved_match_level',
        'score', 'score_sohncke', 'score_polar', 'score_achiral_pg', 'score_ratio',
        'w_holistic', 'w_chiral', 'w_polar', 'w_multipolar',
    ]
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pos, idx in enumerate(pred_dict['indices']):
            r = rows[int(idx)]
            w = pred_dict['expert_weights'][pos]
            writer.writerow({
                'canonical_smiles': r['canonical_smiles'],
                'split': split_label or r.get('split', 'unknown'),
                'observed_label': r.get('observed_label', r.get('y_piezo', 0)),
                'has_potential_tetrahedral': r.get('has_potential_tetrahedral', ''),
                'ro5_druglike': r.get('ro5_druglike', ''),
                'clinical_match_level': r.get('clinical_match_level', 'none'),
                'approved_match_level': r.get('approved_match_level', 'none'),
                'score': round(float(pred_dict['score'][pos]), 8),
                'score_sohncke': round(float(pred_dict['score_sohncke'][pos]), 8),
                'score_polar': round(float(pred_dict['score_polar'][pos]), 8),
                'score_achiral_pg': round(float(pred_dict['score_achiral_pg'][pos]), 8),
                'score_ratio': round(float(pred_dict['score_ratio'][pos]), 8),
                'w_holistic': round(float(w[0]), 6),
                'w_chiral': round(float(w[1]), 6),
                'w_polar': round(float(w[2]), 6),
                'w_multipolar': round(float(w[3]), 6),
            })


def run_training(args) -> None:
    base_cfg = json.loads(args.config.read_text(encoding='utf-8'))
    cfg = copy.deepcopy(base_cfg)
    if args.variant not in VARIANT_OVERRIDES:
        raise ValueError(f'Unknown variant: {args.variant}')
    cfg['model'].update(VARIANT_OVERRIDES[args.variant])

    set_deterministic_seed(args.seed, args.cpu_threads)
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))

    dataset = PiezoPharmDataset(args.cache)
    rows = dataset.rows

    splits = {
        sp: [i for i, r in enumerate(rows) if r.get('split') == sp]
        for sp in ('train', 'validation', 'test')
    }
    if args.smoke:
        for sp in ('train', 'validation', 'test'):
            splits[sp] = splits[sp][:args.smoke_examples]

    tcfg = cfg['training']
    batch_size = int(tcfg['batch_size'])
    train_loader = DataLoader(
        Subset(dataset, splits['train']),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_piezopharm_batch,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        Subset(dataset, splits['validation']),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_piezopharm_batch,
        num_workers=0,
    )

    model = PiezoPharmNet(
        cfg=cfg,
        d2d_dim=dataset.d2d.shape[1],
        d3d_dim=dataset.d3d.shape[1],
        stereo_scaled_dim=dataset.stereo_scaled.shape[1],
        stereo_raw_dim=dataset.stereo_raw.shape[1],
    ).to(device)

    criterion = HierarchicalSymmetryLoss(cfg)
    optimizer = build_optimizer(model, cfg)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    max_epochs = 2 if args.smoke else int(tcfg['max_epochs'])
    patience = int(tcfg['patience'])
    clip_norm = float(tcfg['gradient_clip_norm'])
    base_lr = float(tcfg['learning_rate'])
    min_lr = float(tcfg.get('min_learning_rate', 5e-5))
    warmup_epochs = int(tcfg.get('warmup_epochs', 2))
    use_cosine = tcfg.get('scheduler', 'none') == 'cosine_warmup'

    best_ap = -math.inf
    best_epoch = 0
    stale = 0
    history = []

    print(
        f'Starting PiezoPharmNet ({args.variant}) seed={args.seed} on {device}; '
        f'params={sum(p.numel() for p in model.parameters()):,}',
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        if use_cosine and not args.smoke:
            if epoch <= warmup_epochs:
                cur_lr = base_lr * (0.4 + 0.6 * (epoch - 1) / max(1, warmup_epochs - 1))
            else:
                progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
                cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr
        else:
            cur_lr = base_lr

        t0 = time.monotonic()
        model.train()
        total_loss_sum = 0.0
        total_examples = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            b_dev = to_device(batch, device)
            outputs = model.forward_components(b_dev)
            loss_sum, _ = criterion(outputs, b_dev)
            count = len(b_dev['labels'])
            (loss_sum / max(1, count)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total_loss_sum += float(loss_sum.detach())
            total_examples += count

        val_preds = predict_loader(model, val_loader, device)
        val_y = np.asarray([int(rows[i]['observed_label']) for i in val_preds['indices']], dtype=int)
        val_ap = float(average_precision_score(val_y, val_preds['score']))
        val_auc = float(roc_auc_score(val_y, val_preds['score']))

        # Subgroup AP on achiral validation entities
        achiral_mask = np.asarray([int(rows[i].get('has_potential_tetrahedral', 1)) == 0 for i in val_preds['indices']])
        if np.any(achiral_mask) and len(np.unique(val_y[achiral_mask])) == 2:
            val_achiral_ap = float(average_precision_score(val_y[achiral_mask], val_preds['score'][achiral_mask]))
        else:
            val_achiral_ap = 0.0

        elapsed = time.monotonic() - t0
        rec = {
            'epoch': epoch,
            'train_loss': round(total_loss_sum / max(1, total_examples), 6),
            'validation_AP': round(val_ap, 6),
            'validation_ROC_AUC': round(val_auc, 6),
            'validation_achiral_AP': round(val_achiral_ap, 6),
            'seconds': round(elapsed, 2),
        }
        history.append(rec)
        print(
            f'  Epoch {epoch:02d}/{max_epochs:02d} | loss={rec["train_loss"]:.4f} | '
            f'val_AP={val_ap:.5f} | val_AUC={val_auc:.5f} | val_achiral_AP={val_achiral_ap:.5f} ({elapsed:.1f}s)',
            flush=True,
        )

        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    'model': model.state_dict(),
                    'preprocessor': dataset.preprocessor,
                    'config': cfg,
                    'variant': args.variant,
                    'seed': args.seed,
                    'best_epoch': best_epoch,
                    'best_validation_AP': best_ap,
                },
                out_dir / 'model.pt',
            )
        else:
            stale += 1

        (out_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
        if stale >= patience:
            print(f'  Early stopping at epoch {epoch} (best epoch {best_epoch}, val_AP={best_ap:.5f})', flush=True)
            break

    # Reload best checkpoint and compute validation threshold + predictions
    ckpt = torch.load(out_dir / 'model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])

    val_preds = predict_loader(model, val_loader, device)
    val_y = np.asarray([int(rows[i]['observed_label']) for i in val_preds['indices']], dtype=int)
    global_thresh = mcc_threshold(val_y, val_preds['score'])

    # Also compute subgroup-specific validation MCC thresholds (strictly on validation set!)
    achiral_mask = np.asarray([int(rows[i].get('has_potential_tetrahedral', 1)) == 0 for i in val_preds['indices']])
    chiral_mask = ~achiral_mask
    achiral_thresh = (
        mcc_threshold(val_y[achiral_mask], val_preds['score'][achiral_mask])
        if np.any(achiral_mask) and len(np.unique(val_y[achiral_mask])) == 2
        else global_thresh
    )
    chiral_thresh = (
        mcc_threshold(val_y[chiral_mask], val_preds['score'][chiral_mask])
        if np.any(chiral_mask) and len(np.unique(val_y[chiral_mask])) == 2
        else global_thresh
    )

    thresh_info = {
        'threshold': global_thresh,
        'achiral_threshold': achiral_thresh,
        'chiral_threshold': chiral_thresh,
        'rule': 'validation_MCC_highest_threshold_tie',
        'best_epoch': best_epoch,
        'best_validation_AP': best_ap,
    }
    (out_dir / 'threshold.json').write_text(json.dumps(thresh_info, indent=2) + '\n', encoding='utf-8')
    write_predictions_csv(out_dir / 'validation_predictions.csv', rows, val_preds, 'validation')

    if args.predict_test and splits['test']:
        test_loader = DataLoader(
            Subset(dataset, splits['test']),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_piezopharm_batch,
            num_workers=0,
        )
        test_preds = predict_loader(model, test_loader, device)
        write_predictions_csv(out_dir / 'test_predictions.csv', rows, test_preds, 'test')

    if args.cod_cache and args.cod_cache.exists():
        cod_dataset = PiezoPharmDataset(args.cod_cache, preprocessor=dataset.preprocessor)
        cod_loader = DataLoader(
            cod_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_piezopharm_batch,
            num_workers=0,
        )
        cod_preds = predict_loader(model, cod_loader, device)
        write_predictions_csv(out_dir / 'cod_predictions.csv', cod_dataset.rows, cod_preds, 'cod_external')

    manifest = {
        'status': 'completed',
        'variant': args.variant,
        'seed': args.seed,
        'smoke': bool(args.smoke),
        'parameters': sum(p.numel() for p in model.parameters()),
        'best_epoch': best_epoch,
        'best_validation_AP': best_ap,
        'threshold': global_thresh,
        'achiral_threshold': achiral_thresh,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Completed run {args.variant} (seed={args.seed}) -> {out_dir}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE_DIR / 'configs' / 'config.json')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--cod-cache', type=Path, default=None)
    parser.add_argument('--variant', choices=list(VARIANT_OVERRIDES.keys()), default='full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--predict-test', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-examples', type=int, default=64)
    run_training(parser.parse_args())
