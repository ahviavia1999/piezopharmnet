"""Multimodal dataset and batch collator for stereo-aware graphs, 2D/3D descriptors, and hierarchical point-group labels."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def fit_tabular_preprocessor(matrix: np.ndarray, train_indices: list[int]) -> dict:
    """Fit median imputation, constant-column filtering, and z-score standardization strictly on training rows."""
    train_mat = np.asarray(matrix[train_indices], dtype=np.float64)
    train_mat[~np.isfinite(train_mat)] = np.nan

    valid_cols = []
    medians = []
    means = []
    stds = []
    for col in range(train_mat.shape[1]):
        col_vals = train_mat[:, col]
        finite = col_vals[np.isfinite(col_vals)]
        if len(finite) == 0:
            continue
        med = float(np.median(finite))
        imputed = np.where(np.isfinite(col_vals), col_vals, med)
        std = float(np.std(imputed, ddof=0))
        if std < 1e-8:
            continue
        mean = float(np.mean(imputed))
        valid_cols.append(col)
        medians.append(med)
        means.append(mean)
        stds.append(std)

    return {
        'kept_columns': np.asarray(valid_cols, dtype=np.int64),
        'medians': np.asarray(medians, dtype=np.float32),
        'means': np.asarray(means, dtype=np.float32),
        'stds': np.asarray(stds, dtype=np.float32),
    }


def apply_tabular_preprocessor(matrix: np.ndarray, prep: dict) -> np.ndarray:
    cols = prep['kept_columns']
    sub = np.asarray(matrix[:, cols], dtype=np.float32).copy()
    bad = ~np.isfinite(sub)
    if np.any(bad):
        col_medians = np.broadcast_to(prep['medians'], sub.shape)
        sub[bad] = col_medians[bad]
    standardized = (sub - prep['means']) / np.maximum(prep['stds'], 1e-8)
    return np.clip(standardized, -10.0, 10.0).astype(np.float32)


class PiezoPharmDataset(Dataset):
    """Dataset serving stereo-aware graphs, standardized 2D/3D descriptors, raw stereo summary, and hierarchical labels."""

    def __init__(self, cache_dir: Path, preprocessor: dict | None = None, train_indices: list[int] | None = None):
        self.cache_dir = Path(cache_dir)
        with (self.cache_dir / 'entities.csv').open(encoding='utf-8-sig', newline='') as f:
            self.rows = list(csv.DictReader(f))

        with np.load(self.cache_dir / 'stereo_graphs.npz', allow_pickle=False) as g_npz:
            self.x = g_npz['x'].astype(np.float32)
            self.edge_index = g_npz['edge_index'].astype(np.int64)
            self.edge_attr = g_npz['edge_attr'].astype(np.float32)
            self.reverse_edge = g_npz['reverse_edge'].astype(np.int64)
            self.node_offsets = g_npz['node_offsets'].astype(np.int64)
            self.edge_offsets = g_npz['edge_offsets'].astype(np.int64)

        with np.load(self.cache_dir / 'multimodal_features.npz', allow_pickle=False) as m_npz:
            raw_d2d = m_npz['D_2d']
            raw_d3d = m_npz['D_3d']
            raw_stereo = m_npz['S_stereo']

        if preprocessor is None:
            if train_indices is None:
                train_indices = [i for i, r in enumerate(self.rows) if r.get('split') == 'train']
            if not train_indices:
                raise ValueError('Fitting preprocessor requires non-empty train_indices.')
            preprocessor = {
                'd2d': fit_tabular_preprocessor(raw_d2d, train_indices),
                'd3d': fit_tabular_preprocessor(raw_d3d, train_indices),
                'stereo_scaled': fit_tabular_preprocessor(raw_stereo, train_indices),
            }
        self.preprocessor = preprocessor
        self.d2d = apply_tabular_preprocessor(raw_d2d, preprocessor['d2d'])
        self.d3d = apply_tabular_preprocessor(raw_d3d, preprocessor['d3d'])
        self.stereo_scaled = apply_tabular_preprocessor(raw_stereo, preprocessor['stereo_scaled'])
        self.stereo_raw = np.nan_to_num(raw_stereo, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        n0, n1 = int(self.node_offsets[idx]), int(self.node_offsets[idx + 1])
        e0, e1 = int(self.edge_offsets[idx]), int(self.edge_offsets[idx + 1])

        y_piezo = float(row.get('y_piezo', row.get('observed_label', 0)))
        y_sohncke = float(row.get('y_sohncke', y_piezo))
        y_polar = float(row.get('y_polar', 0.0))
        y_achiral_pg = float(row.get('y_achiral_pg', 0.0))
        allowed_ratio = float(row.get('allowed_ratio', y_piezo))
        has_pot_tet = float(row.get('has_potential_tetrahedral', 1.0 if self.stereo_raw[idx, 0] > 0 else 0.0))

        return {
            'x': torch.from_numpy(self.x[n0:n1]),
            'edge_index': torch.from_numpy(self.edge_index[:, e0:e1] - n0),
            'edge_attr': torch.from_numpy(self.edge_attr[e0:e1]),
            'reverse_edge': torch.from_numpy(self.reverse_edge[e0:e1] - e0),
            'd2d': torch.from_numpy(self.d2d[idx]),
            'd3d': torch.from_numpy(self.d3d[idx]),
            'stereo_scaled': torch.from_numpy(self.stereo_scaled[idx]),
            'stereo_raw': torch.from_numpy(self.stereo_raw[idx]),
            'y_piezo': y_piezo,
            'y_sohncke': y_sohncke,
            'y_polar': y_polar,
            'y_achiral_pg': y_achiral_pg,
            'allowed_ratio': allowed_ratio,
            'has_pot_tet': has_pot_tet,
            'entity_index': idx,
        }


def _item_transitions(num_atoms: int, edge_index: torch.Tensor, reverse_edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if edge_index.numel() == 0:
        empty = torch.zeros((0,), dtype=torch.long)
        return empty, empty
    sources = [[] for _ in range(num_atoms)]
    for e_pos, target in enumerate(edge_index[1].tolist()):
        sources[target].append(e_pos)
    t_src, t_dst = [], []
    rev_list = reverse_edge.tolist()
    for e_pos, start in enumerate(edge_index[0].tolist()):
        rev_e = rev_list[e_pos]
        for prev_e in sources[start]:
            if prev_e != rev_e:
                t_src.append(prev_e)
                t_dst.append(e_pos)
    return torch.tensor(t_src, dtype=torch.long), torch.tensor(t_dst, dtype=torch.long)


def collate_piezopharm_batch(items: list[dict]) -> dict[str, torch.Tensor | int]:
    nodes, edges, bond_feats, reverse, membership = [], [], [], [], []
    trans_src_parts, trans_dst_parts = [], []
    node_offset = 0
    edge_offset = 0

    for graph_idx, item in enumerate(items):
        x = item['x']
        e_idx = item['edge_index']
        e_attr = item['edge_attr']
        rev = item['reverse_edge']
        t_src, t_dst = _item_transitions(len(x), e_idx, rev)

        nodes.append(x)
        edges.append(e_idx + node_offset)
        bond_feats.append(e_attr)
        reverse.append(rev + edge_offset)
        trans_src_parts.append(t_src + edge_offset)
        trans_dst_parts.append(t_dst + edge_offset)
        membership.append(torch.full((len(x),), graph_idx, dtype=torch.long))

        node_offset += len(x)
        edge_offset += len(e_attr)

    return {
        'x': torch.cat(nodes, dim=0),
        'edge_index': torch.cat(edges, dim=1) if edges else torch.zeros((2, 0), dtype=torch.long),
        'edge_attr': torch.cat(bond_feats, dim=0) if bond_feats else torch.zeros((0, 14), dtype=torch.float32),
        'reverse_edge': torch.cat(reverse, dim=0) if reverse else torch.zeros((0,), dtype=torch.long),
        'trans_src': torch.cat(trans_src_parts, dim=0) if trans_src_parts else torch.zeros((0,), dtype=torch.long),
        'trans_dst': torch.cat(trans_dst_parts, dim=0) if trans_dst_parts else torch.zeros((0,), dtype=torch.long),
        'membership': torch.cat(membership, dim=0),
        'num_graphs': len(items),
        'd2d': torch.stack([item['d2d'] for item in items], dim=0),
        'd3d': torch.stack([item['d3d'] for item in items], dim=0),
        'stereo_scaled': torch.stack([item['stereo_scaled'] for item in items], dim=0),
        'stereo_raw': torch.stack([item['stereo_raw'] for item in items], dim=0),
        'labels': torch.tensor([item['y_piezo'] for item in items], dtype=torch.float32),
        'y_sohncke': torch.tensor([item['y_sohncke'] for item in items], dtype=torch.float32),
        'y_polar': torch.tensor([item['y_polar'] for item in items], dtype=torch.float32),
        'y_achiral_pg': torch.tensor([item['y_achiral_pg'] for item in items], dtype=torch.float32),
        'allowed_ratio': torch.tensor([item['allowed_ratio'] for item in items], dtype=torch.float32),
        'has_pot_tet': torch.tensor([item['has_pot_tet'] for item in items], dtype=torch.float32),
        'entity_indices': torch.tensor([item['entity_index'] for item in items], dtype=torch.long),
    }
