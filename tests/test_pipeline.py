#!/usr/bin/env python3
"""Unit and smoke verification suite for the enhanced PiezoPharmNet pipeline."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / 'src'))

from dataset import PiezoPharmDataset, collate_piezopharm_batch
from features import (
    build_feature_cache,
    extract_3d_conformer_multipole,
    extract_stereo_graph_and_summary,
    parse_entity_mol,
)
from loss import HierarchicalSymmetryLoss
from model import PiezoPharmNet


class TestPiezoPharmNetPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((BASE_DIR / 'configs' / 'config.json').read_text(encoding='utf-8'))

    def test_enantiomer_vs_meso_discrimination(self):
        """Enantiopure (2R,3R)-tartaric acid vs meso-(2R,3S)-tartaric acid must yield distinct stereo features."""
        # In linear SMILES chain traversal, identical '@H' tags on C2 and C3 have inverted local reference frames,
        # so 'O=C(O)[C@H](O)[C@H](O)C(=O)O' is meso-(2R,3S) and 'O=C(O)[C@H](O)[C@@H](O)C(=O)O' is chiral-(2R,3R).
        meso_tartaric = parse_entity_mol('O=C(O)[C@H](O)[C@H](O)C(=O)O')
        rr_tartaric = parse_entity_mol('O=C(O)[C@H](O)[C@@H](O)C(=O)O')

        nodes_rr, _, _, _, sum_rr = extract_stereo_graph_and_summary(rr_tartaric, self.cfg)
        nodes_meso, _, _, _, sum_meso = extract_stereo_graph_and_summary(meso_tartaric, self.cfg)

        self.assertEqual(nodes_rr.shape[1], 162)
        self.assertEqual(nodes_meso.shape[1], 162)
        # sum[7] is is_meso_candidate, sum[6] is net_RS_imbalance
        self.assertEqual(float(sum_rr[7]), 0.0)
        self.assertEqual(float(sum_meso[7]), 1.0)
        self.assertEqual(float(sum_rr[6]), 2.0)
        self.assertEqual(float(sum_meso[6]), 0.0)

    def test_3d_conformer_multipole_extraction(self):
        """3D conformer generator must distinguish polar vs centrosymmetric achiral molecules."""
        # p-dinitrobenzene (centrosymmetric, near-zero net dipole, high inversion symmetry)
        centrosym = parse_entity_mol('O=[N+]([O-])c1ccc([N+](=O)[O-])cc1')
        # p-nitroaniline (push-pull polar molecule, strong dipole, low inversion symmetry)
        polar_mol = parse_entity_mol('Nc1ccc([N+](=O)[O-])cc1')

        d3_centro = extract_3d_conformer_multipole(centrosym, self.cfg)
        d3_polar = extract_3d_conformer_multipole(polar_mol, self.cfg)

        self.assertEqual(len(d3_centro), 24)
        self.assertEqual(len(d3_polar), 24)
        self.assertEqual(float(d3_centro[0]), 1.0)
        self.assertEqual(float(d3_polar[0]), 1.0)
        # Dipole magnitude (index 12) should be much higher for p-nitroaniline than p-dinitrobenzene
        self.assertGreater(float(d3_polar[12]), float(d3_centro[12]) + 0.5)
        # 3D inversion symmetry score (index 22) should be higher for p-dinitrobenzene than p-nitroaniline
        self.assertGreater(float(d3_centro[22]), float(d3_polar[22]))

    def test_end_to_end_dataset_model_and_loss(self):
        """Verify cache building, dataset preprocessing, forward pass, batch peer invariance, and backward gradients."""
        sample_rows = [
            {
                'canonical_smiles': 'O=C(O)[C@H](O)[C@H](O)C(=O)O',
                'connectivity_smiles': 'O=C(O)C(O)C(O)C(=O)O',
                'observed_label': '1',
                'y_piezo': '1',
                'y_sohncke': '1',
                'y_polar': '1',
                'y_achiral_pg': '0',
                'allowed_ratio': '1.0',
                'has_potential_tetrahedral': '1',
                'ro5_druglike': '1',
                'split': 'train',
            },
            {
                'canonical_smiles': 'O=C(O)[C@H](O)[C@@H](O)C(=O)O',
                'connectivity_smiles': 'O=C(O)C(O)C(O)C(=O)O',
                'observed_label': '0',
                'y_piezo': '0',
                'y_sohncke': '0',
                'y_polar': '0',
                'y_achiral_pg': '0',
                'allowed_ratio': '0.0',
                'has_potential_tetrahedral': '1',
                'ro5_druglike': '1',
                'split': 'train',
            },
            {
                'canonical_smiles': 'Nc1ccc([N+](=O)[O-])cc1',
                'connectivity_smiles': 'Nc1ccc([N+](=O)[O-])cc1',
                'observed_label': '1',
                'y_piezo': '1',
                'y_sohncke': '0',
                'y_polar': '1',
                'y_achiral_pg': '1',
                'allowed_ratio': '0.8',
                'has_potential_tetrahedral': '0',
                'ro5_druglike': '1',
                'split': 'train',
            },
            {
                'canonical_smiles': 'O=[N+]([O-])c1ccc([N+](=O)[O-])cc1',
                'connectivity_smiles': 'O=[N+]([O-])c1ccc([N+](=O)[O-])cc1',
                'observed_label': '0',
                'y_piezo': '0',
                'y_sohncke': '0',
                'y_polar': '0',
                'y_achiral_pg': '0',
                'allowed_ratio': '0.0',
                'has_potential_tetrahedral': '0',
                'ro5_druglike': '1',
                'split': 'validation',
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ent_csv = tmp / 'sample_entities.csv'
            import csv
            with ent_csv.open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
                w.writeheader()
                w.writerows(sample_rows)

            cache_dir = tmp / 'cache'
            build_feature_cache(ent_csv, cache_dir, self.cfg, workers=1)

            ds = PiezoPharmDataset(cache_dir)
            batch = collate_piezopharm_batch([ds[0], ds[1], ds[2], ds[3]])

            model = PiezoPharmNet(
                cfg=self.cfg,
                d2d_dim=ds.d2d.shape[1],
                d3d_dim=ds.d3d.shape[1],
                stereo_scaled_dim=ds.stereo_scaled.shape[1],
                stereo_raw_dim=ds.stereo_raw.shape[1],
            )
            criterion = HierarchicalSymmetryLoss(self.cfg)

            out = model.forward_components(batch)
            loss_sum, loss_dict = criterion(out, batch)
            self.assertTrue(torch.isfinite(loss_sum).item())
            loss_sum.backward()

            # Check gradients reach all three experts and graph backbones
            self.assertIsNotNone(model.topo_backbone.input.weight.grad)
            self.assertIsNotNone(model.stereo_cond_backbone.atom_encoder.weight.grad)
            self.assertIsNotNone(model.moe.aux_sohncke.weight.grad)
            self.assertIsNotNone(model.moe.aux_polar.weight.grad)
            self.assertIsNotNone(model.moe.aux_achiral_pg.weight.grad)

            # Check batch peer invariance
            model.eval()
            with torch.no_grad():
                single_score = model(collate_piezopharm_batch([ds[0]])).item()
                paired_score = model(collate_piezopharm_batch([ds[0], ds[2], ds[3]]))[0].item()
            self.assertAlmostEqual(single_score, paired_score, places=5)


if __name__ == '__main__':
    unittest.main()
