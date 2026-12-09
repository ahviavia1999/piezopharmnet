#!/usr/bin/env python3
"""Annotate CSD and COD entities with crystallographic point-group hierarchy and drug-scope metadata."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski

BASE_DIR = Path(__file__).resolve().parents[1]

# 20 Piezoelectric point groups partitioned by physical crystallographic mechanism:
# 1. Sohncke (chiral) piezoelectric point groups (10 groups; 432 is Sohncke but non-piezoelectric)
SOHNCKE_PIEZO_PGS = {'1', '2', '222', '4', '422', '3', '32', '6', '622', '23'}
# 2. Polar (pyroelectric / ferroelectric-allowed) point groups (10 groups)
POLAR_PIEZO_PGS = {'1', '2', 'm', 'mm2', '4', '4mm', '3', '3m', '6', '6mm'}
# 3. Achiral (non-Sohncke, contains mirror or rotoinversion) piezoelectric point groups (10 groups)
ACHIRAL_PIEZO_PGS = {'m', 'mm2', '4mm', '3m', '6mm', '-4', '-42m', '-6', '-6m2', '-43m'}
# 4. Non-polar achiral multipolar piezoelectric point groups
MULTIPOLAR_NONPOLAR_PGS = {'-4', '-42m', '-6', '-6m2', '-43m'}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_record_hierarchy(records_path: Path) -> dict[str, dict]:
    by_entity = defaultdict(list)
    for row in read_csv(records_path):
        by_entity[row['canonical_smiles']].append(row)

    hierarchy = {}
    for smi, recs in by_entity.items():
        n_rec = len(recs)
        pos_recs = [r for r in recs if int(r['record_label']) == 1]
        n_pos = len(pos_recs)
        all_pgs = sorted({r['point_group'] for r in recs})
        pos_pgs = {r['point_group'] for r in pos_recs}

        n_sohncke = sum(1 for r in pos_recs if r['point_group'] in SOHNCKE_PIEZO_PGS)
        n_polar = sum(1 for r in pos_recs if r['point_group'] in POLAR_PIEZO_PGS)
        n_achiral_pg = sum(1 for r in pos_recs if r['point_group'] in ACHIRAL_PIEZO_PGS)

        z_primes = [float(r['z_prime']) for r in recs if r.get('z_prime') not in (None, '')]
        max_z_prime = max(z_primes) if z_primes else 1.0

        hierarchy[smi] = {
            'y_piezo': int(n_pos > 0),
            'y_sohncke': int(n_sohncke > 0),
            'y_polar': int(n_polar > 0),
            'y_achiral_pg': int(n_achiral_pg > 0),
            'allowed_ratio': round(n_pos / n_rec, 6),
            'polar_ratio': round(n_polar / n_rec, 6),
            'n_sohncke_records': n_sohncke,
            'n_polar_records': n_polar,
            'n_achiral_pg_records': n_achiral_pg,
            'max_z_prime': max_z_prime,
            'point_groups': ';'.join(all_pgs),
        }
    return hierarchy


def stereo_and_druglike_flags(canonical_smiles: str) -> dict:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise ValueError(f'Cannot parse SMILES: {canonical_smiles}')
    mol_no_h = Chem.RemoveHs(mol)

    # Potential stereocenters on stereo-stripped copy (matching frozen FindPotentialStereo contract)
    stripped = Chem.Mol(mol_no_h)
    Chem.RemoveStereochemistry(stripped)
    pot_infos = Chem.FindPotentialStereo(stripped, cleanIt=True, flagPossible=True)
    pot_tet = sum(1 for info in pot_infos if str(info.type) == 'Atom_Tetrahedral')
    pot_db = sum(1 for info in pot_infos if str(info.type) == 'Bond_Double')

    # Assigned stereocenters on the actual entity SMILES (use fast legacy CIP with fallback)
    try:
        chiral_centers = Chem.FindMolChiralCenters(mol_no_h, includeUnassigned=True, useLegacyImplementation=True)
    except Exception:
        chiral_centers = [
            (a.GetIdx(), 'CW' if str(a.GetChiralTag()) == 'CHI_TETRAHEDRAL_CW' else 'CCW')
            for a in mol_no_h.GetAtoms()
            if str(a.GetChiralTag()) in ('CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW')
        ]
    n_assigned_tet = sum(1 for _, label in chiral_centers if label != '?')
    n_unassigned_tet = sum(1 for _, label in chiral_centers if label == '?')

    # Meso / topological symmetry detection:
    ranks = list(Chem.CanonicalRankAtoms(mol_no_h, breakTies=False))
    rank_counts = Counter(ranks)
    sym_equiv_fraction = sum(1 for r in ranks if rank_counts[r] > 1) / max(1, mol_no_h.GetNumAtoms())

    chiral_by_topo_rank = defaultdict(list)
    topo_ranks = list(Chem.CanonicalRankAtoms(stripped, breakTies=False))
    for idx, label in chiral_centers:
        if label in ('R', 'S'):
            chiral_by_topo_rank[topo_ranks[idx]].append(label)
    is_meso_candidate = int(
        n_assigned_tet >= 2
        and all(
            len(lbls) % 2 == 0 and lbls.count('R') == lbls.count('S')
            for lbls in chiral_by_topo_rank.values()
        )
        and len(chiral_by_topo_rank) > 0
    )

    mw = Descriptors.MolWt(mol_no_h)
    logp = Crippen.MolLogP(mol_no_h)
    hbd = Lipinski.NumHDonors(mol_no_h)
    hba = Lipinski.NumHAcceptors(mol_no_h)
    ro5_pass = int(mw <= 500.0 and logp <= 5.0 and hbd <= 5 and hba <= 10)

    return {
        'potential_tetrahedral': pot_tet,
        'potential_double_bond': pot_db,
        'assigned_tetrahedral': n_assigned_tet,
        'unassigned_tetrahedral': n_unassigned_tet,
        'has_potential_tetrahedral': int(pot_tet > 0),
        'has_assigned_tetrahedral': int(n_assigned_tet > 0),
        'is_meso_candidate': is_meso_candidate,
        'sym_equiv_atom_fraction': round(sym_equiv_fraction, 6),
        'ro5_druglike': ro5_pass,
    }


def load_chembl_matches(matched_path: Path) -> dict[str, dict]:
    if not matched_path.exists():
        return {}
    mapping = {}
    for row in read_csv(matched_path):
        mapping[row['canonical_smiles']] = {
            'clinical_match_level': row['clinical_match_level'],
            'approved_match_level': row['approved_match_level'],
            'chembl_names': row['chembl_names'],
            'approved_names': row['approved_names'],
            'max_family_phase': row['max_family_phase'],
        }
    return mapping


def main() -> None:
    out_dir = BASE_DIR / 'data' / 'annotations'
    out_dir.mkdir(parents=True, exist_ok=True)

    chembl_map = load_chembl_matches(BASE_DIR / 'data' / 'chembl_drugs' / 'matched_crystal_entities.csv')

    # 1. Process CSD main split
    csd_out_path = out_dir / 'csd_main_annotated.csv'
    if csd_out_path.exists() and csd_out_path.stat().st_size > 10_000_000:
        print('Loading existing CSD main annotated entities...', flush=True)
        csd_rows = [
            {
                **r,
                'y_piezo': int(r['y_piezo']),
                'y_sohncke': int(r['y_sohncke']),
                'y_polar': int(r['y_polar']),
                'y_achiral_pg': int(r['y_achiral_pg']),
                'is_meso_candidate': int(r['is_meso_candidate']),
                'has_potential_tetrahedral': int(r['has_potential_tetrahedral']),
                'ro5_druglike': int(r['ro5_druglike']),
            }
            for r in read_csv(csd_out_path)
        ]
    else:
        print('Aggregating CSD main records point-group hierarchy...', flush=True)
        csd_pg = aggregate_record_hierarchy(BASE_DIR / 'data' / 'csd_labeled' / 'main_records.csv')

        csd_rows = []
        for split in ('train', 'validation', 'test'):
            path = BASE_DIR / 'data' / 'csd_split' / f'main_{split}.csv'
            for row in read_csv(path):
                smi = row['canonical_smiles']
                pg_info = csd_pg[smi]
                if int(row['observed_label']) != pg_info['y_piezo']:
                    raise ValueError(f'Label mismatch for {smi}')
                flags = stereo_and_druglike_flags(smi)
                drug_info = chembl_map.get(smi, {
                    'clinical_match_level': 'none',
                    'approved_match_level': 'none',
                    'chembl_names': '',
                    'approved_names': '',
                    'max_family_phase': '',
                })
                csd_rows.append({**row, **pg_info, **flags, **drug_info})

        write_csv(csd_out_path, csd_rows)
        print(f'Wrote {len(csd_rows):,} CSD main annotated entities.', flush=True)

    # 2. Process COD external dataset
    print('Aggregating COD external records point-group hierarchy...', flush=True)
    cod_pg = aggregate_record_hierarchy(BASE_DIR / 'data' / 'cod_external' / 'cod_external_records.csv')
    cod_scaffolds = {
        r['canonical_smiles']: r.get('group_id') or r.get('scaffold_smiles') or r['connectivity_smiles']
        for r in read_csv(BASE_DIR / 'data' / 'cod_external' / 'entity_scaffold_audit.csv')
    }
    cod_drug_cases = {
        r['canonical_smiles']: r
        for r in read_csv(BASE_DIR / 'data' / 'chembl_drugs' / 'COD_drug_cases.csv')
    }

    cod_rows = []
    for row in read_csv(BASE_DIR / 'data' / 'cod_external' / 'cod_external_entities.csv'):
        smi = row['canonical_smiles']
        pg_info = cod_pg[smi]
        flags = stereo_and_druglike_flags(smi)
        dc = cod_drug_cases.get(smi)
        drug_info = {
            'clinical_match_level': dc['clinical_match_level'] if dc else 'none',
            'approved_match_level': dc['approved_match_level'] if dc else 'none',
            'chembl_names': dc['chembl_names'] if dc else '',
            'approved_names': dc['approved_names'] if dc else '',
            'max_family_phase': dc['max_family_phase'] if dc else '',
        }
        cod_rows.append({
            **row,
            'group_id': cod_scaffolds.get(smi, smi),
            'split': 'cod_external',
            **pg_info,
            **flags,
            **drug_info,
        })

    write_csv(out_dir / 'cod_external_annotated.csv', cod_rows)
    print(f'Wrote {len(cod_rows):,} COD external annotated entities.', flush=True)

    # 3. Summarize mechanism statistics for documentation
    summary = {'csd_main': {}, 'cod_external': {}}
    for name, dataset_rows in (('csd_main', csd_rows), ('cod_external', cod_rows)):
        total = len(dataset_rows)
        pos = sum(r['y_piezo'] for r in dataset_rows)
        sohncke = sum(r['y_sohncke'] for r in dataset_rows)
        polar = sum(r['y_polar'] for r in dataset_rows)
        achiral_pg = sum(r['y_achiral_pg'] for r in dataset_rows)
        meso = [r for r in dataset_rows if r['is_meso_candidate'] == 1]
        meso_pos = sum(r['y_piezo'] for r in meso)
        achiral_mol = [r for r in dataset_rows if r['has_potential_tetrahedral'] == 0]
        achiral_mol_pos = sum(r['y_piezo'] for r in achiral_mol)
        achiral_mol_polar = sum(r['y_polar'] for r in achiral_mol)
        ro5 = [r for r in dataset_rows if r['ro5_druglike'] == 1]
        ro5_pos = sum(r['y_piezo'] for r in ro5)

        summary[name] = {
            'total_entities': total,
            'piezo_positives': pos,
            'piezo_prevalence': round(pos / total, 4),
            'sohncke_positives': sohncke,
            'polar_positives': polar,
            'achiral_point_group_positives': achiral_pg,
            'meso_candidates': len(meso),
            'meso_candidate_piezo_rate': round(meso_pos / max(1, len(meso)), 4),
            'achiral_molecules_no_pot_tet': len(achiral_mol),
            'achiral_molecules_piezo_positives': achiral_mol_pos,
            'achiral_molecules_piezo_rate': round(achiral_mol_pos / max(1, len(achiral_mol)), 4),
            'achiral_molecules_polar_positives': achiral_mol_polar,
            'ro5_druglike_entities': len(ro5),
            'ro5_druglike_positives': ro5_pos,
        }

    (out_dir / 'annotation_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
