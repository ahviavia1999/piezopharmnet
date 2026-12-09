#!/usr/bin/env python3
"""Extract stereochemistry-aware 2D molecular graphs and zero-leakage 3D conformer multipole/symmetry features."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, Lipinski, rdMolDescriptors

rdBase.DisableLog('rdApp.*')

BASE_DIR = Path(__file__).resolve().parents[1]

HBD_SMARTS = Chem.MolFromSmarts('[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]')
HBA_SMARTS = Chem.MolFromSmarts(
    '[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),'
    '$([N;v3;!$(N-*=[O,N,P,S])]),n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]'
)
ROTATABLE_SMARTS = Chem.MolFromSmarts('[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]')


def one_hot(value, choices) -> list[float]:
    return [float(value == choice) for choice in choices] + [float(value not in choices)]


def parse_entity_mol(canonical_smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f'Invalid single-component SMILES: {canonical_smiles}')
    mol = Chem.RemoveHs(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    return mol


def compute_gasteiger_charges(mol: Chem.Mol) -> np.ndarray:
    mol_copy = Chem.Mol(mol)
    try:
        AllChem.ComputeGasteigerCharges(mol_copy)
        charges = []
        for atom in mol_copy.GetAtoms():
            val = float(atom.GetProp('_GasteigerCharge')) if atom.HasProp('_GasteigerCharge') else 0.0
            if not math.isfinite(val):
                val = 0.0
            charges.append(max(-2.0, min(2.0, val)))
        return np.asarray(charges, dtype=np.float32)
    except Exception:
        return np.zeros(mol.GetNumAtoms(), dtype=np.float32)


def extract_stereo_graph_and_summary(mol: Chem.Mol, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 162-dim stereo/symmetry-aware atom features, 14-dim bond features, and 10-dim stereo summary."""
    fcfg = cfg['features']
    lower, upper = fcfg['atomic_numbers']

    # Topological symmetry equivalence ranks (without breaking ties by chirality)
    stripped = Chem.Mol(mol)
    Chem.RemoveStereochemistry(stripped)
    topo_ranks = list(Chem.CanonicalRankAtoms(stripped, breakTies=False))
    topo_rank_counts = Counter(topo_ranks)

    # Potential stereo elements on connectivity graph
    pot_infos = Chem.FindPotentialStereo(stripped, cleanIt=True, flagPossible=True)
    pot_tet_atoms = {info.centeredOn for info in pot_infos if str(info.type) == 'Atom_Tetrahedral'}
    pot_db_bonds = {info.centeredOn for info in pot_infos if str(info.type) == 'Bond_Double'}

    # Assigned chiral centers on entity graph (use fast legacy CIP with fallback for giant macrocycles)
    try:
        chiral_centers = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=True))
    except Exception:
        chiral_centers = {}

    # HBD / HBA / rotatable bonds
    hbd_atoms = {m[0] for m in mol.GetSubstructMatches(HBD_SMARTS)} if HBD_SMARTS else set()
    hba_atoms = {m[0] for m in mol.GetSubstructMatches(HBA_SMARTS)} if HBA_SMARTS else set()
    rot_bonds = {
        mol.GetBondBetweenAtoms(m[0], m[1]).GetIdx()
        for m in mol.GetSubstructMatches(ROTATABLE_SMARTS)
        if mol.GetBondBetweenAtoms(m[0], m[1]) is not None
    } if ROTATABLE_SMARTS else set()

    charges = compute_gasteiger_charges(mol)
    n_atoms = max(1, mol.GetNumAtoms())

    atoms = []
    n_R, n_S, n_assigned_tet, n_unassigned_tet = 0, 0, 0, 0
    chiral_by_topo_rank = defaultdict(list)

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        base_feat = (
            one_hot(atom.GetAtomicNum(), range(lower, upper + 1))
            + one_hot(atom.GetTotalDegree(), fcfg['degrees'])
            + one_hot(atom.GetFormalCharge(), fcfg['formal_charges'])
            + one_hot(atom.GetTotalNumHs(), fcfg['total_hydrogens'])
            + one_hot(str(atom.GetHybridization()), fcfg['hybridizations'])
            + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100.0]
        )  # 147 dims

        chiral_tag = str(atom.GetChiralTag())
        tag_cw = float(chiral_tag == 'CHI_TETRAHEDRAL_CW')
        tag_ccw = float(chiral_tag == 'CHI_TETRAHEDRAL_CCW')
        tag_other = float(chiral_tag not in ('CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW'))

        cip = chiral_centers.get(idx, '')
        is_R = float(cip == 'R')
        is_S = float(cip == 'S')
        is_unassigned = float(cip == '?' or (idx in pot_tet_atoms and cip not in ('R', 'S')))
        is_pot_tet = float(idx in pot_tet_atoms)

        if cip == 'R':
            n_R += 1
            n_assigned_tet += 1
            chiral_by_topo_rank[topo_ranks[idx]].append('R')
        elif cip == 'S':
            n_S += 1
            n_assigned_tet += 1
            chiral_by_topo_rank[topo_ranks[idx]].append('S')
        elif cip != '':
            n_assigned_tet += 1
        elif idx in pot_tet_atoms:
            n_unassigned_tet += 1

        orbit_mult = topo_rank_counts[topo_ranks[idx]]
        is_sym_dup = float(orbit_mult > 1)
        orbit_mult_scaled = min(1.0, (orbit_mult - 1) / 6.0)
        in_small_ring = float(atom.IsInRingSize(3) or atom.IsInRingSize(4))
        in_common_ring = float(atom.IsInRingSize(5) or atom.IsInRingSize(6))
        is_hbd = float(idx in hbd_atoms)
        is_hba = float(idx in hba_atoms)
        q = float(charges[idx])
        abs_q = abs(q)

        stereo_sym_feat = [
            tag_cw,
            tag_ccw,
            tag_other,
            is_R,
            is_S,
            is_unassigned,
            is_pot_tet,
            is_sym_dup,
            orbit_mult_scaled,
            in_small_ring,
            in_common_ring,
            is_hbd,
            is_hba,
            q,
            abs_q,
        ]  # 15 dims -> total 162 dims
        atoms.append(base_feat + stereo_sym_feat)

    edges, bonds, reverse = [], [], []
    n_assigned_ez = 0
    for bond in mol.GetBonds():
        b_idx = bond.GetIdx()
        base_bond = (
            one_hot(str(bond.GetBondType()), fcfg['bond_types'])
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        )  # 7 dims

        bstereo = str(bond.GetStereo())
        s_none = float(bstereo == 'STEREONONE')
        s_any = float(bstereo == 'STEREOANY')
        s_z_cis = float(bstereo in ('STEREOZ', 'STEREOCIS'))
        s_e_trans = float(bstereo in ('STEREOE', 'STEREOTRANS'))
        is_pot_db = float(b_idx in pot_db_bonds)
        is_rot = float(b_idx in rot_bonds)
        has_stereo_end = float(
            bond.GetBeginAtomIdx() in pot_tet_atoms or bond.GetEndAtomIdx() in pot_tet_atoms
        )
        if s_z_cis or s_e_trans:
            n_assigned_ez += 1

        ext_bond = base_bond + [s_none, s_any, s_z_cis, s_e_trans, is_pot_db, is_rot, has_stereo_end]  # 14 dims
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_pos = len(edges)
        edges.extend([(start, end), (end, start)])
        bonds.extend([ext_bond, ext_bond])
        reverse.extend([edge_pos + 1, edge_pos])

    is_meso = float(
        n_assigned_tet >= 2
        and len(chiral_by_topo_rank) > 0
        and all(
            len(lbls) % 2 == 0 and lbls.count('R') == lbls.count('S')
            for lbls in chiral_by_topo_rank.values()
        )
    )
    sym_equiv_frac = sum(1 for r in topo_ranks if topo_rank_counts[r] > 1) / n_atoms

    stereo_summary = np.asarray([
        float(len(pot_tet_atoms)),
        float(len(pot_db_bonds)),
        float(n_assigned_tet),
        float(n_unassigned_tet),
        float(n_R),
        float(n_S),
        float(abs(n_R - n_S)),
        is_meso,
        float(sym_equiv_frac),
        float(n_assigned_ez),
    ], dtype=np.float32)

    node_dim = fcfg['node_dim']
    edge_dim = fcfg['edge_dim']
    return (
        np.asarray(atoms, dtype=np.float32).reshape(-1, node_dim),
        np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
        np.asarray(bonds, dtype=np.float32).reshape(-1, edge_dim),
        np.asarray(reverse, dtype=np.int64),
        stereo_summary,
    )


def extract_3d_conformer_multipole(mol: Chem.Mol, cfg: dict) -> np.ndarray:
    """Compute 24 zero-leakage 3D conformer shape, dipole projection, synthon geometry, and 3D symmetry scores."""
    fcfg = cfg['features']
    out = np.zeros(fcfg['conformer_3d_dim'], dtype=np.float32)
    try:
        # Skip expensive 3D embedding on ultra-large macrocycles (>85 heavy atoms) to prevent straggler hangs
        if mol.GetNumHeavyAtoms() > 85:
            return out
        mol_h = Chem.AddHs(mol)
        if mol_h.GetNumAtoms() > 160:
            return out
        params = AllChem.ETKDGv3()
        params.randomSeed = int(fcfg['conformer_seed'])
        params.maxIterations = int(fcfg['conformer_max_iterations'])
        params.useSmallRingTorsions = True
        if hasattr(params, 'timeout'):
            params.timeout = 2
        res = AllChem.EmbedMolecule(mol_h, params)
        if res != 0 and mol.GetNumHeavyAtoms() <= 55:
            params_rand = AllChem.ETKDGv3()
            params_rand.randomSeed = int(fcfg['conformer_seed'])
            params_rand.useRandomCoords = True
            params_rand.maxIterations = 20
            if hasattr(params_rand, 'timeout'):
                params_rand.timeout = 2
            res = AllChem.EmbedMolecule(mol_h, params_rand)
        if res != 0 or mol_h.GetNumConformers() == 0:
            return out

        conf = mol_h.GetConformer()
        coords = np.asarray(conf.GetPositions(), dtype=np.float64)
        if not np.isfinite(coords).all() or len(coords) < 2:
            return out

        masses = np.asarray([max(1.0, a.GetMass()) for a in mol_h.GetAtoms()], dtype=np.float64)
        atomic_nums = np.asarray([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.float64)
        charges = compute_gasteiger_charges(mol_h).astype(np.float64)

        # Center of mass frame & principal axes of inertia
        com = np.average(coords, axis=0, weights=masses)
        centered = coords - com

        # Inertia tensor
        r2 = np.sum(centered ** 2, axis=1)
        inertia = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                if i == j:
                    inertia[i, j] = np.sum(masses * (r2 - centered[:, i] ** 2))
                else:
                    inertia[i, j] = -np.sum(masses * centered[:, i] * centered[:, j])
        eigvals, eigvecs = np.linalg.eigh(inertia)
        # Project coordinates into principal inertial frame
        p_coords = centered @ eigvecs  # columns are principal axes

        npr1 = float(Descriptors3D.NPR1(mol_h))
        npr2 = float(Descriptors3D.NPR2(mol_h))
        rod_like = max(0.0, npr2 - npr1)
        disc_like = max(0.0, 2.0 - npr1 - npr2)
        sphere_like = max(0.0, npr1 + npr2 - 1.0)
        asphericity = float(Descriptors3D.Asphericity(mol_h))
        eccentricity = float(Descriptors3D.Eccentricity(mol_h))
        isf = float(Descriptors3D.InertialShapeFactor(mol_h))
        rog = float(Descriptors3D.RadiusOfGyration(mol_h)) / 10.0
        spherocity = float(Descriptors3D.SpherocityIndex(mol_h))
        pbf = float(rdMolDescriptors.CalcPBF(mol_h))

        # 3D Electrostatic Dipole vector in principal inertial frame
        dipole_vec = np.sum(charges[:, None] * p_coords, axis=0)
        dipole_mag = float(np.linalg.norm(dipole_vec))
        proj1, proj2, proj3 = abs(float(dipole_vec[0])), abs(float(dipole_vec[1])), abs(float(dipole_vec[2]))
        if dipole_mag > 1e-6:
            align1, align2, align3 = proj1 / dipole_mag, proj2 / dipole_mag, proj3 / dipole_mag
        else:
            align1 = align2 = align3 = 0.0

        # Positive vs negative charge center separation
        pos_mask = charges > 1e-4
        neg_mask = charges < -1e-4
        if np.any(pos_mask) and np.any(neg_mask):
            c_pos = np.average(p_coords[pos_mask], axis=0, weights=charges[pos_mask])
            c_neg = np.average(p_coords[neg_mask], axis=0, weights=-charges[neg_mask])
            q_sep = float(np.linalg.norm(c_pos - c_neg))
        else:
            q_sep = 0.0

        # HBD - HBA 3D vector geometry (heavy atoms)
        heavy_idx = [i for i, z in enumerate(atomic_nums) if z > 1]
        hbd_idx = [m[0] for m in mol_h.GetSubstructMatches(HBD_SMARTS)] if HBD_SMARTS else []
        hba_idx = [m[0] for m in mol_h.GetSubstructMatches(HBA_SMARTS)] if HBA_SMARTS else []
        if hbd_idx and hba_idx:
            da_vecs = []
            for d_i in hbd_idx:
                for a_i in hba_idx:
                    if d_i != a_i:
                        da_vecs.append(p_coords[a_i] - p_coords[d_i])
            if da_vecs:
                da_arr = np.asarray(da_vecs, dtype=np.float64)
                da_norms = np.linalg.norm(da_arr, axis=1)
                mean_da_dist = float(np.mean(da_norms)) / 10.0
                net_da = np.mean(da_arr, axis=0)
                net_da_norm = float(np.linalg.norm(net_da))
                if net_da_norm > 1e-6 and dipole_mag > 1e-6:
                    da_dipole_cos = float(abs(np.dot(net_da, dipole_vec)) / (net_da_norm * dipole_mag))
                else:
                    da_dipole_cos = 0.0
            else:
                mean_da_dist, da_dipole_cos = 0.0, 0.0
        else:
            mean_da_dist, da_dipole_cos = 0.0, 0.0

        # 3D Approximate Inversion & Mirror Symmetry Scores on heavy atoms
        # Evaluates whether the 3D conformer is close to having an inversion center (-r) or principal reflection plane
        h_coords = p_coords[heavy_idx]
        h_z = atomic_nums[heavy_idx]
        scale_r = max(1e-3, float(np.sqrt(np.mean(np.sum(h_coords ** 2, axis=1)))))

        inv_dists = []
        mir_dists_per_plane = [[], [], []]
        for z_val in np.unique(h_z):
            sub = h_coords[h_z == z_val]
            # Pairwise distance between sub and -sub
            diff_inv = np.linalg.norm(sub[:, None, :] - (-sub[None, :, :]), axis=-1)
            inv_dists.extend(np.min(diff_inv, axis=1).tolist())
            for plane_axis in range(3):
                reflected = sub.copy()
                reflected[:, plane_axis] *= -1.0
                diff_mir = np.linalg.norm(sub[:, None, :] - reflected[None, :, :], axis=-1)
                mir_dists_per_plane[plane_axis].extend(np.min(diff_mir, axis=1).tolist())

        mean_inv_rmsd = float(np.mean(inv_dists)) / scale_r
        min_mir_rmsd = min(float(np.mean(md)) / scale_r for md in mir_dists_per_plane)
        # Convert normalized discrepancy into [0, 1] symmetry score (1.0 = exact inversion/mirror symmetry)
        inv_sym_score = float(math.exp(-2.0 * mean_inv_rmsd))
        mir_sym_score = float(math.exp(-2.0 * min_mir_rmsd))

        raw_vals = [
            1.0,
            npr1,
            npr2,
            rod_like,
            disc_like,
            sphere_like,
            asphericity,
            eccentricity,
            min(10.0, isf),
            rog,
            spherocity,
            min(5.0, pbf),
            min(20.0, dipole_mag),
            min(20.0, proj1),
            min(20.0, proj2),
            min(20.0, proj3),
            align1,
            align2,
            align3,
            min(15.0, q_sep),
            min(5.0, mean_da_dist),
            da_dipole_cos,
            inv_sym_score,
            mir_sym_score,
        ]
        out = np.asarray([v if math.isfinite(v) else 0.0 for v in raw_vals], dtype=np.float32)
    except Exception:
        pass
    return out


def _worker_chunk(args_tuple):
    rows_chunk, cfg, calc_2d, desc_names = args_tuple
    desc_funcs = dict(Descriptors._descList) if calc_2d else {}
    node_parts, edge_parts, bond_parts, rev_parts = [], [], [], []
    stereo_list, conf3d_list, desc2d_list = [], [], []
    node_counts, edge_counts = [], []

    for smi in rows_chunk:
        mol = parse_entity_mol(smi)
        nodes, edges, bonds, rev, stereo_sum = extract_stereo_graph_and_summary(mol, cfg)
        conf3d = extract_3d_conformer_multipole(mol, cfg)
        node_parts.append(nodes)
        edge_parts.append(edges)
        bond_parts.append(bonds)
        rev_parts.append(rev)
        node_counts.append(len(nodes))
        edge_counts.append(len(bonds))
        stereo_list.append(stereo_sum)
        conf3d_list.append(conf3d)

        if calc_2d:
            stripped = Chem.Mol(mol)
            Chem.RemoveStereochemistry(stripped)
            vals = []
            for dname in desc_names:
                try:
                    v = float(desc_funcs[dname](stripped))
                    if not math.isfinite(v) or abs(v) > np.finfo(np.float32).max:
                        v = np.nan
                except Exception:
                    v = np.nan
                vals.append(v)
            desc2d_list.append(vals)

    return (
        node_parts,
        edge_parts,
        bond_parts,
        rev_parts,
        node_counts,
        edge_counts,
        np.asarray(stereo_list, dtype=np.float32),
        np.asarray(conf3d_list, dtype=np.float32),
        np.asarray(desc2d_list, dtype=np.float64) if calc_2d else None,
    )


def build_feature_cache(
    entities_csv: Path,
    output_dir: Path,
    cfg: dict,
    reuse_2d_npz: Path | None = None,
    workers: int = 8,
    limit: int = 0,
) -> None:
    with entities_csv.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if limit > 0:
        rows = rows[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    smiles_list = [r['canonical_smiles'] for r in rows]

    # Check if we can reuse existing 2D descriptor matrix D from server cache
    D_2d = None
    desc_names = []
    if reuse_2d_npz is not None and reuse_2d_npz.exists() and limit == 0:
        old_ent_csv = reuse_2d_npz.parent / 'entities.csv'
        with np.load(reuse_2d_npz, allow_pickle=False) as old_f:
            old_D = old_f['D']
            old_map = old_f['entity_to_connection']
            desc_names = [str(x) for x in old_f['descriptor_names']]
            if old_ent_csv.exists():
                with old_ent_csv.open(encoding='utf-8-sig', newline='') as ef:
                    old_smiles = [r['canonical_smiles'] for r in csv.DictReader(ef)]
                if old_smiles == smiles_list and len(old_map) == len(rows):
                    D_2d = old_D[old_map].astype(np.float32)
                    print(f'Verified exact canonical_smiles alignment and reused 2D descriptor matrix D ({D_2d.shape}) from {reuse_2d_npz}', flush=True)
                else:
                    smi_to_conn = {s: int(c) for s, c in zip(old_smiles, old_map)}
                    if all(s in smi_to_conn for s in smiles_list):
                        D_2d = np.asarray([old_D[smi_to_conn[s]] for s in smiles_list], dtype=np.float32)
                        print(f'Reindexed and reused 2D descriptor matrix D ({D_2d.shape}) by canonical_smiles from {reuse_2d_npz}', flush=True)

    calc_2d = D_2d is None
    if calc_2d:
        # Use standard 215 RDKit 2D descriptors excluding stereo center counts
        exclusions = {'NumAtomStereoCenters', 'NumUnspecifiedAtomStereoCenters', 'Ipc'}
        desc_names = [name for name, _ in Descriptors._descList if name not in exclusions]

    chunk_size = max(10, min(150, math.ceil(len(smiles_list) / max(1, workers * 16))))
    chunks = [
        (smiles_list[i:i + chunk_size], cfg, calc_2d, desc_names)
        for i in range(0, len(smiles_list), chunk_size)
    ]

    all_nodes, all_edges, all_bonds, all_revs = [], [], [], []
    node_offsets, edge_offsets = [0], [0]
    stereo_parts, conf3d_parts, desc2d_parts = [], [], []

    print(f'Extracting Stereo-2D + 3D Multipole features for {len(smiles_list):,} entities using {workers} workers...', flush=True)
    if workers <= 1:
        results = map(_worker_chunk, chunks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_worker_chunk, chunks)

    processed = 0
    try:
        for res in results:
            n_parts, e_parts, b_parts, r_parts, n_cnts, e_cnts, st_arr, c3_arr, d2_arr = res
            for nodes, edges, bonds, rev, n_c, e_c in zip(n_parts, e_parts, b_parts, r_parts, n_cnts, e_cnts):
                all_nodes.append(nodes)
                all_edges.append(edges + node_offsets[-1])
                all_bonds.append(bonds)
                all_revs.append(rev + edge_offsets[-1])
                node_offsets.append(node_offsets[-1] + n_c)
                edge_offsets.append(edge_offsets[-1] + e_c)
            stereo_parts.append(st_arr)
            conf3d_parts.append(c3_arr)
            if calc_2d and d2_arr is not None:
                desc2d_parts.append(d2_arr)
            processed += len(n_cnts)
            if processed % 10500 < len(n_cnts) or processed == len(smiles_list):
                print(f'  Processed {processed:,}/{len(smiles_list):,} entities', flush=True)
    finally:
        if workers > 1:
            pool.shutdown()

    if calc_2d:
        D_2d = np.concatenate(desc2d_parts, axis=0).astype(np.float32)

    stereo_mat = np.concatenate(stereo_parts, axis=0)
    conf3d_mat = np.concatenate(conf3d_parts, axis=0)

    # Save aligned entity table
    with (output_dir / 'entities.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        output_dir / 'stereo_graphs.npz',
        x=np.concatenate(all_nodes, axis=0),
        edge_index=np.concatenate(all_edges, axis=1) if all_edges else np.zeros((2, 0), dtype=np.int64),
        edge_attr=np.concatenate(all_bonds, axis=0) if all_bonds else np.zeros((0, cfg['features']['edge_dim']), dtype=np.float32),
        reverse_edge=np.concatenate(all_revs, axis=0) if all_revs else np.zeros((0,), dtype=np.int64),
        node_offsets=np.asarray(node_offsets, dtype=np.int64),
        edge_offsets=np.asarray(edge_offsets, dtype=np.int64),
    )

    np.savez_compressed(
        output_dir / 'multimodal_features.npz',
        D_2d=D_2d,
        D_3d=conf3d_mat,
        S_stereo=stereo_mat,
        descriptor_2d_names=np.asarray(desc_names),
        conformer_3d_names=np.asarray(cfg['features']['conformer_3d_names']),
        stereo_summary_names=np.asarray(cfg['features']['stereo_summary_names']),
    )

    manifest = {
        'status': 'completed',
        'entities': len(rows),
        'is_partial': limit > 0,
        'node_dim': cfg['features']['node_dim'],
        'edge_dim': cfg['features']['edge_dim'],
        'D_2d_dim': int(D_2d.shape[1]),
        'D_3d_dim': int(conf3d_mat.shape[1]),
        'S_stereo_dim': int(stereo_mat.shape[1]),
        'conformer_3d_success_rate': float(np.mean(conf3d_mat[:, 0])),
    }
    (output_dir / 'cache_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Feature cache saved to {output_dir}: {json.dumps(manifest)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE_DIR / 'configs' / 'config.json')
    parser.add_argument('--entities', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-2d-npz', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    cfg_data = json.loads(args.config.read_text(encoding='utf-8'))
    build_feature_cache(args.entities, args.output, cfg_data, args.reuse_2d_npz, args.workers, args.limit)
