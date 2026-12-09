# PiezoPharmNet

**PiezoPharmNet: A Physics-Guided Mixture-of-Experts for Single-Molecule Piezoelectric Screening of Organic and Drug-Like Crystals**

PiezoPharmNet is a zero-crystal-prior, tri-stream multimodal deep learning architecture for predicting whether an organic or drug-like molecule can crystallize into one of the 20 piezoelectric-allowed crystallographic point groups directly from its canonical isomeric SMILES.

## Architecture

PiezoPharmNet integrates three parallel physics-guided representation streams fused via log-probability calibrated gating:

1. **Stream 1 — 2D Topological Graph**: Directed bond-level message passing over molecular connectivity.
2. **Stream 2 — Stereo-3D FiLM Graph**: Non-backtracking bond-transition Feature-wise Linear Modulation (FiLM) conditioned on tetrahedral/double-bond stereochemistry, *meso* symmetry cues, and RDKit 3D conformer geometry.
3. **Stream 3 — 2D+3D Multipole Point-Group MoE**: Physics-informed soft routing across three crystallographic symmetry-breaking experts (**Chiral Sohncke**, **Polar Synthon**, and **Multipolar**) supervised by a hierarchical multi-task point-group objective.

## Repository Structure

```text
piezopharmnet/
├── configs/
│   └── config.json            # Model, feature, training, and evaluation hyperparameters
├── src/
│   ├── annotate_entities.py   # Point-group hierarchy and drug-scope annotation
│   ├── features.py            # Stereo-2D + 3D conformer multipole feature extraction
│   ├── dataset.py             # Dataset loading and graph batching
│   ├── model.py               # PiezoPharmNet tri-stream architecture
│   ├── loss.py                # Hierarchical multi-task point-group loss
│   ├── train.py               # Training script (full model and ablation variants)
│   ├── evaluate.py            # Evaluation metrics and summary aggregation
│   └── eval_checkpoint.py     # Checkpoint evaluation across subsets
├── scripts/
│   └── run_pipeline.sh        # Core end-to-end feature extraction, training, and evaluation
└── tests/
    └── test_pipeline.py       # Unit and end-to-end smoke test suite
```

## Installation

Python 3.11 is recommended:

```bash
pip install -r requirements.txt
```

Run the unit and smoke verification suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

## Usage

After preparing the annotated entity tables under `data/annotations/`:

```bash
bash scripts/run_pipeline.sh
```

Or run individual stages directly:

```bash
# 1. Extract multimodal feature cache
python src/features.py --entities data/annotations/csd_main_annotated.csv --output data/cache/csd_main --workers 8

# 2. Train PiezoPharmNet
python src/train.py --cache data/cache/csd_main --variant full --seed 42 --device auto --predict-test --output outputs/runs/full/42

# 3. Evaluate predictions
python src/evaluate.py --runs-dir outputs/runs --output outputs/evaluation_summary.json
```

## Data Availability

No crystal database files are redistributed in this repository. Original crystal structures were obtained from the [Cambridge Crystallographic Data Centre (CCDC / CSD)](https://www.ccdc.cam.ac.uk/) (institutional subscription or license required) and the [Crystallography Open Database (COD)](https://www.crystallography.net/cod/).

## License

Released under the [MIT License](LICENSE).
