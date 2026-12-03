# PatentChemist

**Learning Medicinal Chemists’ Design Directions from Patent Molecular Evolution**

PatentChemist is a BART-style encoder–decoder that generates analogues from a seed SMILES.

> Manuscript under review. Citation entry will be added upon publication.

## Installation

```bash
pip install -r requirements.txt
# pysmilesutils is not on PyPI; install from GitHub:
pip install git+https://github.com/MolecularAI/pysmilesutils.git
```

## Quick start: generate analogues

```bash
cd code
python generate.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --n 1000 --out analogs.csv
```

A single consumer-grade GPU (≥16 GB) is sufficient; CPU works but is slow.

## Pre-training corpus

```bash
cd code
python build_pretrain_corpus.py \
  --compounds <compounds.parquet> \
  --test <test_plain.pkl> \
  --dev <dev_1000.parquet> \
  --out ../data/pretrain_corpus_v5.smi
```

The script filters by molecular weight, canonicalizes and deduplicates SMILES, and excludes molecules present in the test or development split.

## ZINC-trained FUDGE discriminator

```bash
cd code
python train_fudge_zinc.py \
  --zinc <zinc.tab> \
  --ckpt ../weights/patentchemist/best.ckpt \
  --vocab ../weights/patentchemist/vocab.json \
  --out runs/zinc_fudge
```

Pairs are built from ZINC only; the train/validation split is by Murcko scaffold.

## Training

Fine-tuning inputs are pickled dicts of the form `{"input": [...], "target": [...]}` (directed pairs, `smiles_A → smiles_B`).

```bash
cd code
# Stage 1: BART denoising pre-training.
python pretrain.py --corpus <corpus.smi> --out runs/pretrain \
    --epochs 5 --token_batch_size 12000 --seed 42

# Stage 2: molecular-pair fine-tuning
python train.py --train_pkl <train.pkl> --val_pkl <val.pkl> \
    --pretrained runs/pretrain/best.ckpt --out runs/finetuned \
    --epochs 2 --token_batch_size 12000 --lr 5e-4 --seed 42
```

Both scripts save raw `best.pt` and `best.ckpt` (`{state_dict, hyper_parameters}`); the latter is what `train.py` and `generate.py` load.

## Case-study data

`data/TRPA1_patent_compound.csv`, `data/eft508_case_molecules.csv`, `data/trpa1_case_molecules.csv`, `data/mnk_data.sdf`, and `data/trpa1_data.sdf` support the TRPA1 and MNK case studies. The two SDF files are not tracked in Git and are distributed as release assets.

## License

- **Code**: MIT (see `LICENSE`).
- **Datasets & benchmark** (`data/`, `zo19/`): CC-BY-4.0 (see `LICENSE-DATA`).
- **Model weights** (`weights/`): CC-BY-4.0 (see `LICENSE-DATA`).
- The source data derive from SureChEMBL and follow its original license terms; redistribution conditions of the derived SMILES collections are given in `LICENSE-DATA`.

## Large files

`data/interpat_14m.parquet` (~193 MB) and `weights/patentchemist/best.ckpt` (758 MB) exceed GitHub's 100 MB per-file limit and are distributed as release assets. After cloning, download them into place:

```bash
wget -O data/interpat_14m.parquet https://github.com/Haomiaowu/PatentChemist/releases/download/v1.0/interpat_14m.parquet
wget -O weights/patentchemist/best.ckpt https://github.com/Haomiaowu/PatentChemist/releases/download/v1.0/best.ckpt
```

