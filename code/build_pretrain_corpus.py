"""Build the PatentChemist pre-training corpus from SureChEMBL."""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _canon_pair(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        iso = Chem.MolToSmiles(m)
        nost = Chem.MolToSmiles(m, isomericSmiles=False)
        return iso, nost
    except Exception:
        return None


def _canon_nostereo(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def load_protected(test_path, dev_path, workers, chunksize):
    refs = []

    test = pickle.load(open(test_path, "rb"))
    for it in test:
        refs.append(it["seed"])
        refs.extend(it["targets"])

    dev = pd.read_parquet(dev_path)
    for seed, targets in zip(dev["seed"].tolist(), dev["targets"].tolist()):
        refs.append(seed)
        refs.extend(list(targets))

    with Pool(workers) as p:
        cans = p.map(_canon_nostereo, refs, chunksize=chunksize)

    return {x for x in cans if x is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compounds", required=True, help="SureChEMBL compounds.parquet")
    ap.add_argument("--test", required=True, help="held-out test split (pickle)")
    ap.add_argument("--dev", required=True, help="development split (parquet)")
    ap.add_argument("--out", required=True, help="output .smi file")
    ap.add_argument("--stats", default="", help="output stats JSON (default: <out>.stats.json)")
    ap.add_argument("--mw_min", type=float, default=150.0)
    ap.add_argument("--mw_max", type=float, default=900.0)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--chunksize", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0, help="debug: only process first N compounds")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    stats_path = args.stats or args.out + ".stats.json"

    print("loading protected molecules ...")
    protected = load_protected(args.test, args.dev, args.workers, args.chunksize)
    print(f"protected molecules: {len(protected)}")

    print("reading compounds ...")
    df = pd.read_parquet(args.compounds, columns=["smiles", "mol_weight"])
    total = len(df)
    mask = (df["mol_weight"] >= args.mw_min) & (df["mol_weight"] <= args.mw_max)
    df = df.loc[mask, ["smiles"]].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    print(f"total compounds: {total}")
    print(f"after MW [{args.mw_min}, {args.mw_max}]: {len(df)}")

    smiles = df["smiles"].astype(str).tolist()

    print("canonicalizing ...")
    with Pool(args.workers) as p:
        canon = p.map(_canon_pair, smiles, chunksize=args.chunksize)

    seen = set()
    kept = []
    n_invalid = 0
    n_dup = 0
    n_drop = 0

    for pair in canon:
        if pair is None:
            n_invalid += 1
            continue
        iso, nost = pair
        if iso in seen:
            n_dup += 1
            continue
        seen.add(iso)
        if nost in protected:
            n_drop += 1
            continue
        kept.append(iso)

    print(f"invalid: {n_invalid}")
    print(f"duplicates: {n_dup}")
    print(f"dropped (protected): {n_drop}")
    print(f"final unique canonical: {len(kept)}")

    with open(args.out, "w") as f:
        f.write("\n".join(kept))
        f.write("\n")
    print(f"wrote {len(kept)} SMILES -> {args.out}")

    stats = {
        "source": args.compounds,
        "test_split": args.test,
        "dev_split": args.dev,
        "output": args.out,
        "total_compounds": total,
        "after_mw": len(df),
        "invalid": n_invalid,
        "duplicates": n_dup,
        "protected_molecules": len(protected),
        "dropped_protected": n_drop,
        "final_unique": len(kept),
        "mw_min": args.mw_min,
        "mw_max": args.mw_max,
        "workers": args.workers,
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote stats -> {stats_path}")


if __name__ == "__main__":
    main()
