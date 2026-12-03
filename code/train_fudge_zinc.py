#!/usr/bin/env python3
"""Train a FUDGE discriminator on ZINC molecules."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from molbart.utils.tokenizers import ChemformerTokenizer
from model import BART
from data_utils import batch_encode

RDLogger.DisableLog("rdApp.*")

START, PAD = 2, 0
SMARTS_TOKEN_RE = re.compile(r"\[[^\]]*\]|%\d+|\d|[A-Za-z]+|.")
_RESERVE = list("[#]-=!~:*;,&|(){}%0123456789abcnopsfijklABCNOPSFIKlH") + [
    "[*]", "[H]", "[#1]", "[#6]", "[#7]", "[#8]", "[#9]", "[#15]", "[#16]",
    "[#17]", "[#35]", "[#53]", "[#6,#7]", "[#6,#7,#8]", "[#7,#8]", "[#6,#8]",
]


class SmartsVocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def from_smarts_list(cls, smarts_list):
        seen, have = [], set()
        for s in smarts_list:
            for t in SMARTS_TOKEN_RE.findall(s):
                if t not in have:
                    have.add(t)
                    seen.append(t)
        for t in _RESERVE:
            if t not in have:
                have.add(t)
                seen.append(t)
        return cls(["<pad>", "<unk>"] + seen)

    def encode(self, smarts):
        unk = self.stoi["<unk>"]
        return [self.stoi.get(t, unk) for t in SMARTS_TOKEN_RE.findall(smarts)]

    def __len__(self):
        return len(self.itos)


class SmartsEncoder(nn.Module):
    def __init__(self, vocab_size, d=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * d, 1)

    def forward(self, ids, pad_mask):
        x = self.emb(ids)
        out, _ = self.gru(x)
        w = self.attn(out).squeeze(-1).masked_fill(pad_mask, float("-inf")).softmax(1)
        return (out * w.unsqueeze(-1)).sum(1)


class FUDGEDiscriminator(nn.Module):
    def __init__(self, smarts_vocab_size, cand_emb, d_h=768, d_s=512, d_mid=768):
        super().__init__()
        self.smarts = SmartsEncoder(smarts_vocab_size)
        self.norm_h = nn.LayerNorm(d_h)
        self.norm_s = nn.LayerNorm(d_s)
        self.proj = nn.Sequential(
            nn.Linear(d_h + d_s, d_mid), nn.GELU(),
            nn.Linear(d_mid, d_mid), nn.GELU())
        self.W = nn.Linear(d_mid, d_h, bias=False)
        self.cand_bias = nn.Parameter(torch.zeros(cand_emb.size(0)))
        self.register_buffer("cand_emb", cand_emb.clone().float())

    def smarts_vec(self, ids, pad_mask):
        return self.norm_s(self.smarts(ids, pad_mask))

    def forward(self, h_t, s, s_idx=None):
        s = s[s_idx] if s_idx is not None else s
        g = self.proj(torch.cat([self.norm_h(h_t), s], dim=1))
        q = self.W(g)
        logits = q @ self.cand_emb.T / (self.cand_emb.size(1) ** 0.5)
        return logits + self.cand_bias


def murcko_smarts(mol):
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not sc:
            return None
        q = Chem.MolFromSmiles(sc)
        if q is None:
            return None
        return Chem.MolToSmarts(q)
    except Exception:
        return None


def load_zinc(path, limit):
    sep = "\t" if path.endswith((".tab", ".tsv")) else ","
    df = pd.read_csv(path, sep=sep, comment="#")
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "smiles" not in df.columns:
        df = pd.read_csv(path, sep=sep, comment="#", header=None)
        df.columns = ["smiles"] + [f"col{i}" for i in range(1, df.shape[1])]
    smis = df["smiles"].astype(str).tolist()
    if limit:
        smis = smis[:limit]
    return smis


def build_scaffold_groups(smis):
    groups = defaultdict(list)
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        q = murcko_smarts(m)
        if q is None:
            continue
        groups[q].append(s)
    return {k: v for k, v in groups.items() if len(v) >= 2}


def select_scaffolds(groups, max_scaffolds, rng):
    keys = sorted(groups)
    rng.shuffle(keys)
    if max_scaffolds and len(keys) > max_scaffolds:
        keys = keys[:max_scaffolds]
    return keys


def build_pairs(groups, keys, split_name, pairs_per_scaffold, rng):
    all_mols = [s for k in keys for s in groups[k]]
    records = []
    for k in keys:
        mols = groups[k]
        q = Chem.MolFromSmarts(k)
        if q is None:
            continue
        for _ in range(pairs_per_scaffold):
            if len(mols) < 2:
                break
            i, j = rng.sample(range(len(mols)), 2)
            seed, target = mols[i], mols[j]
            records.append({"seed": seed, "target": target, "smarts": k,
                            "label": 1, "split": split_name})
            neg = None
            for _ in range(50):
                cand = all_mols[rng.randrange(len(all_mols))]
                cm = Chem.MolFromSmiles(cand)
                if cm is None or cand in mols:
                    continue
                if not cm.HasSubstructMatch(q):
                    neg = cand
                    break
            if neg is not None:
                records.append({"seed": seed, "target": neg, "smarts": k,
                                "label": 0, "split": split_name})
    return records


def load_model(ckpt_path, vocab_path, device):
    tok = ChemformerTokenizer(filename=vocab_path)
    ck = torch.load(ckpt_path, map_location="cpu")
    sd, hp = ck["state_dict"], ck["hyper_parameters"]
    if any(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    model = BART(
        vocabulary_size=hp.get("vocabulary_size", len(tok)),
        d_model=hp.get("d_model", 768),
        num_layers=hp.get("num_layers", 12),
        num_heads=hp.get("num_heads", 12),
        d_hidden=hp.get("d_hidden", 2048),
        dropout=hp.get("dropout", 0.0),
        max_seq_len=hp.get("max_seq_len", 256),
        pad_token_idx=hp.get("pad_token_idx", PAD),
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, tok


def target_tokens(tokenizer, smi, max_seq_len):
    toks = tokenizer.tokenize([smi])[0]
    if not toks or len(toks) > max_seq_len:
        return None
    ids = tokenizer.convert_tokens_to_ids([toks])[0]
    return list(ids)


def extract_examples(model, tok, records, smarts_to_idx, device,
                     max_seq_len, prefix_per_seq, rng):
    by_seed = defaultdict(list)
    for r in records:
        by_seed[r["seed"]].append(r)

    H, CAND, S_IDX, LAB, SPLIT = [], [], [], [], []
    t0 = time.time()
    for si, (seed, recs) in enumerate(by_seed.items()):
        enc_ids, enc_mask = batch_encode(tok, [seed], max_seq_len)
        enc_ids, enc_mask = enc_ids.to(device), enc_mask.to(device)
        with torch.no_grad():
            mem = model.encode(enc_ids, enc_mask)

        items = []
        for r in recs:
            ids = target_tokens(tok, r["target"], max_seq_len)
            if ids is None:
                continue
            items.append((r, ids))
        if not items:
            continue

        B = len(items)
        L = max(len(ids) for _, ids in items)
        ys = torch.full((1 + L, B), PAD, dtype=torch.long)
        for j, (_, ids) in enumerate(items):
            ys[0, j] = START
            ys[1:1 + len(ids), j] = torch.tensor(ids)
        ypad = ys == PAD
        ys, ypad = ys.to(device), ypad.to(device)

        mem_b = mem.repeat(1, B, 1)
        mem_pad = enc_mask.repeat(1, B)
        with torch.no_grad():
            _, hid = model.decode_step(ys, ypad, mem_b, mem_pad, return_hidden=True)
        hid = hid.to(torch.float16).cpu()

        for j, (r, ids) in enumerate(items):
            picks = rng.sample(range(len(ids)), min(prefix_per_seq, len(ids)))
            for t in picks:
                H.append(hid[t, j])
                CAND.append(ids[t])
                S_IDX.append(smarts_to_idx[r["smarts"]])
                LAB.append(float(r["label"]))
                SPLIT.append(r["split"])

        if (si + 1) % 500 == 0:
            print(f"[{si + 1}/{len(by_seed)}] examples {len(H)} "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    return (torch.stack(H), torch.tensor(CAND, dtype=torch.long),
            torch.tensor(S_IDX, dtype=torch.long),
            torch.tensor(LAB, dtype=torch.float32), SPLIT)


def encode_smarts_matrix(sv, smarts_list, device):
    enc = [sv.encode(s) for s in smarts_list]
    L = max(len(e) for e in enc)
    ids = torch.zeros(len(enc), L, dtype=torch.long)
    pad = torch.ones(len(enc), L, dtype=torch.bool)
    for i, e in enumerate(enc):
        ids[i, :len(e)] = torch.tensor(e)
        pad[i, :len(e)] = False
    return ids.to(device), pad.to(device)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_training(disc, ids, pad, tr, va, args, device, sv, smarts_list):
    h_tr, c_tr, s_tr, y_tr = tr
    h_va, c_va, s_va, y_va = va
    opt = torch.optim.AdamW(disc.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,val_auc,val_acc\n")

    best, bad = -1.0, 0
    for ep in range(args.epochs):
        disc.train()
        perm = torch.randperm(len(h_tr))
        tot, nb = 0.0, 0
        for b0 in range(0, len(perm), args.batch_size):
            b = perm[b0:b0 + args.batch_size]
            h_b = h_tr[b].to(device).float()
            c_b = c_tr[b].to(device)
            s_b = s_tr[b].to(device)
            y_b = y_tr[b].to(device)
            yv = y_b * (1 - args.label_smoothing) + args.label_smoothing / 2

            uniq, inverse = torch.unique(s_b, return_inverse=True)
            s_u = disc.smarts_vec(ids[uniq], pad[uniq])
            s_b = s_u[inverse]
            logits = disc(h_b, s_b)
            gold = logits.gather(1, c_b[:, None]).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(gold, yv)

            opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt.step()
            tot += loss.item()
            nb += 1

        disc.eval()
        scores, labels = [], []
        with torch.no_grad():
            for b0 in range(0, len(h_va), args.batch_size):
                b = slice(b0, b0 + args.batch_size)
                h_b = h_va[b].to(device).float()
                c_b = c_va[b].to(device)
                s_b = s_va[b].to(device)
                uniq, inverse = torch.unique(s_b, return_inverse=True)
                s_u = disc.smarts_vec(ids[uniq], pad[uniq])
                s_b = s_u[inverse]
                logits = disc(h_b, s_b)
                gold = logits.gather(1, c_b[:, None]).squeeze(1)
                scores.append(gold.cpu().numpy())
                labels.append(y_va[b].numpy())
        sc = np.concatenate(scores)
        lb = np.concatenate(labels)
        a = auc(sc, lb)
        acc = float(((sc > 0) == (lb == 1)).mean())

        print(f"ep {ep}: loss {tot / max(nb, 1):.4f} | val AUC {a:.4f} "
              f"acc {acc:.3f}", flush=True)
        with open(log_path, "a") as f:
            f.write(f"{ep},{tot / max(nb, 1):.5f},{a:.5f},{acc:.5f}\n")

        if a > best:
            best = a
            bad = 0
            torch.save({"disc": disc.state_dict(), "sv_itos": sv.itos,
                        "smarts": smarts_list},
                       os.path.join(args.out, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep}")
                break

    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zinc", default="../data/zinc.tab")
    ap.add_argument("--ckpt", default="../weights/patentchemist/best.ckpt")
    ap.add_argument("--vocab", default="../weights/patentchemist/vocab.json")
    ap.add_argument("--out", default="runs/zinc_fudge")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_scaffolds", type=int, default=5000)
    ap.add_argument("--pairs_per_scaffold", type=int, default=2)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--prefix_per_seq", type=int, default=2)
    ap.add_argument("--max_seq_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    print("loading ZINC ...")
    smis = load_zinc(args.zinc, args.limit)
    print(f"molecules: {len(smis)}")

    print("building Murcko scaffolds ...")
    groups = build_scaffold_groups(smis)
    print(f"scaffolds with >=2 molecules: {len(groups)}")

    keys = select_scaffolds(groups, args.max_scaffolds, rng)
    n_val = max(1, int(len(keys) * args.val_frac))
    val_keys = keys[:n_val]
    tr_keys = keys[n_val:]
    print(f"train scaffolds: {len(tr_keys)} | val scaffolds: {len(val_keys)}")

    print("building seed-target pairs ...")
    tr_recs = build_pairs(groups, tr_keys, "train", args.pairs_per_scaffold, rng)
    va_recs = build_pairs(groups, val_keys, "val", args.pairs_per_scaffold, rng)
    print(f"train records: {len(tr_recs)} | val records: {len(va_recs)}")

    smarts_list = sorted({r["smarts"] for r in tr_recs + va_recs})
    smarts_to_idx = {s: i for i, s in enumerate(smarts_list)}
    sv = SmartsVocab.from_smarts_list(smarts_list)
    print(f"SMARTS vocab: {len(sv)} | SMARTS queries: {len(smarts_list)}")

    print("loading model ...")
    model, tok = load_model(args.ckpt, args.vocab, args.device)
    cand_emb = model.emb.weight.detach().cpu()
    disc = FUDGEDiscriminator(len(sv), cand_emb).to(args.device)

    print("extracting hidden states ...")
    tr = extract_examples(model, tok, tr_recs, smarts_to_idx, args.device,
                          args.max_seq_len, args.prefix_per_seq, rng)
    va = extract_examples(model, tok, va_recs, smarts_to_idx, args.device,
                          args.max_seq_len, args.prefix_per_seq, rng)
    print(f"train examples: {len(tr[0])} | val examples: {len(va[0])}")

    print("training discriminator ...")
    ids, pad = encode_smarts_matrix(sv, smarts_list, args.device)
    best = run_training(disc, ids, pad, tr, va, args, args.device,
                        sv, smarts_list)

    meta = {
        "zinc": args.zinc,
        "ckpt": args.ckpt,
        "vocab": args.vocab,
        "out": args.out,
        "limit": args.limit,
        "max_scaffolds": args.max_scaffolds,
        "pairs_per_scaffold": args.pairs_per_scaffold,
        "val_frac": args.val_frac,
        "prefix_per_seq": args.prefix_per_seq,
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "grad_clip": args.grad_clip,
        "patience": args.patience,
        "seed": args.seed,
        "device": args.device,
        "n_train_scaffolds": len(tr_keys),
        "n_val_scaffolds": len(val_keys),
        "n_train_records": len(tr_recs),
        "n_val_records": len(va_recs),
        "n_train_examples": int(len(tr[0])),
        "n_val_examples": int(len(va[0])),
        "n_smarts": len(smarts_list),
        "smarts_vocab_size": len(sv),
        "best_val_auc": best,
    }
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"best val AUC {best:.4f} -> {args.out}/best.pt")


if __name__ == "__main__":
    main()
