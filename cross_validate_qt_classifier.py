#!/usr/bin/env python3
import os
import argparse
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

import wfdb
import neurokit2 as nk

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class QTBeatDataset(Dataset):
    def __init__(self,
                 root_dir,
                 db_name='qtdb',
                 fs=250,
                 pre_seconds=0.2,
                 post_seconds=0.4,
                 threshold_ms=450):
        self.fs = fs
        self.pre = int(pre_seconds * fs)
        self.post = int(post_seconds * fs)
        self.threshold_ms = threshold_ms

        rec_dir = os.path.join(root_dir, db_name)
        records = [f[:-4] for f in os.listdir(rec_dir) if f.endswith('.dat')]
        # Stash the snippets and labels in memory so the folds see identical data
        self.samples = []
        logging.info(f"Found {len(records)} records in {db_name}. QT cutoff = {threshold_ms} ms")

        for rec_name in records:
            path = os.path.join(rec_dir, rec_name)
            try:
                rec = wfdb.rdrecord(path)
            except Exception:
                continue

            signal = rec.p_signal[:, 0]
            # The first channel stays closest to the classic lead II morphology in this set
            cleaned = nk.ecg_clean(signal, sampling_rate=fs)
            peaks = nk.ecg_peaks(cleaned, sampling_rate=fs)[1]['ECG_R_Peaks']
            rpeaks = np.array(peaks, dtype=int)

            _, waves = nk.ecg_delineate(cleaned, rpeaks,
                                        sampling_rate=fs, method='dwt')
            q_on  = np.array(waves['ECG_R_Onsets'])
            t_off = np.array(waves['ECG_T_Offsets'])
            n = min(len(q_on), len(t_off), len(rpeaks))

            for i in range(n):
                q_idx, t_idx, r_idx = q_on[i], t_off[i], rpeaks[i]
                if np.isnan(q_idx) or np.isnan(t_idx):
                    continue
                q_idx, t_idx = int(q_idx), int(t_idx)
                start, end = r_idx - self.pre, r_idx + self.post
                if start < 0 or end > len(cleaned):
                    continue

                snippet = cleaned[start:end].astype(np.float32)
                qt_ms = (t_idx - q_idx) / fs * 1000
                label = 1 if qt_ms > threshold_ms else 0
                self.samples.append((snippet, label))

        logging.info(f"Total samples collected: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        snippet, label = self.samples[idx]
        x = torch.from_numpy(snippet).unsqueeze(0)
        y = torch.tensor(label, dtype=torch.float32)
        return x, y

class CNNClassifier(nn.Module):
    def __init__(self, in_channels, seq_len,
                 conv_channels=[16,32,64,128,256],
                 kernel_size=5, pool_size=2, dropout=0.5):
        super().__init__()
        layers = []
        prev = in_channels
        curr_len = seq_len
        for out_ch in conv_channels:
            layers += [
                nn.Conv1d(prev, out_ch, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout),
            ]
            prev = out_ch
            curr_len //= pool_size

        self.features   = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev * curr_len, 1)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x).squeeze(1)

def cross_validate(dataset,
                   model_cls,
                   model_kwargs,
                   n_splits=5,
                   batch_size=32,
                   lr=1e-3,
                   epochs=10,
                   threshold=0.3,
                   device=None,
                   seed=42):
    """
    Stratified k-fold CV on `dataset` using `model_cls(**model_kwargs)`.
    Prints per-fold and overall mean ± std of acc/prec/rec/f1 at given threshold.
    """
    labels = np.array([lbl for _, lbl in dataset.samples])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    device = device or (torch.device("cuda") if torch.cuda.is_available() else 
                        torch.device("mps")    if torch.backends.mps.is_available() else
                        torch.device("cpu"))

    metrics = {"acc":[], "prec":[], "rec":[], "f1":[]}

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), 1):
        train_ds = torch.utils.data.Subset(dataset, train_idx)
        val_ds   = torch.utils.data.Subset(dataset, val_idx)
        tr_loader= DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        vl_loader= DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

        model = model_cls(**model_kwargs).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        for _ in range(epochs):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in vl_loader:
                x = x.to(device)
                logits = model(x).cpu()
                probs  = torch.sigmoid(logits).numpy()
                ys.extend(y.numpy().astype(int))
                ps.extend(probs)

        ys = np.array(ys)
        preds = (np.array(ps) > threshold).astype(int)

        acc  = accuracy_score(ys, preds)
        prec = precision_score(ys, preds, zero_division=0)
        rec  = recall_score(ys, preds)
        f1   = f1_score(ys, preds)

        metrics["acc"].append(acc)
        metrics["prec"].append(prec)
        metrics["rec"].append(rec)
        metrics["f1"].append(f1)

        print(f"Fold {fold:>2d}: "
              f"Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")

    print("\nCross-Validation Results (mean ± std):")
    for key in ["acc","prec","rec","f1"]:
        vals = metrics[key]
        print(f" {key.upper():4s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

def main():
    p = argparse.ArgumentParser(description="Stratified k-Fold CV for QT classifier")
    p.add_argument("--root-dir",   default="./wfdb_databases")
    p.add_argument("--db-name",    default="qtdb")
    p.add_argument("--fs",         type=int,   default=250)
    p.add_argument("--pre-s",      type=float, default=0.2)
    p.add_argument("--post-s",     type=float, default=0.4)
    p.add_argument("--qt-cutoff",  type=float, default=450.0,
                   help="ms threshold for binary labels")
    p.add_argument("--folds",      type=int,   default=5,
                   help="Number of CV folds")
    p.add_argument("--batch-size", type=int,   default=32)
    p.add_argument("--epochs",     type=int,   default=10)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--threshold",  type=float, default=0.3,
                   help="Sigmoid cutoff for ‘prolonged QT’")
    p.add_argument("--seed",       type=int,   default=42)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(message)s")
    logging.info("Starting stratified k-Fold cross-validation")

    ds = QTBeatDataset(
        root_dir    = args.root_dir,
        db_name     = args.db_name,
        fs          = args.fs,
        pre_seconds = args.pre_s,
        post_seconds= args.post_s,
        threshold_ms= args.qt_cutoff
    )

    seq_len = int((args.pre_s + args.post_s) * args.fs)
    model_kwargs = {
        "in_channels": 1,
        "seq_len":     seq_len
    }

    cross_validate(dataset     = ds,
                   model_cls   = CNNClassifier,
                   model_kwargs= model_kwargs,
                   n_splits    = args.folds,
                   batch_size  = args.batch_size,
                   lr          = args.lr,
                   epochs      = args.epochs,
                   threshold   = args.threshold,
                   seed        = args.seed)

if __name__ == "__main__":
    main()

