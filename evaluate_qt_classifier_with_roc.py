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

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt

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
        # Working off the raw qtdb flat files so everything stays reproducible
        self.samples = []
        logging.info(f"Found {len(records)} records. QT cutoff = {threshold_ms} ms")

        for rec_name in records:
            rec_path = os.path.join(rec_dir, rec_name)
            try:
                rec = wfdb.rdrecord(rec_path)
            except Exception:
                continue

            signal = rec.p_signal[:, 0]
            cleaned = nk.ecg_clean(signal, sampling_rate=fs)
            rpeaks = np.array(
                nk.ecg_peaks(cleaned, sampling_rate=fs)[1]['ECG_R_Peaks'],
                dtype=int
            )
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
    def __init__(self, in_channels: int, seq_len: int,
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

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate QT classifier with ROC & threshold tuning"
    )
    parser.add_argument("--root-dir",    default="./wfdb_databases")
    parser.add_argument("--db-name",     default="qtdb")
    parser.add_argument("--model-path",  default="cnn_classifier.pt")
    parser.add_argument("--batch-size",  type=int,   default=32)
    parser.add_argument("--threshold-ms",type=float, default=450.0)
    parser.add_argument("--fs",          type=int,   default=250)
    parser.add_argument("--pre-seconds", type=float, default=0.2)
    parser.add_argument("--post-seconds",type=float, default=0.4)
    parser.add_argument("--val-split",   type=float, default=0.2)
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(message)s")
    logging.info("Starting evaluation with ROC & threshold tuning")

    if torch.cuda.is_available():
        device = torch.device("cuda");  logging.info("Using CUDA")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps");   logging.info("Using Apple MPS")
    else:
        device = torch.device("cpu");   logging.info("Using CPU")

    ds = QTBeatDataset(args.root_dir, args.db_name,
                       args.fs, args.pre_seconds,
                       args.post_seconds, args.threshold_ms)
    labels = np.array([lbl for _, lbl in ds.samples])
    sss = StratifiedShuffleSplit(n_splits=1,
                                 test_size=args.val_split,
                                 random_state=args.seed)
    _, val_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_ds = Subset(ds, val_idx)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    logging.info(f"Validation set size: {len(val_ds)} samples")

    seq_len = int((args.pre_seconds + args.post_seconds) * args.fs)
    # Keep the model instantiation consistent with the training script
    model = CNNClassifier(1, seq_len).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    all_labels = []
    all_probs  = []
    with torch.no_grad():
        for snippets, lbls in val_loader:
            snippets = snippets.to(device)
            logits = model(snippets)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(lbls.numpy().astype(int))

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    auc_val = roc_auc_score(all_labels, all_probs)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1], [0,1], linestyle='--')
    # Diagonal line is the random baseline so I can eyeball how far we are above chance
    plt.title(f'ROC Curve (AUC = {auc_val:.4f})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.grid(True)
    plt.savefig('roc_curve.png')
    logging.info(f"Saved ROC curve to roc_curve.png  |  AUC = {auc_val:.4f}")
    print(f"\nROC AUC = {auc_val:.4f}\n")

    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    print("Threshold | Precision |  Recall   |  F1-score")
    print("----------|-----------|-----------|----------")
    for thr in thresholds:
        preds = (all_probs > thr).astype(int)
        prec = precision_score(all_labels, preds, zero_division=0)
        rec  = recall_score(all_labels, preds)
        f1   = f1_score(all_labels, preds)
        print(f"   {thr:.1f}    |   {prec:6.4f}  |   {rec:6.4f}  |  {f1:6.4f}")

if __name__ == "__main__":
    main()

