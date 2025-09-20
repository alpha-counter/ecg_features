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
from sklearn.metrics import confusion_matrix, classification_report

class QTBeatDataset(Dataset):
    def __init__(self, root_dir, db_name, fs, pre_s, post_s, threshold_ms):
        self.fs = fs
        self.pre = int(pre_s * fs)
        self.post = int(post_s * fs)
        self.threshold_ms = threshold_ms

        rec_dir = os.path.join(root_dir, db_name)
        records = [f[:-4] for f in os.listdir(rec_dir) if f.endswith('.dat')]
        # Keep everything self-contained so inference runs anywhere I copy the wfdb dump
        self.samples = []
        logging.info(f"Found {len(records)} records in {db_name}. QT cutoff = {threshold_ms}ms")

        for rec_name in records:
            path = os.path.join(rec_dir, rec_name)
            try:
                rec = wfdb.rdrecord(path)
            except Exception:
                continue

            signal = rec.p_signal[:,0]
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

def main():
    p = argparse.ArgumentParser(description="Inference for QT prolongation classifier")
    p.add_argument("--root-dir",   default="./wfdb_databases")
    p.add_argument("--db-name",    default="qtdb")
    p.add_argument("--model-path", default="cnn_classifier.pt")
    p.add_argument("--fs",         type=int,   default=250)
    p.add_argument("--pre-s",      type=float, default=0.2)
    p.add_argument("--post-s",     type=float, default=0.4)
    p.add_argument("--qt-cutoff",  type=float, default=450.0,
                   help="ms threshold for binary label generation")
    p.add_argument("--val-split",  type=float, default=0.2)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--batch-size", type=int,   default=32)
    p.add_argument("--threshold",  type=float, default=0.3,
                   help="Sigmoid cutoff for ‘prolonged QT’ prediction")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(message)s")
    logging.info("Running inference")

    if torch.cuda.is_available():
        device = torch.device("cuda");  logging.info("Using CUDA")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps");   logging.info("Using Apple MPS")
    else:
        device = torch.device("cpu");   logging.info("Using CPU")

    ds = QTBeatDataset(
        root_dir    = args.root_dir,
        db_name     = args.db_name,
        fs          = args.fs,
        pre_s       = args.pre_s,
        post_s      = args.post_s,
        threshold_ms= args.qt_cutoff
    )
    labels = np.array([lbl for _, lbl in ds.samples])
    sss = StratifiedShuffleSplit(n_splits=1,
                                 test_size=args.val_split,
                                 random_state=args.seed)
    _, val_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_ds = Subset(ds, val_idx)
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    logging.info(f"Validation set: {len(val_ds)} samples")

    seq_len = int((args.pre_s + args.post_s) * args.fs)
    # Rebuild the classifier on the fly so the state dict drops straight in
    model = CNNClassifier(in_channels=1, seq_len=seq_len).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    all_labels = []
    all_probs  = []
    with torch.no_grad():
        for snippets, lbls in loader:
            snippets = snippets.to(device)
            logits   = model(snippets)
            probs    = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(lbls.numpy().astype(int))

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    preds      = (all_probs > args.threshold).astype(int)

    cm = confusion_matrix(all_labels, preds, labels=[0,1])
    cr = classification_report(
        all_labels, preds,
        labels=[0,1],
        target_names=["Normal QT","Prolonged QT"],
        digits=4,
        zero_division=0
    )

    print(f"\nUsing sigmoid cutoff = {args.threshold:.2f}\n")
    print("=== Confusion Matrix ===")
    print(cm)
    print("\n=== Classification Report ===")
    print(cr)

if __name__ == "__main__":
    main()

