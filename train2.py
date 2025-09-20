import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import wfdb
import neurokit2 as nk
import matplotlib.pyplot as plt

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

from preprocess import list_qt_records

class QTBeatDataset(Dataset):
    """
    Dataset of ECG beat windows with binary QT prolongation labels.
    Labels: 0 if QT_ms <= threshold_ms, else 1.
    """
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
        self.records = list_qt_records(root_dir)
        self.db_dir = os.path.join(root_dir, db_name)
        self.samples = []

        logger.info(f"Using QT threshold = {self.threshold_ms} ms for binary labels")
        for rec_name in self.records:
            rec_path = os.path.join(self.db_dir, rec_name)
            rec = wfdb.rdrecord(rec_path)
            signal = rec.p_signal[:, 0]
            cleaned = nk.ecg_clean(signal, sampling_rate=fs)
            signals, rpeaks_info = nk.ecg_peaks(cleaned, sampling_rate=fs)
            rpeaks = np.array(rpeaks_info['ECG_R_Peaks'], dtype=int)

            _, waves = nk.ecg_delineate(cleaned, rpeaks,
                                        sampling_rate=fs, method='dwt')
            q_on = np.array(waves['ECG_R_Onsets'])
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
                label = 1 if qt_ms > self.threshold_ms else 0

                self.samples.append((snippet, label))

        logger.info(f"Total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        snippet, label = self.samples[idx]
        snippet = torch.from_numpy(snippet).unsqueeze(0)
        label   = torch.tensor(label, dtype=torch.float32)
        return snippet, label


class CNNClassifier(nn.Module):
    def __init__(self, in_channels: int, seq_len: int,
                 conv_channels=[16, 32, 64, 128, 256],
                 kernel_size=5, pool_size=2, dropout=0.5):
        super().__init__()
        layers = []
        prev_ch = in_channels
        curr_len = seq_len

        for out_ch in conv_channels:
            layers += [
                nn.Conv1d(prev_ch, out_ch, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout),
            ]
            prev_ch = out_ch
            curr_len //= pool_size

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_ch * curr_len, 1)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for batch_idx, (snips, labels) in enumerate(loader, 1):
        snips, labels = snips.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(snips).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * snips.size(0)
        preds = (torch.sigmoid(logits) > 0.5).float()
        running_corrects += (preds == labels).sum().item()
        total += snips.size(0)

        if batch_idx % 10 == 0:
            acc = running_corrects / total
            logger.info(f"[Train] Batch {batch_idx}/{len(loader)} – "
                        f"Loss: {loss.item():.4f}, Acc: {acc:.4f}")

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc

def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    with torch.no_grad():
        for snips, labels in loader:
            snips, labels = snips.to(device), labels.to(device)
            logits = model(snips).squeeze(1)
            loss = criterion(logits, labels)
            running_loss += loss.item() * snips.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            running_corrects += (preds == labels).sum().item()
            total += snips.size(0)

    return running_loss / total, running_corrects / total

if __name__ == '__main__':
    ROOT_DIR = os.path.expanduser('./wfdb_databases')
    BATCH_SIZE, EPOCHS, LR = 32, 100, 1e-3

    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        logger.info("Using CUDA.")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        DEVICE = torch.device('mps')
        logger.info("Using Apple MPS.")
    else:
        DEVICE = torch.device('cpu')
        logger.info("Using CPU.")

    logger.info("Loading dataset...")
    dataset = QTBeatDataset(ROOT_DIR)
    n_train = int(0.8 * len(dataset))
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, len(dataset)-n_train])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    sample_len = int((0.2 + 0.4) * dataset.fs)
    # Exact same topology as the cross-val script so the checkpoints stay interchangeable
    model = CNNClassifier(in_channels=1, seq_len=sample_len).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    logger.info("Starting training...")
    for epoch in range(1, EPOCHS+1):
        tl, ta = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        vl, va = eval_epoch(model, val_loader, criterion, DEVICE)
        history['train_loss'].append(tl)
        history['train_acc'].append(ta)
        history['val_loss'].append(vl)
        history['val_acc'].append(va)

        logger.info(f"Epoch {epoch}/{EPOCHS} – "
                    f"Train Loss: {tl:.4f}, Train Acc: {ta:.4f} | "
                    f"Val Loss: {vl:.4f}, Val Acc: {va:.4f}")

    epochs = range(1, EPOCHS+1)

    plt.figure()
    plt.plot(epochs, history['train_loss'], marker='o', label='Train Loss')
    plt.plot(epochs, history['val_loss'],   marker='o', label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch'); plt.ylabel('BCE Loss')
    plt.legend(); plt.grid(True)
    plt.savefig('loss_curve.png')
    logger.info("Saved loss_curve.png")

    plt.figure()
    plt.plot(epochs, history['train_acc'], marker='o', label='Train Acc')
    plt.plot(epochs, history['val_acc'],   marker='o', label='Val Acc')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy')
    plt.legend(); plt.grid(True)
    plt.savefig('acc_curve.png')
    logger.info("Saved acc_curve.png")

    torch.save(model.state_dict(), 'cnn_classifier.pt')
    logger.info("Model saved as cnn_classifier.pt")
