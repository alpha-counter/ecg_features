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
    Dataset of ECG beat windows with corresponding QT interval labels.
    Each sample is a fixed-length snippet around the R-peak and its QT interval (ms).
    """
    def __init__(self, root_dir, db_name='qtdb', fs=250, pre_seconds=0.2, post_seconds=0.4):
        self.fs = fs
        self.pre = int(pre_seconds * fs)
        self.post = int(post_seconds * fs)
        self.records = list_qt_records(root_dir)
        self.db_dir = os.path.join(root_dir, db_name)
        self.samples = []
        logger.info(f"Found {len(self.records)} records in {db_name}.")

        for rec_name in self.records:
            rec_path = os.path.join(self.db_dir, rec_name)
            rec = wfdb.rdrecord(rec_path)
            signal = rec.p_signal[:, 0]
            # Leaning on NeuroKit's default cleaner so I don't reinvent filtering here
            cleaned = nk.ecg_clean(signal, sampling_rate=fs)
            signals, rpeaks_info = nk.ecg_peaks(cleaned, sampling_rate=fs)
            rpeaks = np.array(rpeaks_info.get('ECG_R_Peaks', []), dtype=int)

            _, waves = nk.ecg_delineate(cleaned, rpeaks, sampling_rate=fs, method='dwt')
            q_on = np.array(waves.get('ECG_R_Onsets', []))
            t_off = np.array(waves.get('ECG_T_Offsets', []))
            n = min(len(q_on), len(t_off), len(rpeaks))
            count = 0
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
                self.samples.append((snippet, float(qt_ms)))
                count += 1
            logger.info(f"Record {rec_name}: {count} samples added.")

        logger.info(f"Total samples in dataset: {len(self.samples)}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        snippet, qt = self.samples[idx]
        snippet = torch.from_numpy(snippet).unsqueeze(0)
        qt = torch.tensor(qt, dtype=torch.float32)
        return snippet, qt

class CNNRegressor(nn.Module):
    """1D CNN for QT interval regression from ECG snippets."""
    def __init__(self, input_length):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x).squeeze(1)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for batch_idx, (snippets, labels) in enumerate(loader, start=1):
        snippets, labels = snippets.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(snippets)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * snippets.size(0)
        if batch_idx % 10 == 0:
            logger.info(f"Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.4f}")
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss

if __name__ == '__main__':
    ROOT_DIR = os.path.expanduser('./wfdb_databases')
    BATCH_SIZE, EPOCHS, LR = 32, 100, 1e-3
    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        logger.info("Using CUDA device.")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        DEVICE = torch.device('mps')
        logger.info("Using Apple MPS device.")
    else:
        DEVICE = torch.device('cpu')
        logger.info("Using CPU device.")

    logger.info("Initializing dataset...")
    dataset = QTBeatDataset(ROOT_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    sample_length = int((0.2 + 0.4) * dataset.fs)
    # Reuse the regression backbone so I can compare weights with the classifier later
    model = CNNRegressor(sample_length).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    loss_history = []
    logger.info("Starting training...")
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, loader, optimizer, criterion, DEVICE)
        loss_history.append(loss)
        logger.info(f"Epoch {epoch}/{EPOCHS} completed - Avg Loss: {loss:.4f}")

    plt.figure()
    plt.plot(range(1, EPOCHS + 1), loss_history, marker='o')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.grid(True)
    plt.savefig('training_loss.png')
    logger.info("Training loss plot saved as training_loss.png")

    torch.save(model.state_dict(), 'qt_regressor.pt')
    logger.info("Training complete. Model saved as qt_regressor.pt")
