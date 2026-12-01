import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path.cwd()
TRAIN_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "train" / "ok"
VAL_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "val" / "ok"
MODELS_DIR = PROJECT_ROOT / "models" / "autoencoder"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class SmartBlockAEDataset(Dataset):

    def __init__(self, image_dir: Path, augment: bool = False):
        self.paths = sorted(image_dir.glob("*.png"))
        if not self.paths:
            raise RuntimeError(f"No .png images found in {image_dir}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {self.paths[idx]}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if self.augment:
            fg_mask = np.any(np.abs(rgb - (128.0 / 255.0)) > 1e-3, axis=-1, keepdims=True)
            alpha = np.random.uniform(0.90, 1.10)
            beta = np.random.uniform(-0.04, 0.04)
            jittered = np.clip(rgb * alpha + beta, 0.0, 1.0)
            rgb = np.where(fg_mask, jittered, rgb)

            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])

        # HWC -> CHW
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
        return tensor


class ConvAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()
        # Encoder: 256 -> 128 -> 64 -> 32 -> 16
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Decoder: 16 -> 32 -> 64 -> 128 -> 256
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)


def edge_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_true = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_true = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_pred, dx_true) + F.l1_loss(dy_pred, dy_true)


def compute_anomaly_scores(recon: torch.Tensor, target: torch.Tensor, top_ratio: float = 0.05) -> torch.Tensor:
    pixel_err = torch.mean(torch.abs(recon - target), dim=1)  # (B, H, W)
    flat_err = pixel_err.view(pixel_err.size(0), -1)
    k = max(1, int(flat_err.size(1) * top_ratio))
    topk_vals, _ = torch.topk(flat_err, k=k, dim=1)
    return torch.mean(topk_vals, dim=1)


def train(epochs: int = 80, batch_size: int = 16, lr: float = 1e-3) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Convolutional Autoencoder on device: {device}")

    train_ds = SmartBlockAEDataset(TRAIN_DIR, augment=True)
    val_ds = SmartBlockAEDataset(VAL_DIR, augment=False)
    print(f"Dataset loaded -> Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_weights_path = MODELS_DIR / "autoencoder_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = F.l1_loss(recon, batch) + 0.5 * edge_gradient_loss(recon, batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)

        train_loss /= len(train_ds)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                loss = F.l1_loss(recon, batch) + 0.5 * edge_gradient_loss(recon, batch)
                val_loss += loss.item() * batch.size(0)

        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_weights_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    # Calibrate anomaly threshold on validation set using the best checkpoint
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    model.eval()

    val_scores: list[float] = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            recon = model(batch)
            scores = compute_anomaly_scores(recon, batch, top_ratio=0.05)
            val_scores.extend(scores.cpu().tolist())

    mean_score = float(np.mean(val_scores))
    std_score = float(np.std(val_scores))
    threshold = mean_score + 3.0 * std_score

    meta = {
        "mean_val_score": round(mean_score, 6),
        "std_val_score": round(std_score, 6),
        "threshold": round(threshold, 6),
        "top_ratio": 0.05,
        "input_size": 256,
    }
    meta_path = MODELS_DIR / "threshold.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nTraining complete!")
    print(f"Best weights saved to: {best_weights_path}")
    print(f"Validation score stats -> mean: {mean_score:.5f}, std: {std_score:.5f}")
    print(f"Calibrated anomaly threshold (mean + 3*std): {threshold:.5f} -> saved to {meta_path}")


if __name__ == "__main__":
    train(epochs=80, batch_size=16, lr=1e-3)
