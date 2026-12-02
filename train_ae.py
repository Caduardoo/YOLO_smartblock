import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

PROJECT_ROOT = Path.cwd()
TRAIN_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "train" / "ok"
VAL_OK_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "val" / "ok"
VAL_DEFECT_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "val" / "defect"
MODELS_DIR = PROJECT_ROOT / "models" / "autoencoder"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
            fg_mask = np.any(np.abs(rgb - (128.0 / 255.0)) > 2e-3, axis=-1, keepdims=True)
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-0.06, 0.06)
            jittered = np.clip(rgb * alpha + beta, 0.0, 1.0)
            rgb = np.where(fg_mask, jittered, rgb)

            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])

        return torch.from_numpy(rgb.transpose(2, 0, 1)).float()


class ResNetFeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1  # (B, 64, 64, 64) for 256x256 input
        self.layer2 = backbone.layer2  # (B, 128, 32, 32) for 256x256 input

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        x_norm = (x_rgb - self.mean) / self.std
        h = self.stem(x_norm)
        f1 = self.layer1(h)
        f2 = self.layer2(f1)
        f1_down = F.avg_pool2d(f1, kernel_size=2, stride=2)  # (B, 64, 32, 32)
        return torch.cat([f1_down, f2], dim=1)  # (B, 192, 32, 32)


class FeatureAutoencoder(nn.Module):

    def __init__(self, in_channels: int = 192):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=1),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(96, 48, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(48),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(48, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32x32
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(96, in_channels, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(feat))


def compute_feature_error_map(
    pred_feat: torch.Tensor, target_feat: torch.Tensor
) -> torch.Tensor:
    cos_err = 1.0 - F.cosine_similarity(pred_feat, target_feat, dim=1)  # (B, 32, 32)
    l2_err = torch.mean((pred_feat - target_feat) ** 2, dim=1)  # (B, 32, 32)
    return cos_err + 0.25 * l2_err


def compute_anomaly_scores(
    pred_feat: torch.Tensor,
    target_feat: torch.Tensor,
    input_rgb: torch.Tensor,
    top_ratio: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    err_32 = compute_feature_error_map(pred_feat, target_feat)  # (B, 32, 32)
    err_256 = F.interpolate(
        err_32.unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False
    ).squeeze(1)

    bg_val = 128.0 / 255.0
    fg = (torch.max(torch.abs(input_rgb - bg_val), dim=1).values > 0.015).float().unsqueeze(1)
    eroded_fg = -F.max_pool2d(-fg, kernel_size=11, stride=1, padding=5).squeeze(1)

    masked_err = err_256 * eroded_fg
    batch_scores = []
    for b in range(masked_err.size(0)):
        valid = masked_err[b][eroded_fg[b] > 0.5]
        if valid.numel() == 0:
            valid = masked_err[b].flatten()
        k = max(1, int(valid.numel() * top_ratio))
        topk_vals, _ = torch.topk(valid, k=k)
        batch_scores.append(torch.mean(topk_vals))

    return torch.stack(batch_scores), masked_err


def evaluate_folder(
    extractor: nn.Module,
    ae: nn.Module,
    folder: Path,
    device: torch.device,
    top_ratio: float,
) -> list[float]:
    ds = SmartBlockAEDataset(folder, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    scores: list[float] = []
    ae.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            feat = extractor(batch)
            recon_feat = ae(feat)
            s, _ = compute_anomaly_scores(recon_feat, feat, batch, top_ratio=top_ratio)
            scores.extend(s.cpu().tolist())
    return scores


def train(epochs: int = 80, batch_size: int = 16, lr: float = 1e-3, top_ratio: float = 0.04) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ResNet18 Feature Autoencoder on device: {device}")

    train_ds = SmartBlockAEDataset(TRAIN_DIR, augment=True)
    val_ds = SmartBlockAEDataset(VAL_OK_DIR, augment=False)
    print(f"Dataset loaded -> Train OK: {len(train_ds)} | Val OK: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    extractor = ResNetFeatureExtractor().to(device).eval()
    ae = FeatureAutoencoder(in_channels=192).to(device)
    optimizer = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_weights_path = MODELS_DIR / "autoencoder_best.pt"

    for epoch in range(1, epochs + 1):
        ae.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            feat = extractor(batch)
            recon_feat = ae(feat)
            loss = torch.mean(compute_feature_error_map(recon_feat, feat))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)

        train_loss /= len(train_ds)
        scheduler.step()

        ae.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                feat = extractor(batch)
                recon_feat = ae(feat)
                loss = torch.mean(compute_feature_error_map(recon_feat, feat))
                val_loss += loss.item() * batch.size(0)

        val_loss /= len(val_ds)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ae.state_dict(), best_weights_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    ae.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    val_ok_scores = evaluate_folder(extractor, ae, VAL_OK_DIR, device, top_ratio=top_ratio)

    p95 = float(np.percentile(val_ok_scores, 95))
    p98 = float(np.percentile(val_ok_scores, 98))
    threshold = p98

    print("\n--- Validation OK Score Distribution ---")
    print(
        f"Mean: {np.mean(val_ok_scores):.5f} | P95: {p95:.5f} | "
        f"P98: {p98:.5f} | Max: {np.max(val_ok_scores):.5f}"
    )

    if VAL_DEFECT_DIR.exists() and list(VAL_DEFECT_DIR.glob("*.png")):
        val_def_scores = evaluate_folder(extractor, ae, VAL_DEFECT_DIR, device, top_ratio=top_ratio)
        min_def = float(np.min(val_def_scores))
        print("--- Validation DEFECT Score Distribution ---")
        print(
            f"Min: {min_def:.5f} | Mean: {np.mean(val_def_scores):.5f} | "
            f"Max: {np.max(val_def_scores):.5f}"
        )
        if min_def > p95:
            threshold = 0.5 * (p95 + min_def)

    meta = {
        "mean_val_score": round(float(np.mean(val_ok_scores)), 6),
        "p95_val_score": round(p95, 6),
        "p98_val_score": round(p98, 6),
        "threshold": round(threshold, 6),
        "top_ratio": top_ratio,
        "input_size": 256,
    }
    meta_path = MODELS_DIR / "threshold.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved Feature Autoencoder weights and threshold ({threshold:.5f}) to {MODELS_DIR}")


if __name__ == "__main__":
    train(epochs=80, batch_size=16, lr=1e-3, top_ratio=0.04)
