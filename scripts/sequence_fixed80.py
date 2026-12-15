"""Evaluate three sequence baselines at epoch 80; export aggregate metrics only."""
from __future__ import annotations

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import pandas as pd
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils import data as dm
from src.baselines_1d.train_1d_mobilenet_v3 import MobileNet1D
from src.baselines_1d.train_micro_bilstm import MicroBiLSTM
from src.baselines_1d.train_tsm_1d import TSM1DNet



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional nested test_predictions.csv for split verification")
    args = parser.parse_args()
    x, y, ids = dm.load_plr_table(str(args.data))
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    if args.reference:
        ref = pd.read_csv(args.reference)
        if not (np.array_equal(ids[test], ref.row_id) and np.array_equal(y[test], ref.y_true)):
            raise ValueError("Held-out records differ from the reference split")
    if not np.isfinite(x).all():
        raise ValueError("Expected finite, preprocessed sequences")
    x_train, x_test = x[dev], x[test]
    y_train, y_test = y[dev], y[test]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-8
    x_train = ((x_train - mean) / std)[:, None, :].astype(np.float32)
    x_test = ((x_test - mean) / std)[:, None, :].astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"train={len(y_train)} test={len(y_test)} device={device}", flush=True)
    print(torch.__version__,flush=True)
    for name, constructor, smoothing in [
        ("1D-MobileNet-V3", MobileNet1D, 0.05),
        ("TSM-1D", TSM1DNet, 0.0),
        ("Micro-BiLSTM", MicroBiLSTM, 0.05),
    ]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = constructor().to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=64, shuffle=True,
            generator=torch.Generator().manual_seed(42),
        )
        for epoch in range(80):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            if (epoch + 1) % 20 == 0:
                print(name, epoch + 1, flush=True)
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(torch.from_numpy(x_test).to(device)), dim=1)[:, 1]
            prob = prob.cpu().numpy()
        pred = (prob >= 0.5).astype(int)
        results.append(dict(model=name, auroc=roc_auc_score(y_test, prob),
                            accuracy=accuracy_score(y_test, pred), f1=f1_score(y_test, pred),
                            seed=42, epoch=80, torch_version=torch.__version__, device=str(device)))
        print(name, "AUROC", round(100 * roc_auc_score(y_test, prob), 2),
              "accuracy", round(100 * accuracy_score(y_test, pred), 2),
              "F1", round(100 * f1_score(y_test, pred), 2), flush=True)


    pd.DataFrame(results).to_csv(args.out / "fixed80_metrics.csv", index=False)


if __name__ == "__main__":
    main()
