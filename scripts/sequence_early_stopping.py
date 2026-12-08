"""Development-selected early-stopping sensitivity analysis, local data only.

The fixed held-out set is consulted only after a checkpoint has been selected
for each model. This additional experiment does not replace the historical
80-epoch results or reconstruct their original checkpoints.
"""
import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--max-epochs", type=int, default=240)
    p.add_argument("--min-delta", type=float, default=0.0001)
    args = p.parse_args()
    sys.path.insert(0, str(args.repository))
    from src.utils import data as data_module
    from src.utils.data import load_plr_table
    data_module.load_sequences_and_labels = data_module.load_plr_csv
    data_module.stratified_train_test = data_module.participant_split
    from src.baselines_1d.train_1d_mobilenet_v3 import MobileNet1D
    from src.baselines_1d.train_micro_bilstm import MicroBiLSTM
    from src.baselines_1d.train_tsm_1d import TSM1DNet

    x, y, row_ids = load_plr_table(str(args.data))
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    reference = pd.read_csv(args.reference / "test_predictions.csv")
    if not (np.array_equal(reference["row_id"], row_ids[test]) and
            np.array_equal(reference["y_true"], y[test])):
        raise ValueError("Data/split mismatch with archived held-out predictions")
    train, validation = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=42)
    if (len(train), len(validation), len(test)) != (680, 170, 213):
        raise ValueError("Unexpected partition sizes")
    mean = x[train].mean(axis=0, keepdims=True)
    std = x[train].std(axis=0, keepdims=True)
    std[std < 1e-8] = 1
    xs = ((x - mean) / std)[:, None, :].astype(np.float32)
    ys = y.astype(np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Train={len(train)}, validation={len(validation)}, test={len(test)}, device={device}", flush=True)
    epoch_rows, summary_rows = [], []
    for name, factory, smoothing in [("1D-MobileNet-V3", MobileNet1D, .05),
                                     ("TSM-1D", TSM1DNet, 0.),
                                     ("Micro-BiLSTM", MicroBiLSTM, .05)]:
        seed_all(42)
        model = factory().to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.from_numpy(xs[train]), torch.from_numpy(ys[train])),
                            batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42))
        val_loader = DataLoader(TensorDataset(torch.from_numpy(xs[validation]), torch.from_numpy(ys[validation])),
                                batch_size=64, shuffle=False)
        best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            model.eval()
            val_loss, val_n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_loss += float(criterion(model(xb), yb)) * len(yb)
                    val_n += len(yb)
            val_loss /= val_n
            epoch_rows.append({"model": name, "epoch": epoch, "validation_loss": val_loss})
            if val_loss < best_loss - args.min_delta:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if epoch == 1 or epoch % 20 == 0:
                print(f"{name}: epoch {epoch}, best {best_epoch}, validation loss {best_loss:.5f}", flush=True)
            if stale >= args.patience:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            probabilities = torch.softmax(model(torch.from_numpy(xs[test]).to(device)), dim=1)[:, 1].cpu().numpy()
        predicted = probabilities >= 0.5
        summary_rows.append({"model": name, "best_epoch": best_epoch, "epochs_run": epoch,
                             "validation_loss": best_loss,
                             "auroc": roc_auc_score(ys[test], probabilities),
                             "accuracy": accuracy_score(ys[test], predicted),
                             "precision": precision_score(ys[test], predicted, zero_division=0),
                             "sensitivity": recall_score(ys[test], predicted, zero_division=0),
                             "f1": f1_score(ys[test], predicted, zero_division=0)})
        print("Complete:", summary_rows[-1], flush=True)
    pd.DataFrame(epoch_rows).to_csv(args.out / "development_loss.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(args.out / "heldout_aggregate_metrics.csv", index=False)
    (args.out / "protocol.json").write_text(json.dumps({"seed": 42, "patience": args.patience,
        "min_delta": args.min_delta, "max_epochs": args.max_epochs, "train_n": len(train),
        "validation_n": len(validation), "heldout_n": len(test), "device": str(device),
        "selection": "minimum development-validation cross-entropy with early stopping",
        "note": "additional exploratory run, not the historical fixed-80-epoch experiment"},
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
