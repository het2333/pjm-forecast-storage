"""Direct multi-horizon PyTorch models on the common day-ahead window."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .windows import CALENDAR_NAMES, HORIZON


CALENDAR_SIZE = len(CALENDAR_NAMES)
FUTURE_SIZE = CALENDAR_SIZE + 2


class LoadLSTM(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.encoder = nn.LSTM(2, width, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(width + FUTURE_SIZE, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, history, future):
        encoded, _ = self.encoder(history)
        context = encoded[:, -1:, :].expand(-1, future.size(1), -1)
        return self.readout(torch.cat((context, future), dim=-1)).squeeze(-1)


class LoadPatchTST(nn.Module):
    """PatchTST-style encoder with nonoverlapping 12-hour load patches."""

    def __init__(self, width=32):
        super().__init__()
        self.positions = nn.Parameter(torch.zeros(1, 14, width))
        self.patch_projection = nn.Linear(24, width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.window_readout = nn.Sequential(nn.LayerNorm(width * 14), nn.Linear(width * 14, width))
        self.readout = nn.Sequential(nn.Linear(width + FUTURE_SIZE, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, history, future):
        patches = history.reshape(history.size(0), 14, 24)
        encoded = self.encoder(self.patch_projection(patches) + self.positions)
        context = self.window_readout(encoded.flatten(1))[:, None, :].expand(-1, future.size(1), -1)
        return self.readout(torch.cat((context, future), dim=-1)).squeeze(-1)


class VariableSelection(nn.Module):
    def __init__(self, variables, width):
        super().__init__()
        self.weighting = nn.Linear(variables, variables)
        self.value_weight = nn.Parameter(torch.randn(variables, width) * 0.1)
        self.value_bias = nn.Parameter(torch.zeros(variables, width))

    def forward(self, values):
        weights = self.weighting(values).softmax(dim=-1)
        embeddings = values.unsqueeze(-1) * self.value_weight + self.value_bias
        return (weights.unsqueeze(-1) * torch.tanh(embeddings)).sum(dim=-2)


class LoadTFT(nn.Module):
    """Compact TFT-style variable selection, recurrence, gating and temporal attention."""

    def __init__(self, width=32):
        super().__init__()
        self.history_selection = VariableSelection(2, width)
        self.future_selection = VariableSelection(FUTURE_SIZE, width)
        self.encoder = nn.LSTM(width, width, batch_first=True)
        self.decoder = nn.LSTM(width, width, batch_first=True)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, history, future):
        encoded, state = self.encoder(self.history_selection(history))
        known = self.future_selection(future)
        decoded, _ = self.decoder(known, state)
        stacked = torch.cat((encoded[:, -24:], decoded), dim=1)
        n_past = stacked.size(1) - decoded.size(1)
        causal = torch.ones(decoded.size(1), stacked.size(1), dtype=torch.bool, device=decoded.device)
        causal = causal.triu(diagonal=n_past + 1)
        context, _ = self.attention(decoded, stacked, stacked, attn_mask=causal, need_weights=False)
        output = self.norm(known + decoded + torch.sigmoid(self.gate(decoded)) * context)
        return self.readout(output).squeeze(-1)


NETWORKS = {"lstm": LoadLSTM, "patchtst": LoadPatchTST, "tft": LoadTFT}


@dataclass(frozen=True)
class Scale:
    mean: float
    std: float


def _input_tensors(windows, scale):
    history = np.stack(((windows.history - scale.mean) / scale.std, windows.missing), axis=-1)
    references = np.stack((windows.seasonal(48), windows.seasonal(168)), axis=-1)
    future = np.concatenate((windows.calendar, (references - scale.mean) / scale.std), axis=-1)
    return torch.from_numpy(history.astype(np.float32)), torch.from_numpy(future.astype(np.float32))


@torch.inference_mode()
def predict_neural(model, windows, scale):
    model.eval()
    inputs = _input_tensors(windows, scale)
    outputs = [model(*batch).numpy() for batch in DataLoader(TensorDataset(*inputs), batch_size=128)]
    return np.maximum(np.concatenate(outputs) * scale.std + scale.mean, 0)


def train_neural(name, train, validation, epochs, seed, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    scale = Scale(float(train.targets.mean()), float(train.targets.std()))
    model = NETWORKS[name]()
    history, future = _input_tensors(train, scale)
    labels = torch.tensor((train.targets - scale.mean) / scale.std, dtype=torch.float32)
    batches = DataLoader(TensorDataset(history, future, labels), batch_size=64, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0003)
    loss = nn.L1Loss()
    best_loss = np.inf
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    history_rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        for lagged, known, truth in batches:
            optimizer.zero_grad(set_to_none=True)
            loss(model(lagged, known), truth).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        val_mae = float(np.abs(validation.targets - predict_neural(model, validation, scale)).mean())
        history_rows.append({"epoch": epoch, "validation_mae_mw": val_mae})
        if val_mae < best_loss:
            best_loss, best_epoch = val_mae, epoch
            best_state = deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  {name} epoch {epoch} — validation MAE {val_mae:,.0f} MW", flush=True)

    model.load_state_dict(best_state)
    return model, scale, {"selected_epoch": best_epoch, "learning_curve": history_rows}


def cpu_worker():
    """Keep PyTorch's OpenMP workers in a process separate from tree backends."""
    import json
    from pathlib import Path
    import sys
    import time

    import pandas as pd

    from .data import write_json
    from .windows import build_windows, daily_origins, tuning_origins

    phase, snapshot, directory = sys.argv[1:]
    run = Path(directory)
    cfg = json.loads((run / "experiment_config.json").read_text())
    raw = pd.read_parquet(snapshot)["load_mw"]
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    if phase == "validation":
        training = build_windows(raw, daily_origins("train"))
        evaluation = build_windows(raw, daily_origins("validation"))
        tune = build_windows(raw, tuning_origins())
        curves, timings = {}, {}
    elif phase == "test":
        evaluation = build_windows(raw, daily_origins("test"))
    else:
        raise ValueError(f"Unknown CPU worker phase {phase}")

    forecasts = {}
    for name in cfg["neural_models"]:
        destination = run / "models" / f"{name}.pt"
        if phase == "validation":
            print(f"Training {name} on CPU", flush=True)
            started = time.perf_counter()
            model, scale, curves[name] = train_neural(name, training, tune, cfg["neural_epochs"],
                                                      cfg["seed"], cfg["threads"])
            timings[name] = time.perf_counter() - started
            torch.save({"state_dict": model.state_dict(), "mean": scale.mean, "std": scale.std}, destination)
        else:
            checkpoint = torch.load(destination, map_location="cpu", weights_only=True)
            model = NETWORKS[name]()
            model.load_state_dict(checkpoint["state_dict"])
            scale = Scale(checkpoint["mean"], checkpoint["std"])
        forecasts[name] = predict_neural(model, evaluation, scale)
    np.savez_compressed(run / f"neural_{phase}.npz", **forecasts)
    if phase == "validation":
        write_json(run / "neural_training.json", {"curves": curves, "timings": timings})


if __name__ == "__main__":
    cpu_worker()
