#!/usr/bin/env python3
"""
Federated Learning Simulation with Transformer Head on Frozen CLIP ViT
- Single GPU sequential simulation (clients trained sequentially)
- Dataset split by class, no overlap between clients
- Only Transformer head is trained & federated
"""

import random
import multiprocessing
from collections import defaultdict
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
import clip
from tqdm import tqdm
import numpy as np  # <-- added

# ================== CONFIG ==================
DATA_PATH        = "../FedTPG/DATA/CWD30/data/"
MODEL_NAME       = "ViT-B/32"
BATCH_SIZE       = 256
EPOCHS_LOCAL     = 1       # local epochs per round
ROUNDS           = 500      # total federated rounds
LR               = 1e-3
WEIGHT_DECAY     = 1e-4
TEST_RATIO       = 0.1
SEED             = 42
NUM_WORKERS      = multiprocessing.cpu_count()
CACHE_FEATURES   = True
USE_FP16_ENC     = False
NUM_CLIENTS      = 5
CLIENT_FRACTION  = 0.7     # fraction of clients selected for FedAvg each round
TF_DIM           = 256
TF_HEADS         = 4
TF_LAYERS        = 2
TF_FF            = 1024
TF_DROPOUT       = 0.1
TF_CTX           = 7
# =============================================

torch.backends.cudnn.benchmark = True
random.seed(SEED)
torch.manual_seed(SEED)

class TransformerHead(nn.Module):
    def __init__(self, in_dim, num_classes, d_model=256, nhead=4,
                 num_layers=2, dim_feedforward=1024, dropout=0.1,
                 num_ctx_tokens=7):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.ctx = nn.Parameter(torch.randn(num_ctx_tokens, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, D = x.shape
        x = self.proj(x)
        x = self.dropout(x)
        cls_tok = self.cls.expand(B, -1).unsqueeze(1)
        gtok = x.unsqueeze(1)
        ctx  = self.ctx.unsqueeze(0).expand(B, -1, -1)
        tokens = torch.cat([cls_tok, gtok, ctx], dim=1)
        enc = self.encoder(tokens)
        cls_out = self.norm(enc[:, 0])
        return self.head(cls_out)

class ImageEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
    def forward(self, x):
        return self.clip.encode_image(x)

def accuracy(logits, y):
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()

def per_class_accuracy(logits, y, num_classes):
    preds = logits.argmax(dim=1)
    correct = torch.zeros(num_classes, dtype=torch.long, device=logits.device)
    total = torch.zeros(num_classes, dtype=torch.long, device=logits.device)
    for i in range(num_classes):
        mask = (y == i)
        total[i] = mask.sum()
        correct[i] = (preds[mask] == i).sum()
    acc = torch.where(total > 0, correct.float() / total.float(), torch.zeros_like(total, dtype=torch.float))
    return acc.cpu()

def stratified_class_split(ds, num_clients):
    """Split dataset by class → each client gets exclusive classes."""
    class_indices = defaultdict(list)
    for idx, label in enumerate(ds.targets):
        class_indices[label].append(idx)

    classes_per_client = len(class_indices) // num_clients
    client_indices = {cid: [] for cid in range(num_clients)}

    all_classes = sorted(class_indices.keys())
    for cid in range(num_clients):
        class_subset = all_classes[cid * classes_per_client : (cid+1) * classes_per_client]
        for c in class_subset:
            client_indices[cid].extend(class_indices[c])
    return client_indices

def extract_features(subset, encoder_module, device, use_fp16=False):
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
    feats, labels = [], []
    encoder_module.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            if device == "cuda" and use_fp16:
                with torch.cuda.amp.autocast():
                    f = encoder_module(x)
            else:
                f = encoder_module(x)
            f = F.normalize(f, dim=-1).float()
            feats.append(f.cpu())
            labels.append(y.cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)

def train_local(model, train_loader, device):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for feats, y in train_loader:
        feats = feats.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(feats)
        loss = criterion(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

def evaluate(model, loader, device, num_classes):
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(feats)
            all_logits.append(logits)
            all_y.append(y)
    logits = torch.cat(all_logits, dim=0)
    y = torch.cat(all_y, dim=0)
    return accuracy(logits, y), per_class_accuracy(logits, y, num_classes)

def fedavg(state_dicts, weights):
    new_state = copy.deepcopy(state_dicts[0])
    for key in new_state.keys():
        new_state[key] = sum(state_dicts[i][key] * weights[i] for i in range(len(state_dicts))) / sum(weights)
    return new_state

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    feat_dim = clip_model.visual.output_dim

    print("Scanning dataset...")
    full_ds = datasets.ImageFolder(DATA_PATH, transform=preprocess)
    num_classes = len(full_ds.classes)
    print(f"Found {len(full_ds)} images across {num_classes} classes.")

    # Split dataset into train/test
    all_idx = list(range(len(full_ds)))
    random.shuffle(all_idx)
    n_test = int(TEST_RATIO * len(full_ds))
    test_idx = all_idx[:n_test]
    train_idx = all_idx[n_test:]
    train_ds = Subset(full_ds, train_idx)
    test_ds = Subset(full_ds, test_idx)

    # Split train set by class → assign to clients
    client_indices = stratified_class_split(full_ds, NUM_CLIENTS)

    # Print federated setting
    print("\nFederated setting:")
    for cid in range(NUM_CLIENTS):
        assigned_classes = sorted(list(set([full_ds.targets[i] for i in client_indices[cid]])))
        class_names = [full_ds.classes[c] for c in assigned_classes]
        num_samples = len(client_indices[cid])
        print(f"Client {cid}: {assigned_classes} -> {class_names} ({num_samples} samples)")

    # Feature cache with DataParallel for multi-GPU
    if device == "cuda" and torch.cuda.device_count() > 1:
        encoder_dp = nn.DataParallel(ImageEncoder(clip_model)).to(device)
        clip_for_extract = encoder_dp
        print(f"\nUsing DataParallel with {torch.cuda.device_count()} GPUs for feature extraction")
    else:
        clip_for_extract = ImageEncoder(clip_model).to(device)
        print(f"\nUsing single device {device} for feature extraction")

    if CACHE_FEATURES:
        # Extract for test set
        print("Extracting test set features...")
        test_X, test_y = extract_features(test_ds, clip_for_extract, device, USE_FP16_ENC)
        test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=BATCH_SIZE, shuffle=False)
        # Extract for each client
        client_loaders = {}
        for cid, idxs in client_indices.items():
            print(f"Extracting features for client {cid}...")
            subset = Subset(full_ds, idxs)
            feats, labels = extract_features(subset, clip_for_extract, device, USE_FP16_ENC)
            client_loaders[cid] = DataLoader(TensorDataset(feats, labels), batch_size=BATCH_SIZE, shuffle=True)
    else:
        raise NotImplementedError("For simplicity, only CACHE_FEATURES=True is implemented")

    # Init global model
    global_model = TransformerHead(feat_dim, num_classes,
                                   d_model=TF_DIM, nhead=TF_HEADS,
                                   num_layers=TF_LAYERS, dim_feedforward=TF_FF,
                                   dropout=TF_DROPOUT, num_ctx_tokens=TF_CTX).to(device)

    # Init client models
    client_models = {cid: copy.deepcopy(global_model) for cid in range(NUM_CLIENTS)}

    best_acc = 0.0
    best_round = None
    best_state = None
    best_cls_acc = {}
    acc_history = []  # <-- added

    for rnd in range(1, ROUNDS+1):
        print(f"\n--- Round {rnd}/{ROUNDS} ---")

        # 1. Local training for all clients
        for cid in range(NUM_CLIENTS):
            train_local(client_models[cid], client_loaders[cid], device)

        # 2. Select subset for FedAvg
        num_selected = max(1, int(NUM_CLIENTS * CLIENT_FRACTION))
        selected_clients = random.sample(range(NUM_CLIENTS), num_selected)
        print(f"Selected clients this round: {selected_clients}")

        # 3. Aggregate from selected clients
        state_dicts = [client_models[cid].state_dict() for cid in selected_clients]
        weights = [len(client_loaders[cid].dataset) for cid in selected_clients]
        new_global_state = fedavg(state_dicts, weights)

        # 4. Update global model
        global_model.load_state_dict(new_global_state)

        # 5. Send updated weights back to selected clients
        for cid in selected_clients:
            client_models[cid].load_state_dict(new_global_state)

        # 6. Evaluate global model
        acc, cls_acc = evaluate(global_model, test_loader, device, num_classes)  # <-- capture cls_acc
        print(f"Global model accuracy after round {rnd}: {acc*100:.2f}%")

        acc_history.append(acc)  # <-- track per-episode accuracy

        # Track best model
        if acc > best_acc:
            best_acc = acc
            best_round = rnd
            best_state = copy.deepcopy(global_model.state_dict())
            best_cls_acc = {full_ds.classes[i]: cls_acc[i].item()*100 for i in range(num_classes)}
            torch.save({
                "state_dict": best_state,
                "round": best_round,
                "best_acc": best_acc,
                "best_cls_acc": best_cls_acc
            }, "server_best_conventional.pt")
            print(f"New best global model at round {rnd} with acc {acc*100:.2f}%")

    # save accuracy history as .npy  <-- added
    np.save("global_acc_history_conventional.npy", np.array(acc_history, dtype=np.float32))

    print("\n=== Training complete ===")
    print(f"Best global accuracy: {best_acc*100:.2f}% at round {best_round}")
    print("Per-class accuracy for best model:")
    for cname, acc in best_cls_acc.items():
        print(f"  {cname:30s}: {acc:5.2f}%")

if __name__ == "__main__":
    main()
