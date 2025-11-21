#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Federated Learning with frozen CLIP-ViT + Transformer classifier
Data share + Feature Replay + (Late-joining client with new classes)

What this script does:
- Start FL with all clients EXCEPT NEW_CLIENT_ID (simulate "new client joins later").
- Initial model head covers ONLY classes present in the active clients (union of their classes).
- Train as usual with small public set + replay.
- At ADD_NEW_CLIENT_AT_ROUND:
  (1) Expand the head for the late client's classes and initialize new rows from few-shot prototypes.
  (2) Head-only server tune with KD on old classes (public) + few-shot new classes.
  (3) Row-gated FedAvg for the new head rows for a few rounds.
- Prints per-client local accuracy (pre-agg) on ONLY that client's assigned classes.

You can keep your existing dataset layout. Just adjust DATA_PATH if needed.
"""

import os, math, random, multiprocessing, copy
from collections import defaultdict
from itertools import cycle
from typing import List, Dict, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
from tqdm import tqdm
import clip
import numpy as np

# ================== BASIC CONFIG ==================
DATA_PATH        = "../FedTPG/DATA/CWD30/data/"
MODEL_NAME       = "ViT-B/32"
BATCH_SIZE       = 256

# Federated loop
EPOCHS_LOCAL     = 1
ROUNDS           = 1000
CLIENT_FRACTION  = 0.8
NUM_CLIENTS      = 5

# Optim & regularization
LR               = 1e-3
WEIGHT_DECAY     = 1e-4
LABEL_SMOOTH     = 0.05

# Split & reproducibility
TEST_RATIO       = 0.1
SEED             = 42
NUM_WORKERS      = multiprocessing.cpu_count()
CACHE_FEATURES   = True
USE_FP16_ENC     = False

# Transformer head
TF_DIM           = 256
TF_HEADS         = 4
TF_LAYERS        = 2
TF_FF            = 1024
TF_DROPOUT       = 0.1
TF_CTX           = 7

# Public shared data
PUBLIC_SHARE         = 0.01
PUBLIC_WARMUP_EPOCHS = 0
PUBLIC_FT_EVERY      = 0
PUBLIC_FT_STEPS      = 200

# Feature Replay
REPLAY_FRAC          = 0.50    # loss mixing weight
REPLAY_PER_CLASS     = 64      # buffer size per class

# -------- Late-joining client with new classes --------
NEW_CLIENT_ID                = 4           # which client to hold out initially
ADD_NEW_CLIENT_AT_ROUND      = 500         # round to add this client
ROW_GATE_NEW_ROWS_FOR_ROUNDS = 10          # gate duration (rounds) after addition
HEAD_TUNE_STEPS              = 300         # head-only steps after head expansion
KD_LAMBDA                    = 0.5         # KD strength on old classes during head tune
KD_T                         = 2.0         # KD temperature
FEWSHOT_PER_CLASS_NEW        = 32          # few-shot count for prototype + tune
# ======================================================

torch.backends.cudnn.benchmark = True
random.seed(SEED); torch.manual_seed(SEED)

# -------------------- Models --------------------
class TransformerHead(nn.Module):
    """
    Token-augmented Transformer head over CLIP image embeddings.
    Final classifier is Linear named 'head'.
    """
    def __init__(self, in_dim, num_classes, d_model=256, nhead=4,
                 num_layers=2, dim_feedforward=1024, dropout=0.1,
                 num_ctx_tokens=7):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.ctx = nn.Parameter(torch.randn(num_ctx_tokens, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.head(self._penultimate(x))

    def _penultimate(self, x):
        B, _ = x.shape
        z = self.dropout(self.proj(x))
        cls_tok = self.cls.expand(B, -1).unsqueeze(1)
        gtok = z.unsqueeze(1)
        ctx  = self.ctx.unsqueeze(0).expand(B, -1, -1)
        tokens = torch.cat([cls_tok, gtok, ctx], dim=1)
        enc = self.encoder(tokens)
        return self.norm(enc[:, 0])  # [B, d_model]

class ImageEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
    def forward(self, x): return self.clip.encode_image(x)

# -------------------- Helpers --------------------
def accuracy(logits, y):
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()

def per_class_accuracy(logits, y, num_classes):
    preds = logits.argmax(dim=1)
    correct = torch.zeros(num_classes, dtype=torch.long, device=logits.device)
    total   = torch.zeros(num_classes, dtype=torch.long, device=logits.device)
    for i in range(num_classes):
        m = (y == i)
        total[i]   = m.sum()
        correct[i] = (preds[m] == i).sum()
    return torch.where(total > 0, correct.float()/total.float(), torch.zeros_like(total, dtype=torch.float)).cpu()

def stratified_split_indices(targets, test_ratio=0.1, seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx, y in enumerate(targets): by_class[int(y)].append(idx)
    train_idx, test_idx = [], []
    for _, idxs in by_class.items():
        rng.shuffle(idxs)
        n_test = max(1, int(round(test_ratio * len(idxs))))
        test_idx.extend(idxs[:n_test]); train_idx.extend(idxs[n_test:])
    return sorted(train_idx), sorted(test_idx)

def stratified_class_split(ds, num_clients):
    """
    Assign disjoint groups of classes to each client (non-IID by label).
    """
    by_class = defaultdict(list)
    for idx, y in enumerate(ds.targets): by_class[y].append(idx)
    classes = sorted(by_class.keys())
    k = max(1, len(classes)//num_clients)
    client_indices = {cid: [] for cid in range(num_clients)}
    for cid in range(num_clients):
        subset = classes[cid*k:(cid+1)*k]
        for c in subset: client_indices[cid].extend(by_class[c])
    return client_indices

def choose_public_by_class(train_idx, targets, share=0.05, seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx in train_idx: by_class[int(targets[idx])].append(idx)
    public_idx, remaining_idx = [], []
    for _, idxs in by_class.items():
        rng.shuffle(idxs); k = max(1, int(math.ceil(share*len(idxs))))
        public_idx.extend(idxs[:k]); remaining_idx.extend(idxs[k:])
    return sorted(public_idx), sorted(remaining_idx)

@torch.no_grad()
def extract_features(subset, encoder_module, device, use_fp16=False, desc="Extract"):
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
    feats, labels = [], []; encoder_module.eval()
    for x, y in tqdm(loader, desc=desc, ncols=80):
        x = x.to(device, non_blocking=True)
        if device == "cuda" and use_fp16:
            with torch.cuda.amp.autocast():
                f = encoder_module(x)
        else:
            f = encoder_module(x)
        feats.append(torch.nn.functional.normalize(f, dim=-1).float().cpu())
        labels.append(torch.tensor(y))
    return torch.cat(feats, 0), torch.cat(labels, 0)

def evaluate(model, loader, device, num_classes):
    model.eval(); all_logits, all_y = [], []
    with torch.no_grad():
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            all_logits.append(model(feats)); all_y.append(y)
    logits = torch.cat(all_logits, 0); y = torch.cat(all_y, 0)
    return accuracy(logits, y), per_class_accuracy(logits, y, num_classes)

def fedavg(state_dicts, weights):
    new_state = copy.deepcopy(state_dicts[0]); total = float(sum(weights))
    for k in new_state.keys():
        acc = state_dicts[0][k]*(weights[0]/total)
        for i in range(1, len(state_dicts)): acc += state_dicts[i][k]*(weights[i]/total)
        new_state[k] = acc
    return new_state

# ---------- Label space mapping ----------
def build_label_space_and_maps(class_ids_sorted: List[int]):
    """class_ids_sorted: list of original dataset class IDs to include, sorted."""
    label_space = list(class_ids_sorted)
    old2new = {old:i for i, old in enumerate(label_space)}
    new2old = label_space[:]  # index i -> original class id
    return label_space, old2new, new2old

def map_and_filter(X: torch.Tensor, y: torch.Tensor, old2new: Dict[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    mask = torch.tensor([int(t.item()) in old2new for t in y], dtype=torch.bool)
    if not mask.any():
        return X[:0], y[:0]
    y_old = y[mask].tolist()
    y_new = torch.tensor([old2new[int(t)] for t in y_old], dtype=torch.long)
    return X[mask], y_new

def subset_by_classes(X: torch.Tensor, y: torch.Tensor, class_ids: Set[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    mask = torch.tensor([int(t.item()) in class_ids for t in y], dtype=torch.bool)
    return X[mask], y[mask]

# ---------- Replay helpers ----------
def _select_balanced_indices(y: torch.Tensor, classes: List[int], per_class: int) -> torch.Tensor:
    idxs = []
    for c in classes:
        cand = (y == c).nonzero(as_tuple=True)[0]
        if cand.numel() == 0:
            continue
        k = min(per_class, cand.numel())
        perm = torch.randperm(cand.numel())[:k]
        idxs.append(cand[perm])
    if len(idxs) == 0:
        return torch.zeros(0, dtype=torch.long)
    return torch.cat(idxs, dim=0)

def build_client_replay_loader_mapped(public_X, public_y, old2new, client_label_set_old, batch_size, per_class):
    # prefer client's missing classes (in current label space)
    curr_classes_all = set(old2new.keys())
    missing_old = sorted(list(curr_classes_all - set(client_label_set_old)))
    classes_to_use_old = missing_old if len(missing_old)>0 else sorted(list(curr_classes_all))
    # filter public to current label space first
    Xf, yf_old = map_and_filter(public_X, public_y, {k:k for k in old2new.keys()})
    # select balanced by original-IDs indices; then map labels
    idx = _select_balanced_indices(yf_old, classes_to_use_old, per_class)
    if idx.numel() == 0: return None
    Xr, yr_old = Xf[idx], yf_old[idx]
    _, yr = map_and_filter(Xr, yr_old, old2new)
    return DataLoader(TensorDataset(Xr, yr), batch_size=batch_size, shuffle=True)

# ---------- Local training ----------
def make_ce(smoothing):
    return nn.CrossEntropyLoss(label_smoothing=float(smoothing)) if smoothing>0 else nn.CrossEntropyLoss()

def train_local(model, loader, device, ce_loss,
                replay_loader: Optional[DataLoader] = None, replay_frac: float = 0.0):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    riter = cycle(replay_loader) if (replay_loader is not None and replay_frac > 0.0) else None
    for _ in range(EPOCHS_LOCAL):
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            logits = model(feats)
            loss_local = ce_loss(logits, y)
            if riter is not None:
                rfeats, ry = next(riter)
                rfeats = rfeats.to(device, non_blocking=True); ry = ry.to(device, non_blocking=True)
                rlogits = model(rfeats)
                loss_replay = ce_loss(rlogits, ry)
                loss = (1.0 - replay_frac) * loss_local + (replay_frac) * loss_replay
            else:
                loss = loss_local
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

# ---------- New-class core ----------
def select_few_shot_per_class(Xc: torch.Tensor, yc_old: torch.Tensor, classes_old: List[int], k_per: int) -> Tuple[torch.Tensor, torch.Tensor]:
    sel_idx = []
    for c in classes_old:
        cand = (yc_old == c).nonzero(as_tuple=True)[0]
        if cand.numel() == 0: continue
        m = min(k_per, cand.numel())
        perm = torch.randperm(cand.numel())[:m]
        sel_idx.append(cand[perm])
    if len(sel_idx)==0:
        return Xc[:0], yc_old[:0]
    idx = torch.cat(sel_idx, dim=0)
    return Xc[idx], yc_old[idx]

def expand_head_with_prototypes(model: TransformerHead,
                                feats_new_clip: torch.Tensor,  # CLIP image features
                                labels_new_local: torch.Tensor,  # 0..K-1 corresponds to order(new_classes_old)
                                device: str,
                                C_old: int) -> List[int]:
    """
    Expand model.head from C_old -> C_old+K. Initialize new rows from penultimate prototypes.
    Returns the list of new row indices [C_old, ..., C_old+K-1].
    """
    model.eval()
    with torch.no_grad():
        Z = model._penultimate(feats_new_clip.to(device))  # [N, d_model]
        Z = F.normalize(Z, dim=1)
        K = int(labels_new_local.max().item()) + 1
        d = Z.size(1)

        W_old = model.head.weight.data.to(device)  # [C_old, d]
        B_old = model.head.bias.data.to(device)    # [C_old]
        head = nn.Linear(d, C_old + K, bias=True).to(device)
        head.weight.data[:C_old] = W_old
        head.bias.data[:C_old]   = B_old

        for t in range(K):
            m = (labels_new_local == t)
            proto = F.normalize(Z[m].mean(0), dim=0) if m.any() else torch.randn(d, device=device)*0.02
            head.weight.data[C_old + t] = proto
            head.bias.data[C_old + t]   = 0.0

        model.head = head
        return list(range(C_old, C_old+K))

def head_only_tune_with_kd(model: TransformerHead,
                           teacher: TransformerHead,
                           loader_old_public: DataLoader,
                           loader_new: DataLoader,
                           device: str,
                           C_old: int,
                           steps: int,
                           kd_lambda: float,
                           T: float):
    """Train only model.head on (public old + few-shot new) with KD to protect old classes."""
    params = model.head.parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    ce = make_ce(LABEL_SMOOTH)
    it_old = cycle(loader_old_public)
    it_new = cycle(loader_new)
    model.train(); teacher.eval()
    done = 0
    while done < steps:
        feats, y = (next(it_old) if (done % 2 == 0) else next(it_new))
        feats, y = feats.to(device), y.to(device)
        logits = model(feats)
        loss_ce = ce(logits, y)

        # KD on old classes
        with torch.no_grad():
            t_logits = teacher(feats)
        log_p_s = F.log_softmax(logits[:, :C_old] / T, dim=1)
        p_t     = F.softmax(t_logits[:, :C_old] / T, dim=1)
        loss_kd = F.kl_div(log_p_s, p_t, reduction='batchmean') * (T*T)

        loss = loss_ce + kd_lambda * loss_kd
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        done += 1

# ---------- Row-gated FedAvg ----------
def fedavg_with_row_gating(state_dicts: List[Dict[str, torch.Tensor]],
                           weights: List[int],
                           selected_clients: List[int],
                           client_label_sets_mapped: Dict[int, Set[int]],
                           head_rows_new: Set[int]) -> Dict[str, torch.Tensor]:
    """Gate 'head' rows in head_rows_new: aggregate only from clients that own that row."""
    new_state = fedavg(state_dicts, weights)  # start from normal FedAvg
    if 'head.weight' not in new_state: return new_state

    W = new_state['head.weight']; b = new_state['head.bias']
    C = W.size(0)
    for j in head_rows_new:
        if j < 0 or j >= C: continue
        valid = []
        wsum = 0.0
        for i, cid in enumerate(selected_clients):
            if j in client_label_sets_mapped.get(cid, set()):
                valid.append(i); wsum += weights[i]
        if len(valid) == 0:  # leave as FedAvg result
            continue
        w_row = torch.zeros_like(W[j]); b_row = torch.zeros_like(b[j])
        for i in valid:
            w_row += state_dicts[i]['head.weight'][j] * (weights[i] / wsum)
            b_row += state_dicts[i]['head.bias'][j]   * (weights[i] / wsum)
        new_state['head.weight'][j] = w_row
        new_state['head.bias'][j]   = b_row
    return new_state

# ---------- Public-only training ----------
def public_train_steps(model, public_loader, device, steps=None, epochs=None, ce_loss=None):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train(); ce_loss = ce_loss or make_ce(LABEL_SMOOTH)
    if epochs is not None:
        for _ in range(epochs):
            for feats, y in public_loader:
                feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                loss = ce_loss(model(feats), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    else:
        done = 0
        while done < (steps or 0):
            for feats, y in public_loader:
                feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                loss = ce_loss(model(feats), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                done += 1
                if done >= steps: break

# -------------------- Main --------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
    clip_model.eval();
    for p in clip_model.parameters(): p.requires_grad = False
    feat_dim = clip_model.visual.output_dim

    print("Scanning dataset...")
    full_ds = datasets.ImageFolder(DATA_PATH, transform=preprocess)
    all_class_names = full_ds.classes
    print(f"Found {len(full_ds)} images across {len(all_class_names)} classes.")

    # Stratified split
    train_idx, test_idx = stratified_split_indices(full_ds.targets, TEST_RATIO, SEED)
    train_ds, test_ds = Subset(full_ds, train_idx), Subset(full_ds, test_idx)

    # Public pool from TRAIN (we'll split later into old vs new-class parts)
    public_idx, private_train_idx = choose_public_by_class(train_idx, full_ds.targets, share=PUBLIC_SHARE, seed=SEED)
    public_ds, private_train_ds = Subset(full_ds, public_idx), Subset(full_ds, private_train_idx)
    print(f"Public pool size: {len(public_idx)}  |  Private train size: {len(private_train_idx)}")

    # Client partitions (label-disjoint)
    client_indices_full = stratified_class_split(full_ds, NUM_CLIENTS)
    client_label_sets_oldids: Dict[int, Set[int]] = {}
    for cid in range(NUM_CLIENTS):
        assigned = sorted(list(set([full_ds.targets[i] for i in client_indices_full[cid]])))
        client_label_sets_oldids[cid] = set(assigned)
    # Active clients initially:
    active_clients = [cid for cid in range(NUM_CLIENTS) if cid != NEW_CLIENT_ID]

    # Build initial label space from ACTIVE clients
    initial_classes_old = sorted(list(set().union(*[client_label_sets_oldids[c] for c in active_clients])))
    label_space, old2new, new2old = build_label_space_and_maps(initial_classes_old)
    num_classes = len(label_space)
    print(f"Initial label space size: {num_classes} classes")

    # Feature extractor (cached features)
    if device == "cuda" and torch.cuda.device_count() > 1:
        clip_for_extract = nn.DataParallel(ImageEncoder(clip_model)).to(device)
        print(f"Using DataParallel with {torch.cuda.device_count()} GPUs for feature extraction")
    else:
        clip_for_extract = ImageEncoder(clip_model).to(device)
        print(f"Using single device {device} for feature extraction")

    if not CACHE_FEATURES: raise NotImplementedError("Only CACHE_FEATURES=True is implemented")

    # Extract features for TEST and PUBLIC and PRIVATE
    print("Extracting TEST features...")
    test_X_all, test_y_all = extract_features(test_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (test)")
    # Build CURRENT global test loader (only current label space, labels remapped)
    test_X_curr, test_y_curr = map_and_filter(test_X_all, test_y_all, old2new)
    test_loader_global = DataLoader(TensorDataset(test_X_curr, test_y_curr), batch_size=BATCH_SIZE, shuffle=False)

    # Per-client TEST loaders (only client's classes ∩ label_space)
    def build_client_test_loaders(old2new_map):
        loaders = {}
        for cid in range(NUM_CLIENTS):
            allowed_old = client_label_sets_oldids[cid].intersection(set(old2new_map.keys()))
            if not allowed_old:
                loaders[cid] = None
                continue
            mask = torch.tensor([int(t.item()) in allowed_old for t in test_y_all], dtype=torch.bool)
            if not mask.any():
                loaders[cid] = None
                continue
            Xc, yc_old = test_X_all[mask], test_y_all[mask]
            Xc, yc = map_and_filter(Xc, yc_old, old2new_map)
            loaders[cid] = DataLoader(TensorDataset(Xc, yc), batch_size=BATCH_SIZE, shuffle=False)
        return loaders

    client_test_loaders = build_client_test_loaders(old2new)

    print("Extracting PUBLIC features...")
    public_X_all, public_y_all = extract_features(public_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (public)")
    # Split PUBLIC into old-class vs new-client classes (will reveal later)
    new_client_classes_old = client_label_sets_oldids[NEW_CLIENT_ID]
    mask_pub_new = torch.tensor([int(t.item()) in new_client_classes_old for t in public_y_all], dtype=torch.bool)
    public_X_new, public_y_new = public_X_all[mask_pub_new], public_y_all[mask_pub_new]
    public_X_old, public_y_old = public_X_all[~mask_pub_new], public_y_all[~mask_pub_new]

    # PRIVATE per-client loaders (features) — build for all clients now; NEW_CLIENT_ID kept empty until join
    client_loaders: Dict[int, DataLoader] = {}
    print("Extracting PRIVATE features per client...")
    private_train_set = set(private_train_idx)
    for cid, idxs in client_indices_full.items():
        cidxs = [i for i in idxs if i in private_train_set]
        subset = Subset(full_ds, cidxs)
        feats, labels_old = extract_features(subset, clip_for_extract, device, USE_FP16_ENC, desc=f"Extract (client {cid})")

        if cid == NEW_CLIENT_ID:
            # Minimal fix: keep held-out client inactive with an EMPTY, non-shuffled loader (avoids num_samples=0 crash).
            client_loaders[cid] = DataLoader(TensorDataset(feats[:0], labels_old[:0]), batch_size=1, shuffle=False)
        else:
            # Active clients: map to current label space and build normal loader
            X_mapped, y_mapped = map_and_filter(feats, labels_old, old2new)
            client_loaders[cid] = DataLoader(TensorDataset(X_mapped, y_mapped), batch_size=BATCH_SIZE, shuffle=True)

    # Build per-client REPLAY loaders from PUBLIC-OLD (only initial label space)
    def build_all_replay_loaders(old2new_map):
        replays = {}
        for cid in range(NUM_CLIENTS):
            r = build_client_replay_loader_mapped(public_X_old, public_y_old, old2new_map,
                                                  client_label_sets_oldids[cid], BATCH_SIZE, REPLAY_PER_CLASS)
            replays[cid] = r
        return replays
    client_replay_loaders = build_all_replay_loaders(old2new)

    # Init models
    global_model = TransformerHead(feat_dim, num_classes, d_model=TF_DIM, nhead=TF_HEADS,
                                   num_layers=TF_LAYERS, dim_feedforward=TF_FF,
                                   dropout=TF_DROPOUT, num_ctx_tokens=TF_CTX).to(device)
    client_models = {cid: copy.deepcopy(global_model) for cid in range(NUM_CLIENTS)}

    # Warm-start on public OLD (only initial classes)
    print(f"\nWarm-starting global model on public (initial classes) for {PUBLIC_WARMUP_EPOCHS} epochs...")
    pub_X_init, pub_y_init = map_and_filter(public_X_old, public_y_old, old2new)
    public_loader_init = DataLoader(TensorDataset(pub_X_init, pub_y_init), batch_size=BATCH_SIZE, shuffle=True)
    #public_train_steps(global_model, public_loader_init, device, epochs=PUBLIC_WARMUP_EPOCHS, ce_loss=make_ce(LABEL_SMOOTH))
    ws = global_model.state_dict()
    for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ws)

    # Runtime state for new-client injection
    injected = False
    head_rows_new: Set[int] = set()
    gate_until_round = -1

    best_acc, best_round, best_state, best_cls_acc = 0.0, None, None, None
    ce_client = make_ce(LABEL_SMOOTH)
    acc_history = []
    for rnd in range(1, ROUNDS+1):
        print(f"\n--- Round {rnd}/{ROUNDS} ---")

        # ==== Add the NEW CLIENT (with new classes) at configured round ====
        if (not injected) and (rnd == ADD_NEW_CLIENT_AT_ROUND):
            print(f"[NewClient] Adding client {NEW_CLIENT_ID} at round {rnd}...")
            # Identify new classes (original IDs) that were not in initial label space
            existing_old_ids = set(old2new.keys())
            truly_new_old_ids = sorted(list(new_client_classes_old - existing_old_ids))
            if len(truly_new_old_ids) == 0:
                print("[NewClient] Note: selected client has no 'new' classes, adding participation only.")
            # Few-shot from the held-out client's PRIVATE features for its classes
            Xc_all, yc_old_all = client_loaders[NEW_CLIENT_ID].dataset.tensors  # empty placeholder; we re-extract below
            pass  # kept to minimize diffs (actual injection happens after eval section)

        # 1) Local training on ACTIVE clients (exclude NEW_CLIENT_ID until injected)
        for cid in range(NUM_CLIENTS):
            is_active = (cid in active_clients) or injected  # after injection, all are active
            if not is_active: continue
            if len(client_loaders[cid].dataset) > 0:
                train_local(client_models[cid],
                            client_loaders[cid],
                            device,
                            ce_loss=ce_client,
                            replay_loader=client_replay_loaders.get(cid),
                            replay_frac=REPLAY_FRAC)

        # 2) Pre-aggregation local accuracies on only each client's classes
        print("Client test accuracies (pre-aggregation):")
        for cid in range(NUM_CLIENTS):
            is_active = (cid in active_clients) or injected
            if not is_active:
                print(f"  Client {cid}: (inactive)")
                continue
            loader_c = client_test_loaders.get(cid)
            if loader_c is None:
                print(f"  Client {cid}: N/A (no test data for its classes)")
                continue
            acc_c, _ = evaluate(client_models[cid], loader_c, device, num_classes)
            print(f"  Client {cid}: {acc_c*100:.2f}%")

        # 3) Select subset to upload
        available = [c for c in range(NUM_CLIENTS) if ((c in active_clients) or injected) and (len(client_loaders[c].dataset)>0)]
        num_selected = max(1, int(len(available)*CLIENT_FRACTION))
        selected_clients = random.sample(available, num_selected)
        print(f"Selected clients this round: {selected_clients}")

        # 4) FedAvg; if injected and within gate window, row-gate new rows
        sdicts = [client_models[cid].state_dict() for cid in selected_clients]
        weights = [len(client_loaders[cid].dataset) for cid in selected_clients]

        if injected and (rnd <= gate_until_round) and (len(head_rows_new) > 0):
            # Build mapped label sets per client (current label space)
            client_label_sets_mapped = {}
            for cid in selected_clients:
                mapped = set([old2new[x] for x in client_label_sets_oldids[cid] if x in old2new])
                client_label_sets_mapped[cid] = mapped
            new_global_state = fedavg_with_row_gating(sdicts, weights, selected_clients, client_label_sets_mapped, head_rows_new)
        else:
            new_global_state = fedavg(sdicts, weights)

        global_model.load_state_dict(new_global_state)

        # 5) Broadcast
        for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(new_global_state)

        # 6) Periodic public fine-tune (on current label space) + broadcast
        if PUBLIC_FT_EVERY>0 and (rnd % PUBLIC_FT_EVERY == 0):
            print(f"Public fine-tune for ~{PUBLIC_FT_STEPS} steps...")
            # Build "current" public loader (old-only before injection; merged after)
            if not injected:
                pub_Xc, pub_yc = map_and_filter(public_X_old, public_y_old, old2new)
            else:
                # after injection, allow both old and new public
                pub_X_all_curr = torch.cat([public_X_old, public_X_new], dim=0)
                pub_y_all_curr = torch.cat([public_y_old, public_y_new], dim=0)
                pub_Xc, pub_yc = map_and_filter(pub_X_all_curr, pub_y_all_curr, old2new)
            public_loader_curr = DataLoader(TensorDataset(pub_Xc, pub_yc), batch_size=BATCH_SIZE, shuffle=True)
            #public_train_steps(global_model, public_loader_curr, device, steps=PUBLIC_FT_STEPS, ce_loss=make_ce(LABEL_SMOOTH))
            ngs = global_model.state_dict()
            for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ngs)

        # 7) Evaluate global on CURRENT label space
        acc, cls_acc = evaluate(global_model, test_loader_global, device, num_classes)
        print(f"Global model accuracy after round {rnd}: {acc*100:.2f}%")
        acc_history.append(acc)
        # Save best
        if acc > best_acc:
            best_acc, best_round = acc, rnd
            # Convert per-class acc to class names (current label space → original → names)
            best_cls_acc = {}
            for i in range(num_classes):
                orig_id = new2old[i]
                cname = all_class_names[orig_id]
                best_cls_acc[cname] = cls_acc[i].item()*100
            best_state = copy.deepcopy(global_model.state_dict())
            torch.save({"state_dict": best_state, "round": best_round,
                        "best_acc": best_acc, "best_cls_acc": best_cls_acc,
                        "label_space": new2old}, "server_best_new_client.pt")
            print(f"New best global model at round {rnd} with acc {acc*100:.2f}%")

        # ====== Inject NEW CLIENT logic (actual work happens here, post-eval) ======
        if (not injected) and (rnd == ADD_NEW_CLIENT_AT_ROUND):
            # Re-extract the held-out client's raw features for accurate mapping
            subset_newc = Subset(full_ds, [i for i in client_indices_full[NEW_CLIENT_ID] if i in private_train_idx])
            feats_newc, labels_newc_old = extract_features(subset_newc, clip_for_extract, device, USE_FP16_ENC, desc=f"Extract (client {NEW_CLIENT_ID} raw)")
            # Determine truly new class IDs (old space)
            existing_old_ids = set(old2new.keys())
            truly_new_old_ids = sorted(list(new_client_classes_old - existing_old_ids))
            # Few-shot (CLIP features) from the new client for those classes
            X_few_old, y_few_old = select_few_shot_per_class(feats_newc, labels_newc_old, truly_new_old_ids, FEWSHOT_PER_CLASS_NEW)
            # Build "local" labels 0..K-1 for expand function (order = truly_new_old_ids)
            if len(truly_new_old_ids) > 0 and X_few_old.shape[0] > 0:
                old2local = {old:i for i, old in enumerate(truly_new_old_ids)}
                y_few_local = torch.tensor([old2local[int(t.item())] for t in y_few_old], dtype=torch.long)
                # (1) Expand head with prototypes
                C_old = num_classes
                new_rows = expand_head_with_prototypes(global_model, X_few_old, y_few_local, device, C_old)
                head_rows_new = set(new_rows)
                # Update label space mapping: append new classes at the end
                label_space = label_space + truly_new_old_ids
                old2new = {old:i for i, old in enumerate(label_space)}
                new2old = label_space[:]
                num_classes = len(label_space)
                # Rebuild test loader on new label space
                test_X_curr, test_y_curr = map_and_filter(test_X_all, test_y_all, old2new)
                test_loader_global = DataLoader(TensorDataset(test_X_curr, test_y_curr), batch_size=BATCH_SIZE, shuffle=False)
                # Head-only server tune with KD
                # Build public-old loader (mapped to OLD portion in new mapping)
                pub_Xc, pub_yc = map_and_filter(public_X_old, public_y_old, old2new)
                public_loader_oldpart = DataLoader(TensorDataset(pub_Xc, pub_yc), batch_size=BATCH_SIZE, shuffle=True)
                # Build few-shot loader but in NEW mapping (append offset)
                X_few_map, y_few_map = map_and_filter(X_few_old, y_few_old, old2new)
                few_loader = DataLoader(TensorDataset(X_few_map, y_few_map), batch_size=BATCH_SIZE, shuffle=True)

                teacher = copy.deepcopy(global_model).to(device).eval()  # teacher BEFORE tune (already expanded)
                # Important: C_old = length before expansion
                print(f"[NewClient] Head-only server tune with KD for {HEAD_TUNE_STEPS} steps...")
                head_only_tune_with_kd(global_model, teacher, public_loader_oldpart, few_loader, device,
                                       C_old=C_old, steps=HEAD_TUNE_STEPS, kd_lambda=KD_LAMBDA, T=KD_T)

                # Broadcast expanded+tuned model to all clients
                for cid in range(NUM_CLIENTS):
                    client_models[cid] = copy.deepcopy(global_model).to(device)

                # Activate the new client
                active_clients.append(NEW_CLIENT_ID)
                # Rebuild that client's PRIVATE loader mapped to the NEW label space
                X_newc_map, y_newc_map = map_and_filter(feats_newc, labels_newc_old, old2new)
                client_loaders[NEW_CLIENT_ID] = DataLoader(TensorDataset(X_newc_map, y_newc_map), batch_size=BATCH_SIZE, shuffle=True)

                # Rebuild ALL clients' TEST loaders for the new mapping
                client_test_loaders = build_client_test_loaders(old2new)

                # After injection, update REPLAY loaders to include public NEW as well
                public_X_all_curr = torch.cat([public_X_old, public_X_new], dim=0)
                public_y_all_curr = torch.cat([public_y_old, public_y_new], dim=0)
                def build_all_replay_after_inject(old2new_map):
                    replays = {}
                    for cid in range(NUM_CLIENTS):
                        r = build_client_replay_loader_mapped(public_X_all_curr, public_y_all_curr, old2new_map,
                                                              client_label_sets_oldids[cid], BATCH_SIZE, REPLAY_PER_CLASS)
                        replays[cid] = r
                    return replays
                client_replay_loaders = build_all_replay_after_inject(old2new)

                # Row-gating window
                gate_until_round = rnd + ROW_GATE_NEW_ROWS_FOR_ROUNDS
                injected = True
                print(f"[NewClient] Expansion complete. Gating new rows {sorted(list(head_rows_new))} until round {gate_until_round}.")
            else:
                # No truly new classes; just activate client participation
                active_clients.append(NEW_CLIENT_ID)
                injected = True
                # (replay/test loaders remain valid)
                print("[NewClient] No new classes to add; client activated without head expansion.")

    np.save("global_acc_history_new_client.npy", np.array(acc_history, dtype=np.float32))
    # end rounds
    print("\n=== Training complete ===")
    print(f"Best global accuracy: {best_acc*100:.2f}% at round {best_round}")
    print("Per-class accuracy for best model:")
    for cname, av in best_cls_acc.items():
        print(f"  {cname:30s}: {av:5.2f}%")

if __name__ == "__main__":
    main()
