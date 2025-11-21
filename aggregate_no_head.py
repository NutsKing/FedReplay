#!/usr/bin/env python3
"""
Federated Learning on Frozen CLIP-ViT features with Transformer classifier.

This version implements OPTION (A): "Server keeps a GLOBAL classifier head".
- CLIP ViT is FROZEN (never trained).
- Clients train the Transformer classifier locally.
- On the server, we aggregate ONLY the Transformer parameters EXCEPT the final
  classification head (Linear layer named "head"). The global head is NOT aggregated.
- After each aggregation, the server retrains/finetunes ONLY the global head on
  a small public dataset that covers ALL classes, then broadcasts it to clients.

Also included:
- Local client test accuracy computed ONLY on that client's assigned classes.
- Public warm-start (head-only).
- Periodic public head fine-tuning to anchor the classifier to all classes.

You can adapt the dataset path and hyperparameters below.
"""

import os, math, random, multiprocessing, copy
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Iterable, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
from tqdm import tqdm

import clip

# ================== CONFIG ==================
DATA_PATH        = "../FedTPG/DATA/CWD30/data/"  # <-- change if needed
MODEL_NAME       = "ViT-B/32"
BATCH_SIZE       = 256

# Federated loop
EPOCHS_LOCAL     = 1
ROUNDS           = 500
CLIENT_FRACTION  = 0.7
NUM_CLIENTS      = 5

# Optim & regularization (client)
LR               = 1e-3
WEIGHT_DECAY     = 1e-4
LABEL_SMOOTH     = 0.05

# Server aggregation
SERVER_OPT       = "fedadam"   # "fedavg" | "fedavgm" | "fedadam"
SERVER_LR        = 1e-2        # server step size on aggregated delta (encoder-only)
BETA1            = 0.9         # FedAvgM/FedAdam momentum
BETA2            = 0.999       # FedAdam second-moment
EPS              = 1e-8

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
PUBLIC_WARMUP_EPOCHS = 10
PUBLIC_FT_EVERY      = 5
PUBLIC_FT_STEPS      = 200      # head-only steps after aggregation
# =============================================

torch.backends.cudnn.benchmark = True
random.seed(SEED); torch.manual_seed(SEED)

# -------------------- Models --------------------
class TransformerHead(nn.Module):
    """
    Simple token-augmented Transformer head over CLIP image embeddings.
    Final classifier is Linear named 'head' (we *do not* aggregate it).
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
        B, _ = x.shape
        x = self.dropout(self.proj(x))
        cls_tok = self.cls.expand(B, -1).unsqueeze(1)
        gtok = x.unsqueeze(1)
        ctx  = self.ctx.unsqueeze(0).expand(B, -1, -1)
        tokens = torch.cat([cls_tok, gtok, ctx], dim=1)
        enc = self.encoder(tokens)
        return self.head(self.norm(enc[:, 0]))

class ImageEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
    def forward(self, x):
        return self.clip.encode_image(x)

# -------------------- Utils --------------------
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
        feats.append(torch.nn.functional.normalize(f, dim=-1).float().cpu()); labels.append(torch.tensor(y))
    return torch.cat(feats, 0), torch.cat(labels, 0)

def evaluate(model, loader, device, num_classes):
    model.eval(); all_logits, all_y = [], []
    with torch.no_grad():
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            all_logits.append(model(feats)); all_y.append(y)
    logits = torch.cat(all_logits, 0); y = torch.cat(all_y, 0)
    return accuracy(logits, y), per_class_accuracy(logits, y, num_classes)

# -------------------- Training helpers --------------------
def make_ce(smoothing):
    return nn.CrossEntropyLoss(label_smoothing=float(smoothing)) if smoothing>0 else nn.CrossEntropyLoss()

def train_local(model, loader, device, ce_loss):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(EPOCHS_LOCAL):
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            logits = model(feats)
            loss = ce_loss(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

def public_train_steps(model, public_loader, device, steps=None, epochs=None, ce_loss=None, only_head=False):
    params = model.head.parameters() if only_head else model.parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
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

# -------------------- Param helpers --------------------
def param_names_list(model: nn.Module) -> List[str]:
    return [n for n, _ in model.named_parameters()]

def get_named_param_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.data.detach().clone() for n, p in model.named_parameters()}

def delta_named_params(from_sd: Dict[str, torch.Tensor], to_sd: Dict[str, torch.Tensor], names: List[str]) -> Dict[str, torch.Tensor]:
    # Δ = to - from for selected names
    return {n: to_sd[n] - from_sd[n] for n in names}

def flatten_by_names(named_tensors: Dict[str, torch.Tensor], names: List[str], device: str) -> torch.Tensor:
    return torch.cat([named_tensors[n].reshape(-1).float().to(device) for n in names]) if names else torch.zeros(1, device=device)

# -------------------- Main --------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
    clip_model.eval();
    for p in clip_model.parameters(): p.requires_grad = False
    feat_dim = clip_model.visual.output_dim

    print("Scanning dataset...")
    full_ds = datasets.ImageFolder(DATA_PATH, transform=preprocess)
    num_classes = len(full_ds.classes)
    print(f"Found {len(full_ds)} images across {num_classes} classes.")

    # Stratified split
    train_idx, test_idx = stratified_split_indices(full_ds.targets, TEST_RATIO, SEED)
    train_ds, test_ds = Subset(full_ds, train_idx), Subset(full_ds, test_idx)

    # Public pool from TRAIN
    public_idx, private_train_idx = choose_public_by_class(train_idx, full_ds.targets, share=PUBLIC_SHARE, seed=SEED)
    public_ds, private_train_ds = Subset(full_ds, public_idx), Subset(full_ds, private_train_idx)
    print(f"Public pool size: {len(public_idx)}  |  Private train size: {len(private_train_idx)}")

    # Client partitions (then intersect with private train)
    client_indices_full = stratified_class_split(full_ds, NUM_CLIENTS)
    print("\nFederated setting:")
    priv_set = set(private_train_idx)
    client_class_sets = {}  # store assigned classes per client
    for cid in range(NUM_CLIENTS):
        assigned = sorted(list(set([full_ds.targets[i] for i in client_indices_full[cid]])))
        names = [full_ds.classes[c] for c in assigned]
        cnt = sum(1 for i in client_indices_full[cid] if i in priv_set)
        client_class_sets[cid] = set(assigned)
        print(f"Client {cid}: {assigned} -> {names} ({cnt} private-train samples)")

    # Feature extractor module (DP if multi-GPU)
    if device == "cuda" and torch.cuda.device_count() > 1:
        clip_for_extract = nn.DataParallel(ImageEncoder(clip_model)).to(device)
        print(f"\nUsing DataParallel with {torch.cuda.device_count()} GPUs for feature extraction")
    else:
        clip_for_extract = ImageEncoder(clip_model).to(device)
        print(f"\nUsing single device {device} for feature extraction")

    if not CACHE_FEATURES:
        raise NotImplementedError("Only CACHE_FEATURES=True is implemented")

    # Extract features
    print("Extracting test set features...")
    test_X, test_y = extract_features(test_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (test)")
    test_loader_global = DataLoader(TensorDataset(test_X, test_y), batch_size=BATCH_SIZE, shuffle=False)

    # Per-client test loaders (only client's classes)
    client_test_loaders = {}
    for cid in range(NUM_CLIENTS):
        allowed = client_class_sets[cid]
        if len(allowed) == 0:
            client_test_loaders[cid] = None
            continue
        mask = torch.tensor([int(y.item()) in allowed for y in test_y], dtype=torch.bool)
        if mask.any():
            cx, cy = test_X[mask], test_y[mask]
            client_test_loaders[cid] = DataLoader(TensorDataset(cx, cy), batch_size=BATCH_SIZE, shuffle=False)
        else:
            client_test_loaders[cid] = None

    print("Extracting public pool features...")
    public_X, public_y = extract_features(public_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (public)")
    public_loader = DataLoader(TensorDataset(public_X, public_y), batch_size=BATCH_SIZE, shuffle=True)

    # Client loaders from PRIVATE train (exclude public)
    client_loaders = {}
    private_train_set = set(private_train_idx)
    for cid, idxs in client_indices_full.items():
        cidxs = [i for i in idxs if i in private_train_set]
        subset = Subset(full_ds, cidxs)
        feats, labels = extract_features(subset, clip_for_extract, device, USE_FP16_ENC, desc=f"Extract (client {cid})")
        client_loaders[cid] = DataLoader(TensorDataset(feats, labels), batch_size=BATCH_SIZE, shuffle=True)

    # Init models
    global_model = TransformerHead(feat_dim, num_classes, d_model=TF_DIM, nhead=TF_HEADS,
                                   num_layers=TF_LAYERS, dim_feedforward=TF_FF,
                                   dropout=TF_DROPOUT, num_ctx_tokens=TF_CTX).to(device)
    client_models = {cid: copy.deepcopy(global_model) for cid in range(NUM_CLIENTS)}

    # Warm-start: train ONLY the global classifier head on public pool
    print(f"\nWarm-starting GLOBAL HEAD on public pool for {PUBLIC_WARMUP_EPOCHS} epochs...")
    public_train_steps(global_model, public_loader, device, epochs=PUBLIC_WARMUP_EPOCHS, ce_loss=make_ce(LABEL_SMOOTH), only_head=True)
    # Broadcast warm-start to ALL clients
    ws = global_model.state_dict()
    for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ws)

    # ------------- Server optimizer STATE (encoder-only) -------------
    # Split parameter names into encoder vs head
    all_names = [n for n, _ in global_model.named_parameters()]
    head_names = [n for n in all_names if n.startswith("head.")]
    enc_names  = [n for n in all_names if n not in head_names]
    name_to_param = {n: p for n, p in global_model.named_parameters()}
    server_m = {n: torch.zeros_like(name_to_param[n].data) for n in enc_names}
    server_v = {n: torch.zeros_like(name_to_param[n].data) for n in enc_names}
    opt_step = 0
    ce_client = make_ce(LABEL_SMOOTH)

    best_acc, best_round, best_state, best_cls_acc = 0.0, None, None, None

    for rnd in range(1, ROUNDS+1):
        print(f"\n--- Round {rnd}/{ROUNDS} ---")

        # 1) Local training on each client
        for cid in range(NUM_CLIENTS):
            if len(client_loaders[cid].dataset)>0:
                train_local(client_models[cid], client_loaders[cid], device, ce_loss=ce_client)

        # 2) EVALUATE each client's model BEFORE aggregation/broadcast
        print("Client test accuracies (pre-aggregation):")
        for cid in range(NUM_CLIENTS):
            loader_c = client_test_loaders[cid]  # filtered by that client's classes
            if loader_c is None:
                print(f"  Client {cid}: N/A (no test data for its classes)")
                continue
            acc_c, _ = evaluate(client_models[cid], loader_c, device, num_classes)
            print(f"  Client {cid}: {acc_c*100:.2f}%")

        # 3) Select subset to upload for aggregation
        available = [c for c in range(NUM_CLIENTS) if len(client_loaders[c].dataset)>0]
        num_selected = max(1, int(len(available)*CLIENT_FRACTION))
        selected_clients = random.sample(available, num_selected)
        print(f"Selected clients this round: {selected_clients}")

        # 4) ---------- Aggregate ENCODER-ONLY; keep GLOBAL HEAD ----------
        # Snapshot of current global parameters
        global_param_sd = get_named_param_dict(global_model)
        # Build client param snapshots
        client_param_sd = {cid: get_named_param_dict(client_models[cid]) for cid in selected_clients}
        # Compute client deltas for ENCODER params only: Δ = client - global
        client_deltas = {cid: delta_named_params(global_param_sd, client_param_sd[cid], enc_names) for cid in selected_clients}

        # Base weights by local data size
        base_w = torch.tensor([len(client_loaders[cid].dataset) for cid in selected_clients], dtype=torch.float32, device=device)
        base_w = base_w / base_w.sum()

        # Weighted aggregate delta on ENCODER params only
        agg_delta = {n: torch.zeros_like(global_param_sd[n]) for n in enc_names}
        for wi, cid in zip(base_w, selected_clients):
            for n in enc_names:
                agg_delta[n] += wi * client_deltas[cid][n]

        # Server optimizer step (ENCODER ONLY)
        opt_step += 1
        if SERVER_OPT.lower() == "fedavg":
            for n in enc_names:
                global_param_sd[n] = global_param_sd[n] + agg_delta[n]
        elif SERVER_OPT.lower() == "fedavgm":
            for n in enc_names:
                server_m[n] = BETA1 * server_m[n] + (1.0 - BETA1) * agg_delta[n]
                global_param_sd[n] = global_param_sd[n] + SERVER_LR * server_m[n]
        elif SERVER_OPT.lower() == "fedadam":
            for n in enc_names:
                server_m[n] = BETA1 * server_m[n] + (1.0 - BETA1) * agg_delta[n]
                server_v[n] = BETA2 * server_v[n] + (1.0 - BETA2) * (agg_delta[n] * agg_delta[n])
                m_hat = server_m[n] / (1.0 - (BETA1 ** opt_step))
                v_hat = server_v[n] / (1.0 - (BETA2 ** opt_step))
                global_param_sd[n] = global_param_sd[n] + SERVER_LR * (m_hat / (torch.sqrt(v_hat) + EPS))
        else:
            raise ValueError(f"Unknown SERVER_OPT={SERVER_OPT}")

        # Load updated ENCODER params back to global model (do NOT touch head)
        with torch.no_grad():
            for (n, p) in global_model.named_parameters():
                if n in enc_names:
                    p.copy_(global_param_sd[n])
                # if n in head_names: leave as-is

        # 5) Broadcast updated global (encoder updated) to ALL clients
        new_global_state = global_model.state_dict()
        for cid in range(NUM_CLIENTS):
            client_models[cid].load_state_dict(new_global_state)

        # 6) Periodic PUBLIC HEAD fine-tune (only head) + broadcast
        if PUBLIC_FT_EVERY>0 and (rnd % PUBLIC_FT_EVERY == 0):
            print(f"Public fine-tune (HEAD-ONLY) for ~{PUBLIC_FT_STEPS} steps...")
            public_train_steps(global_model, public_loader, device, steps=PUBLIC_FT_STEPS, ce_loss=make_ce(LABEL_SMOOTH), only_head=True)
            ngs = global_model.state_dict()
            for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ngs)

        # 7) Evaluate global model on full test set
        acc, cls_acc = evaluate(global_model, test_loader_global, device, num_classes)
        print(f"Global model accuracy after round {rnd}: {acc*100:.2f}%")

        # Track/save best
        if acc > best_acc:
            best_acc, best_round = acc, rnd
            best_state = copy.deepcopy(global_model.state_dict())
            best_cls_acc = {full_ds.classes[i]: cls_acc[i].item()*100 for i in range(num_classes)}
            torch.save({"state_dict": best_state, "round": best_round,
                        "best_acc": best_acc, "best_cls_acc": best_cls_acc}, "server_best.pt")
            print(f"New best global model at round {rnd} with acc {acc*100:.2f}%")

    print("\n=== Training complete ===")
    print(f"Best global accuracy: {best_acc*100:.2f}% at round {best_round}")
    print("Per-class accuracy for best model:")
    for cname, av in best_cls_acc.items():
        print(f"  {cname:30s}: {av:5.2f}%")

if __name__ == "__main__":
    main()
