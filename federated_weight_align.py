#!/usr/bin/env python3
"""
Federated Learning (FedAvg) + Small Shared Public Dataset (5% per class)
with Transformer Head on Frozen CLIP ViT

Changes in this version:
- Local client accuracy is computed on the client's assigned classes only.
- Server optimizer supports FedAvgM or FedAdam (choose via SERVER_OPT).
- Gradient-alignment weighting: client deltas are weighted by cosine
  similarity to a public-set gradient (negatives clamped to 0).
- Keeps your public warmup + periodic public fine-tune logic.

Minimal edits only; your CLIP feature caching and transformer head are preserved.
"""

import math, random, multiprocessing, copy
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
from tqdm import tqdm
import clip

# ================== CONFIG ==================
DATA_PATH        = "../FedTPG/DATA/CWD30/data/"
MODEL_NAME       = "ViT-B/32"
BATCH_SIZE       = 256

# Federated loop
EPOCHS_LOCAL     = 1
ROUNDS           = 500
CLIENT_FRACTION  = 0.7
NUM_CLIENTS      = 5

# Optim & regularization
LR               = 1e-3
WEIGHT_DECAY     = 1e-4
LABEL_SMOOTH     = 0.05

# Server optimizer & alignment
SERVER_OPT       = "fedadam"   # options: "fedadam", "fedavgm"
SERVER_LR        = 1e-2        # server step size on aggregated delta
BETA1            = 0.9         # FedAvgM/FedAdam momentum
BETA2            = 0.999       # FedAdam second-moment
EPS              = 1e-8
ALIGN_MAX_STEPS  = 32          # public batches to form public gradient
CLIP_DELTA_NORM  = None        # e.g., 1.0 to clip client deltas; or None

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
PUBLIC_SHARE     = 0.01
PUBLIC_WARMUP_EPOCHS = 50
PUBLIC_FT_EVERY  = 5
PUBLIC_FT_STEPS  = 200

# Prototype KD (available; disabled by default here)
PROTO_LAMBDA     = 0.0
PROTO_TAU        = 0.2
# =============================================

torch.backends.cudnn.benchmark = True
random.seed(SEED); torch.manual_seed(SEED)

# -------------------- Models --------------------
class TransformerHead(nn.Module):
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
    def forward(self, x): return self.clip.encode_image(x)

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
    return train_idx, test_idx

def stratified_class_split(ds, num_clients):
    by_class = defaultdict(list)
    for idx, y in enumerate(ds.targets): by_class[y].append(idx)
    classes_per_client = len(by_class)//num_clients
    client_indices = {cid: [] for cid in range(num_clients)}
    all_classes = sorted(by_class.keys())
    for cid in range(num_clients):
        subset = all_classes[cid*classes_per_client:(cid+1)*classes_per_client]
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

def extract_features(subset, encoder_module, device, use_fp16=False, desc="Extract"):
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
    feats, labels = [], []; encoder_module.eval()
    with torch.no_grad():
        for x, y in tqdm(loader, desc=desc, ncols=80):
            x = x.to(device, non_blocking=True)
            # (Keeping your minimal pattern for autocast, though it's a bit unorthodox)
            f = encoder_module(x) if not (device=="cuda" and use_fp16) else \
                torch.cuda.amp.autocast().__enter__() or encoder_module(x)
            if device=="cuda" and use_fp16: torch.cuda.amp.autocast().__exit__(None,None,None)
            feats.append(F.normalize(f, dim=-1).float().cpu()); labels.append(y.cpu())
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

# ----- optional prototype KD -----
def build_prototypes_from_cached(full_feats, full_labels, num_classes):
    D = full_feats.shape[1]
    sums = torch.zeros(num_classes, D); counts = torch.zeros(num_classes, dtype=torch.long)
    for c in range(num_classes):
        m = (full_labels == c); n = int(m.sum().item())
        if n>0: sums[c] = full_feats[m].mean(0); counts[c] = n
    return F.normalize(sums, dim=1), counts

def kd_loss_from_prototypes(batch_feats, student_logits, proto_mat, tau, lambda_kd):
    with torch.no_grad():
        teacher_logits = (batch_feats @ proto_mat.t()) / max(tau, 1e-6)
        teacher_probs  = F.softmax(teacher_logits, dim=1)
    log_probs_student = F.log_softmax(student_logits / max(tau, 1e-6), dim=1)
    return lambda_kd * F.kl_div(log_probs_student, teacher_probs, reduction='batchmean')

# -------------------- Training helpers --------------------
def make_ce(smoothing): return nn.CrossEntropyLoss(label_smoothing=float(smoothing)) if smoothing>0 else nn.CrossEntropyLoss()

def train_local_with_optional_proto(model, loader, device, ce_loss, proto_mat, tau, lambda_kd):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(EPOCHS_LOCAL):
        for feats, y in loader:
            feats = feats.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            logits = model(feats); loss = ce_loss(logits, y)
            if lambda_kd>0 and proto_mat is not None:
                loss = loss + kd_loss_from_prototypes(feats, logits, proto_mat.to(feats.device), tau, lambda_kd)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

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

# -------------------- Server update helpers (NEW) --------------------
def param_names_list(model: nn.Module):
    return [n for n, _ in model.named_parameters()]

def get_named_param_dict(model: nn.Module):
    return {n: p.data.detach().clone() for n, p in model.named_parameters()}

def delta_named_params(client_sd, global_sd, names):
    # Δ = client - global (only parameters, not buffers)
    return {n: client_sd[n] - global_sd[n] for n in names}

def flatten_by_names(named_tensors, names, device):
    return torch.cat([named_tensors[n].reshape(-1).float().to(device) for n in names])

def cosine(a: torch.Tensor, b: torch.Tensor):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))

def public_gradient_vector(model: nn.Module, public_loader, device: str, max_steps: int, ce_loss):
    # compute gradient over a few public mini-batches
    m = copy.deepcopy(model).to(device)
    m.train()
    for p in m.parameters():
        if p.grad is not None:
            p.grad = None
    steps = 0
    for xb, yb in public_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = m(xb)
        loss = ce_loss(logits, yb) / max_steps
        loss.backward()
        steps += 1
        if steps >= max_steps:
            break
    # flatten grads in parameter order
    grads = []
    for p in m.parameters():
        grads.append((p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1))
    gvec = torch.cat([g.float().to(device) for g in grads])
    # cleanup
    for p in m.parameters():
        p.grad = None
    return gvec

def clip_named_delta_(delta_dict, max_norm):
    if max_norm is None: return
    # global clip in-place by scaling all params together
    vec = torch.cat([t.reshape(-1) for t in delta_dict.values()])
    nrm = vec.norm()
    if nrm > max_norm:
        scale = (max_norm / (nrm + 1e-12))
        for k in delta_dict.keys():
            delta_dict[k].mul_(scale)

# -------------------- Main --------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
    clip_model.eval(); [setattr(p, "requires_grad", False) for p in clip_model.parameters()]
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
    client_class_sets = {}  # NEW: store assigned classes per client
    for cid in range(NUM_CLIENTS):
        assigned = sorted(list(set([full_ds.targets[i] for i in client_indices_full[cid]])))
        names = [full_ds.classes[c] for c in assigned]
        cnt = sum(1 for i in client_indices_full[cid] if i in priv_set)
        client_class_sets[cid] = set(assigned)      # store for local test filtering
        print(f"Client {cid}: {assigned} -> {names} ({cnt} private-train samples)")

    # Feature cache (DP if multi-GPU)
    if device == "cuda" and torch.cuda.device_count() > 1:
        clip_for_extract = nn.DataParallel(ImageEncoder(clip_model)).to(device)
        print(f"\nUsing DataParallel with {torch.cuda.device_count()} GPUs for feature extraction")
    else:
        clip_for_extract = ImageEncoder(clip_model).to(device)
        print(f"\nUsing single device {device} for feature extraction")

    if not CACHE_FEATURES: raise NotImplementedError("Only CACHE_FEATURES=True is implemented")

    # Extract features
    print("Extracting test set features...")
    test_X, test_y = extract_features(test_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (test)")
    test_loader_global = DataLoader(TensorDataset(test_X, test_y), batch_size=BATCH_SIZE, shuffle=False)

    # NEW: build per-client test loaders filtered to the client's classes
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
            client_test_loaders[cid] = None  # no overlap with test

    print("Extracting public pool features...")
    public_X, public_y = extract_features(public_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (public)")
    public_loader = DataLoader(TensorDataset(public_X, public_y), batch_size=BATCH_SIZE, shuffle=True)

    # Optional prototypes from PRIVATE train
    proto_mat = None
    if PROTO_LAMBDA > 0.0:
        print("Extracting private train features (for prototypes)...")
        priv_X_all, priv_y_all = extract_features(private_train_ds, clip_for_extract, device, USE_FP16_ENC, desc="Extract (private all)")
        proto_mat, _ = build_prototypes_from_cached(priv_X_all, priv_y_all, num_classes)
        print("Built global prototypes.")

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

    # Warm-start on public pool
    print(f"\nWarm-starting global head on public pool for {PUBLIC_WARMUP_EPOCHS} epochs...")
    public_train_steps(global_model, public_loader, device, epochs=PUBLIC_WARMUP_EPOCHS, ce_loss=make_ce(LABEL_SMOOTH))
    # Broadcast warm-start to ALL clients
    ws = global_model.state_dict()
    for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ws)

    # ----------- NEW: server optimizer state -----------
    names = param_names_list(global_model)
    server_m = {n: torch.zeros_like(p) for n, p in global_model.named_parameters()}  # momentum (FedAvgM/FedAdam)
    server_v = {n: torch.zeros_like(p) for n, p in global_model.named_parameters()}  # second moment (FedAdam)
    opt_step = 0
    ce_client = make_ce(LABEL_SMOOTH)

    best_acc, best_round, best_state, best_cls_acc = 0.0, None, None, None

    for rnd in range(1, ROUNDS+1):
        print(f"\n--- Round {rnd}/{ROUNDS} ---")

        # 1) Local training on each client
        for cid in range(NUM_CLIENTS):
            if len(client_loaders[cid].dataset)>0:
                train_local_with_optional_proto(client_models[cid], client_loaders[cid], device,
                                                ce_loss=ce_client, proto_mat=proto_mat,
                                                tau=PROTO_TAU, lambda_kd=PROTO_LAMBDA)

        # 2) EVALUATE each client's model BEFORE aggregation/broadcast
        print("Client test accuracies (pre-aggregation):")
        client_pre_acc = {}
        for cid in range(NUM_CLIENTS):
            loader_c = client_test_loaders[cid]  # filtered by that client's classes
            if loader_c is None:
                client_pre_acc[cid] = None
                print(f"  Client {cid}: N/A (no test data for its classes)")
                continue
            acc_c, _ = evaluate(client_models[cid], loader_c, device, num_classes)
            client_pre_acc[cid] = acc_c
            print(f"  Client {cid}: {acc_c*100:.2f}%")

        # 3) Select subset to upload for aggregation
        available = [c for c in range(NUM_CLIENTS) if len(client_loaders[c].dataset)>0]
        num_selected = max(1, int(len(available)*CLIENT_FRACTION))
        selected_clients = random.sample(available, num_selected)
        print(f"Selected clients this round: {selected_clients}")

        # 4) ---------- Gradient-aligned aggregation + FedAvgM/FedAdam ----------
        # Current global parameter snapshot (parameters only)
        global_param_sd = get_named_param_dict(global_model)

        # Build client deltas on parameters only
        client_param_sd = {cid: get_named_param_dict(client_models[cid]) for cid in selected_clients}
        client_deltas = {cid: delta_named_params(client_param_sd[cid], global_param_sd, names) for cid in selected_clients}

        # Optional norm clipping per client delta (same factor for all params)
        if CLIP_DELTA_NORM is not None:
            for cid in selected_clients:
                clip_named_delta_(client_deltas[cid], CLIP_DELTA_NORM)

        # Base weights by local data size
        base_w = torch.tensor([len(client_loaders[cid].dataset) for cid in selected_clients], dtype=torch.float32, device=device)
        if base_w.sum() == 0:
            print("Warning: zero total weight; skipping aggregation this round.")
            continue
        base_w = base_w / base_w.sum()

        # Public gradient vector
        g_pub = public_gradient_vector(global_model, public_loader, device, ALIGN_MAX_STEPS, ce_loss=make_ce(LABEL_SMOOTH))

        # Cosine sims (relu at 0)
        flat_deltas = []
        for cid in selected_clients:
            flat = flatten_by_names(client_deltas[cid], names, device)
            flat_deltas.append(flat)
        sims = torch.tensor([max(0.0, cosine(fd, g_pub)) for fd in flat_deltas], device=device)

        if sims.sum() > 0:
            w = (base_w * sims); w = w / (w.sum() + 1e-12)
        else:
            w = base_w  # fallback

        # Weighted aggregate delta on parameters
        agg_delta = {n: torch.zeros_like(global_param_sd[n]) for n in names}
        for wi, cid in zip(w, selected_clients):
            for n in names:
                agg_delta[n] += wi * client_deltas[cid][n]

        # Server optimizer step on parameters
        opt_step += 1
        if SERVER_OPT.lower() == "fedavgm":
            for n in names:
                server_m[n] = BETA1 * server_m[n] + (1.0 - BETA1) * agg_delta[n]
                global_param_sd[n] = global_param_sd[n] + SERVER_LR * server_m[n]
        elif SERVER_OPT.lower() == "fedadam":
            # bias-corrected Adam on server deltas
            for n in names:
                server_m[n] = BETA1 * server_m[n] + (1.0 - BETA1) * agg_delta[n]
                server_v[n] = BETA2 * server_v[n] + (1.0 - BETA2) * (agg_delta[n] * agg_delta[n])
                m_hat = server_m[n] / (1.0 - (BETA1 ** opt_step))
                v_hat = server_v[n] / (1.0 - (BETA2 ** opt_step))
                global_param_sd[n] = global_param_sd[n] + SERVER_LR * (m_hat / (torch.sqrt(v_hat) + EPS))
        else:
            # Fallback to plain FedAvg on parameters (not requested, but safe)
            for n in names:
                global_param_sd[n] = global_param_sd[n] + torch.sum(
                    torch.stack([w_i * client_deltas[cid][n] for w_i, cid in zip(w, selected_clients)]), dim=0
                )

        # Load updated parameters back to global model (keep buffers unchanged)
        with torch.no_grad():
            for (n, p) in global_model.named_parameters():
                p.copy_(global_param_sd[n])

        # 5) Broadcast updated global to ALL clients
        new_global_state = global_model.state_dict()
        for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(new_global_state)

        # 6) Periodic public fine-tune + broadcast
        if PUBLIC_FT_EVERY>0 and (rnd % PUBLIC_FT_EVERY == 0):
            print(f"Public fine-tune for ~{PUBLIC_FT_STEPS} steps...")
            public_train_steps(global_model, public_loader, device, steps=PUBLIC_FT_STEPS, ce_loss=make_ce(LABEL_SMOOTH))
            ngs = global_model.state_dict()
            for cid in range(NUM_CLIENTS): client_models[cid].load_state_dict(ngs)

        # 7) Evaluate global model on full test set (unchanged)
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
