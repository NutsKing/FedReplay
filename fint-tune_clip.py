#!/usr/bin/env python3
"""
Transformer head on CLIP ViT for agriculture crop dataset.

- If CACHE_FEATURES=True: cache CLIP features and train head only (as before).
- If CACHE_FEATURES=False: train end-to-end on images.
- If FINETUNE_CLIP=True (recommended with CACHE_FEATURES=False): unfreeze CLIP-ViT and
  optimize it jointly with the transformer head. Saves best ViT weights to clip_vit_best.pt.
"""

import random
import multiprocessing
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
import clip
from tqdm import tqdm

# ================== CONFIG ==================
DATA_PATH      = "../FedTPG/DATA/CWD30/data/"
MODEL_NAME     = "ViT-B/32"
BATCH_SIZE     = 256
EPOCHS         = 200
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
TEST_RATIO     = 0.1
SEED           = 42
NUM_WORKERS    = multiprocessing.cpu_count()

CACHE_FEATURES = False      # set to False for end-to-end (images) training
USE_FP16_ENC   = False

# --- NEW: finetune switch (minimal addition) ---
FINETUNE_CLIP  = True      # when True and CACHE_FEATURES=False, unfreeze CLIP-ViT and train it

# Transformer head params
TF_DIM         = 256
TF_HEADS       = 4
TF_LAYERS      = 2
TF_FF          = 1024
TF_DROPOUT     = 0.1
TF_CTX         = 7
# =============================================

torch.backends.cudnn.benchmark = True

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
        cls_tok = self.cls.expand(B, -1).unsqueeze(1)       # [B, 1, d]
        gtok = x.unsqueeze(1)                               # [B, 1, d]
        ctx  = self.ctx.unsqueeze(0).expand(B, -1, -1)      # [B, Nctx, d]
        tokens = torch.cat([cls_tok, gtok, ctx], dim=1)     # [B, 2+Nctx, d]
        enc = self.encoder(tokens)
        cls_out = self.norm(enc[:, 0])
        return self.head(cls_out)

class ImageEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
    def forward(self, x):
        return self.clip.encode_image(x)

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def stratified_split_indices(targets, test_ratio=0.1, seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx, y in enumerate(targets):
        by_class[int(y)].append(idx)
    train_idx, test_idx = [], []
    for _, idxs in by_class.items():
        rng.shuffle(idxs)
        n_test = max(1, int(round(test_ratio * len(idxs))))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])
    return train_idx, test_idx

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

def extract_features(subset, encoder_module, device, use_fp16=False):
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
    feats, labels = [], []
    encoder_module.eval()
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extract", ncols=80):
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

def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
    clip_model.float()

    # Freeze or unfreeze CLIP according to mode
    if FINETUNE_CLIP and not CACHE_FEATURES:
        # train CLIP visual encoder end-to-end
        clip_model.train()
        # Unfreeze ONLY the visual tower for safety/minimality
        for p in clip_model.visual.parameters():
            p.requires_grad = True
    else:
        # keep CLIP frozen (feature caching or head-only training)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

    feat_dim = clip_model.visual.output_dim
    ds = datasets.ImageFolder(DATA_PATH, transform=preprocess)
    classnames = ds.classes
    num_classes = len(classnames)

    train_idx, test_idx = stratified_split_indices(ds.targets, test_ratio=TEST_RATIO, seed=SEED)
    train_ds, test_ds = Subset(ds, train_idx), Subset(ds, test_idx)

    if CACHE_FEATURES:
        if device == "cuda" and torch.cuda.device_count() > 1:
            encoder_dp = nn.DataParallel(ImageEncoder(clip_model)).to(device)
            clip_for_extract = encoder_dp
        else:
            clip_for_extract = ImageEncoder(clip_model).to(device)
        train_X, train_y = extract_features(train_ds, clip_for_extract, device, USE_FP16_ENC)
        test_X, test_y = extract_features(test_ds, clip_for_extract, device, USE_FP16_ENC)
        del clip_for_extract
        torch.cuda.empty_cache()
        train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=BATCH_SIZE, shuffle=False)
        online_encoder = None  # features are already precomputed
    else:
        # end-to-end path: use raw images
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
        online_encoder = ImageEncoder(clip_model)  # keep a thin wrapper

    # Transformer head
    head = TransformerHead(feat_dim, num_classes,
                           d_model=TF_DIM, nhead=TF_HEADS,
                           num_layers=TF_LAYERS, dim_feedforward=TF_FF,
                           dropout=TF_DROPOUT, num_ctx_tokens=TF_CTX).to(device)

    # --- Optimizer (minimal param-groups): head LR = LR, ViT LR = LR * 0.1 ---
    params = [{"params": head.parameters(), "lr": LR}]
    if FINETUNE_CLIP and not CACHE_FEATURES:
        vit_params = [p for p in clip_model.visual.parameters() if p.requires_grad]
        params.append({"params": vit_params, "lr": LR * 0.1})
    opt = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(device=="cuda" and USE_FP16_ENC and not CACHE_FEATURES))

    best_acc, best_state = 0.0, None
    best_epoch, best_log = None, None

    def encode_batch(x_imgs):
        """Return normalized CLIP features with grad if in end-to-end mode."""
        if online_encoder is None:
            # Already features
            return x_imgs
        if device == "cuda" and USE_FP16_ENC:
            with torch.cuda.amp.autocast():
                f = online_encoder(x_imgs)
        else:
            f = online_encoder(x_imgs)
        f = F.normalize(f, dim=-1)
        return f

    for epoch in range(1, EPOCHS+1):
        head.train()
        if FINETUNE_CLIP and not CACHE_FEATURES:
            clip_model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", ncols=80)

        for xb, y in pbar:
            y = y.to(device, non_blocking=True)

            if CACHE_FEATURES:
                feats = xb.to(device, non_blocking=True)
                logits = head(feats)
                loss = criterion(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            else:
                xb = xb.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device=="cuda" and USE_FP16_ENC)):
                    feats = encode_batch(xb)
                    logits = head(feats)
                    loss = criterion(logits, y)
                opt.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss/(pbar.n or 1):.4f}")

        # ===== Eval =====
        head.eval()
        if FINETUNE_CLIP and not CACHE_FEATURES:
            clip_model.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for xb, y in test_loader:
                y = y.to(device, non_blocking=True)
                if CACHE_FEATURES:
                    feats = xb.to(device, non_blocking=True)
                else:
                    xb = xb.to(device, non_blocking=True)
                    if device == "cuda" and USE_FP16_ENC:
                        with torch.cuda.amp.autocast():
                            feats = encode_batch(xb)
                    else:
                        feats = encode_batch(xb)
                logits = head(feats)
                all_logits.append(logits)
                all_y.append(y)

        logits = torch.cat(all_logits, dim=0)
        y = torch.cat(all_y, dim=0)
        top1 = accuracy(logits, y)
        cls_acc = per_class_accuracy(logits, y, num_classes)
        print(f"\nEpoch {epoch}: Test Top-1 Acc = {top1*100:.2f}%")
        for i, cname in enumerate(classnames):
            print(f"  {cname:30s} acc={cls_acc[i].item()*100:5.2f}%")

        if top1 > best_acc:
            best_acc, best_state = top1, head.state_dict()
            best_epoch = epoch
            best_log = {c: cls_acc[i].item()*100 for i, c in enumerate(classnames)}
            # Save best head (as before)
            torch.save({"state_dict": best_state, "feat_dim": feat_dim,
                        "num_classes": num_classes, "classnames": classnames,
                        "best_epoch": best_epoch, "best_acc": best_acc,
                        "best_log": best_log},
                       "transformer_head_best.pt")
            # --- NEW: also save best ViT weights when finetuning ---
            if FINETUNE_CLIP and not CACHE_FEATURES:
                torch.save(clip_model.visual.state_dict(), "clip_vit_best.pt")
            print(f"Best model updated at epoch {best_epoch} with Top-1 Acc = {top1*100:.2f}%")

    print(f"\nBest Test Top-1: {best_acc*100:.2f}% at epoch {best_epoch}")
    if best_log:
        print("Best model per-class accuracy:")
        for cname, acc in best_log.items():
            print(f"  {cname:30s} acc={acc:5.2f}%")

if __name__ == "__main__":
    main()
