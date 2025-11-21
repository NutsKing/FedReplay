#!/usr/bin/env python3
"""
Linear classifier on frozen CLIP ViT for agriculture crop dataset with:
Step 1: Multi-GPU feature caching (DataParallel)
Step 2: Single-GPU FP32 linear head training
"""

import random
import multiprocessing
from collections import defaultdict
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets
import clip
from tqdm import tqdm

# ================== CONFIG ==================
DATA_PATH      = "../FedTPG/DATA/CWD30/data/"  # <-- preserve your original path
MODEL_NAME     = "ViT-B/32"
BATCH_SIZE     = 256
EPOCHS         = 200
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
TEST_RATIO     = 0.1
SEED           = 42
NUM_WORKERS    = multiprocessing.cpu_count()
CACHE_FEATURES = True
USE_FP16_ENC   = False
# =============================================

torch.backends.cudnn.benchmark = True

class LinearHead(nn.Module):
    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_classes)
    def forward(self, x):
        return self.fc(x)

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
    else:
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=(device=="cuda"))

    head = LinearHead(feat_dim, num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    best_epoch, best_log = None, None

    for epoch in range(1, EPOCHS+1):
        head.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", ncols=80)
        for feats, y in pbar:
            feats = feats.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = head(feats)
            loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss/(pbar.n or 1):.4f}")
        head.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for feats, y in test_loader:
                feats = feats.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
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
            torch.save({"state_dict": best_state, "feat_dim": feat_dim,
                        "num_classes": num_classes, "classnames": classnames,
                        "best_epoch": best_epoch, "best_acc": best_acc,
                        "best_log": best_log},
                       "linear_head_best.pt")
            print(f"Best model updated at epoch {best_epoch} with Top-1 Acc = {top1*100:.2f}%")
    print(f"\nBest Test Top-1: {best_acc*100:.2f}% at epoch {best_epoch}")
    if best_log:
        print("Best model per-class accuracy:")
        for cname, acc in best_log.items():
            print(f"  {cname:30s} acc={acc:5.2f}%")

if __name__ == "__main__":
    main()
