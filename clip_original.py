#!/usr/bin/env python3
"""
Zero-shot CLIP classification for agriculture crop dataset (10% fixed test split).
"""

import os
import random
import torch
import torch.nn.functional as F
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
import clip
from tqdm import tqdm
import multiprocessing

# ==== SETTINGS ====
PROMPT_TEMPLATE = "a photo of a {}."
DATA_ROOT = "../FedTPG/DATA/CWD30/data/"  # <- change to your dataset path
BATCH_SIZE = 32
TEST_RATIO = 0.1
SEED = 42
# ===================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_text_features(model, device, classnames):
    with torch.no_grad():
        text_features = []
        for cname in classnames:
            text = PROMPT_TEMPLATE.format(cname.replace("_", " ").replace("-", " "))
            tokens = clip.tokenize([text]).to(device)
            feat = model.encode_text(tokens)
            feat = F.normalize(feat, dim=-1)
            text_features.append(feat)
        text_features = torch.cat(text_features, dim=0)  # [C, D]
    return text_features

def evaluate(model, dataloader, text_features, device, classnames):
    model.eval()
    n_correct, n_total = 0, 0
    per_cls_correct = torch.zeros(len(classnames), dtype=torch.long)
    per_cls_total = torch.zeros(len(classnames), dtype=torch.long)

    with torch.no_grad():
        for images, labels in tqdm(dataloader, ncols=80):
            images = images.to(device)
            labels = labels.to(device)

            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)

            logits = 100.0 * image_features @ text_features.T
            preds = logits.argmax(dim=-1)

            n_correct += (preds == labels).sum().item()
            n_total += labels.size(0)

            for y, p in zip(labels, preds):
                per_cls_total[y] += 1
                if p == y:
                    per_cls_correct[y] += 1

    overall_acc = n_correct / n_total
    return overall_acc, per_cls_correct, per_cls_total

def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = multiprocessing.cpu_count()
    print(num_workers)
    print(f"Loading CLIP model ViT-B/32...")
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)

    # Load dataset
    full_dataset = datasets.ImageFolder(root=DATA_ROOT, transform=preprocess)
    classnames = full_dataset.classes
    print(f"Found {len(full_dataset)} images across {len(classnames)} classes.")

    # Create deterministic test split (10%)
    indices = list(range(len(full_dataset)))
    random.seed(SEED)
    random.shuffle(indices)
    test_size = int(TEST_RATIO * len(full_dataset))
    test_indices = indices[:test_size]
    test_dataset = Subset(full_dataset, test_indices)

    print(f"Using {len(test_dataset)} images for test ({TEST_RATIO*100:.0f}%).")

    print("Encoding text features...")
    text_features = build_text_features(model, device, classnames)

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print("Evaluating...")
    overall_acc, per_cls_correct, per_cls_total = evaluate(
        model, loader, text_features, device, classnames
    )

    print(f"\nOverall Top-1 Accuracy: {overall_acc*100:.2f}%")
    print("\nPer-class accuracy:")
    for cname, correct, total in zip(classnames, per_cls_correct, per_cls_total):
        acc = correct.item() / total.item() if total.item() > 0 else float('nan')
        print(f"{cname:30s}  n={total.item():5d}  acc={acc*100:.2f}%")

if __name__ == "__main__":
    main()
