#!/usr/bin/env python3
"""Train a four-class SqueezeNet router with an explicit unknown class.

The OOD sources are materialized from public Hugging Face datasets. VisDrone is
an accepted TinyPerson-like source, not an unknown source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

CLASSES = ("varroa", "levirship", "tinyperson", "unknown")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}
OOD_SOURCES = {
    "imagenet": ("zh-plus/tiny-imagenet", "train"),
    "coco": ("detection-datasets/coco", "train"),
    "places365": ("dpdl-benchmark/Places365-Validation", "train"),
    "open_images": ("vikhyatk/openimages-bbox", "train"),
}

class Letterbox:
    def __init__(self, size: int, fill: tuple[int, int, int] = (114, 114, 114)):
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        scale = min(self.size / image.width, self.size / image.height)
        width = max(1, round(image.width * scale))
        height = max(1, round(image.height * scale))
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(image, ((self.size - width) // 2, (self.size - height) // 2))
        return canvas

class TrimmedSqueezeNet(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        base = squeezenet1_1(weights=SqueezeNet1_1_Weights.DEFAULT)
        self.features = nn.Sequential(*list(base.features.children())[:11])
        self.classifier = nn.Sequential(
            nn.Dropout(.5),
            nn.Conv2d(384, num_classes, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.classifier(self.features(x)), 1)


def bucket(path: Path) -> float:
    return int(hashlib.sha1(str(path).encode()).hexdigest()[:8], 16) / 2**32


def image_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in EXT)


def split_paths(paths: list[Path], seed: int) -> dict[str, list[Path]]:
    paths = sorted(paths, key=lambda p: (bucket(p), str(p)))
    random.Random(seed).shuffle(paths)
    n = len(paths)
    return {"train": paths[: int(n * 0.70)], "val": paths[int(n * 0.70) : int(n * 0.85)], "test": paths[int(n * 0.85) :]}


def known_records(root: Path, seed: int) -> dict[str, dict[str, list[tuple[Path, str]]]]:
    result = {name: {split: [] for split in ("train", "val", "test")} for name in CLASSES[:3]}
    varroa = root / "Varroa"
    for split in result["varroa"]:
        result["varroa"][split] = [(p, "varroa") for p in image_files(varroa / split)]
    levir = split_paths(image_files(root / "LevirShip" / "LevirShipData" / "All Images"), seed)
    result["levirship"] = {s: [(p, "levirship") for p in ps] for s, ps in levir.items()}
    tiny = split_paths(
        [p for p in image_files(root / "TinyPerson") if "pure_bg_images" not in p.parts], seed + 17
    )
    result["tinyperson"] = {s: [(p, "tinyperson") for p in ps] for s, ps in tiny.items()}
    return result


def save_remote_image(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="JPEG", quality=92)
    return path


def materialize_ood(data_root: Path, per_source: dict[str, int], seed: int) -> dict[str, dict[str, list[tuple[Path, str]]]]:
    from datasets import load_dataset

    result = {"tinyperson": {s: [] for s in ("train", "val", "test")}, "unknown": {s: [] for s in ("train", "val", "test")}}
    cache = data_root / "downloaded_ood"
    cache.mkdir(parents=True, exist_ok=True)
    for source, (dataset_id, split) in OOD_SOURCES.items():
        total = per_source[source]
        stream = load_dataset(dataset_id, split=split, streaming=True, token=None)
        rows = iter(stream)
        wanted = {"train": total, "val": total // 2, "test": total}
        for out_split, count in wanted.items():
            for index in range(count):
                row = next(rows)
                image = row.get("image") or row.get("img")
                if image is None:
                    raise RuntimeError(f"{dataset_id} row has no image field: {row.keys()}")
                path = cache / source / out_split / f"{index:05d}.jpg"
                if not path.exists():
                    save_remote_image(image, path)
                label = "tinyperson" if source == "visdrone" else "unknown"
                result[label][out_split].append((path, label))
    return result


def materialize_visdrone(data_root: Path, count: int, seed: int) -> dict[str, list[tuple[Path, str]]]:
    from datasets import load_dataset

    result = {s: [] for s in ("train", "val", "test")}
    stream = load_dataset("Voxel51/VisDrone2019-DET", split="train", streaming=True, token=None)
    rows = iter(stream)
    for split, n in (("train", count), ("val", count // 2), ("test", count)):
        for index in range(n):
            row = next(rows)
            image = row["image"]
            path = data_root / "downloaded_ood" / "visdrone" / split / f"{index:05d}.jpg"
            if not path.exists():
                save_remote_image(image, path)
            result[split].append((path, "tinyperson"))
    return result


class ManifestSet(Dataset):
    def __init__(self, items: list[tuple[Path, str]], transform: T.Compose):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), CLASSES.index(label)


def metric(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, object]:
    model.eval()
    ys: list[int] = []
    ps: list[int] = []
    cs: list[float] = []
    with torch.inference_mode():
        for x, y in loader:
            probs = model(x.to(device)).softmax(1)
            ys.extend(y.tolist())
            ps.extend(probs.argmax(1).cpu().tolist())
            cs.extend(probs.max(1).values.cpu().tolist())
    cm = [[sum(a == i and b == j for a, b in zip(ys, ps)) for j in range(4)] for i in range(4)]
    recall = [cm[i][i] / max(1, sum(cm[i])) for i in range(4)]
    return {
        "accuracy": sum(a == b for a, b in zip(ys, ps)) / max(1, len(ys)),
        "per_class_recall": dict(zip(CLASSES, recall)),
        "confusion_matrix": cm,
        "mean_confidence": sum(cs) / max(1, len(cs)),
        "n": len(ys),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--variant", choices=("full", "trimmed"), default="full")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--model-yaml", default="squeezenet1_1")
    ap.add_argument("--hf-repo-id", default="")
    ap.add_argument("--max-per-class", type=int, default=1000)
    ap.add_argument("--ood-per-source", type=int, default=250)
    ap.add_argument("--visdrone-per-split", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    records = known_records(args.data_root, args.split_seed)
    visdrone = materialize_visdrone(args.data_root, args.visdrone_per_split, args.split_seed)
    for split in visdrone:
        records["tinyperson"][split].extend(visdrone[split])
    ood = materialize_ood(args.data_root, {source: args.ood_per_source for source in OOD_SOURCES}, args.seed)
    records["unknown"] = ood["unknown"]
    for name in CLASSES[:3]:
        records[name]["train"] = records[name]["train"][: args.max_per_class]
        records[name]["val"] = records[name]["val"][: args.max_per_class // 2]
        records[name]["test"] = records[name]["test"][: args.max_per_class]
    for split in ("train", "val", "test"):
        if any(not records[name][split] for name in CLASSES):
            raise RuntimeError(f"empty split: {split}")
    counts = {split: {name: len(records[name][split]) for name in CLASSES} for split in ("train", "val", "test")}

    train_tf = T.Compose([Letterbox(args.image_size), T.RandomHorizontalFlip(), T.ColorJitter(.20, .20, .20, .05), T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([Letterbox(args.image_size), T.ToTensor(), T.Normalize(MEAN, STD)])
    make = lambda split, transform: ManifestSet([item for name in CLASSES for item in records[name][split]], transform)
    loader = DataLoader(make("train", train_tf), 64, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(make("val", eval_tf), 128, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(make("test", eval_tf), 128, shuffle=False, num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.variant == "trimmed":
        model = TrimmedSqueezeNet(len(CLASSES)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    else:
        model = squeezenet1_1(weights=SqueezeNet1_1_Weights.DEFAULT)
        model.classifier[1] = nn.Conv2d(512, len(CLASSES), kernel_size=1)
        model.num_classes = len(CLASSES)
        model.to(device)
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.05)
    history = []
    for epoch in range(1, args.epochs + 1):
        if args.variant == "full" and epoch == 2:
            for parameter in model.features.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        model.train()
        total = 0.0
        count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(y)
            count += len(y)
        row = {"epoch": epoch, "train_loss": total / count, "val": metric(model, val_loader, device)}
        history.append(row)
        print(row, flush=True)
    test = metric(model, test_loader, device)
    artifact_root = args.output.parent.parent if args.output.parent.name == "weights" else args.output.parent
    (artifact_root / "weights").mkdir(parents=True, exist_ok=True)
    payload = {"classes": list(CLASSES), "architecture": "Trimmed-SqueezeNet1.1" if args.variant == "trimmed" else "SqueezeNet1.1", "variant": args.variant, "removed_blocks": ["fire11", "fire12"] if args.variant == "trimmed" else [], "input_size": args.image_size, "resize": "letterbox", "mean": list(MEAN), "std": list(STD), "seed": args.seed, "split_seed": args.split_seed, "epochs": args.epochs, "patience": args.patience, "workers": args.workers, "model_yaml": args.model_yaml, "hf_repo_id": args.hf_repo_id, "counts": counts, "history": history, "test": test, "ood_sources": list(OOD_SOURCES), "visdrone_as": "tinyperson", "nms_iou": 0.5}
    checkpoint = {"model": model.state_dict(), "metadata": payload}
    torch.save(checkpoint, args.output)
    torch.save(checkpoint, artifact_root / "weights" / "last.pt")
    (artifact_root / "router_metrics.json").write_text(json.dumps(payload, indent=2))
    (artifact_root / "results.csv").write_text("epoch,train_loss,val_accuracy,val_mean_confidence\n" + "\n".join(f"{row['epoch']},{row['train_loss']},{row['val']['accuracy']},{row['val']['mean_confidence']}" for row in history) + "\n")
    print(json.dumps({"artifact": str(args.output), "parameters": sum(p.numel() for p in model.parameters()), "test": test}, indent=2), flush=True)


if __name__ == "__main__":
    main()
