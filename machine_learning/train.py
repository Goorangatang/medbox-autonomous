"""Train a local single-class detector on reviewed MedBox labels."""
import argparse
import json
import math
from pathlib import Path
import random
from PIL import Image
from .label import Dataset, atomic_save


def read_data(dataset):
    if dataset.pending():
        raise ValueError(f"{len(dataset.pending())} photos still pending. Run python -m machine_learning.label")
    if not dataset.export.exists():
        raise ValueError("Reopen python -m machine_learning.label to regenerate the completed export.")
    coco = json.loads(dataset.export.read_text(encoding="utf-8"))
    images = coco["images"]
    records = {i["id"]: (i["file_name"], []) for i in images}
    if (len(records) != len(images) or sorted(i["file_name"] for i in images) != dataset.names
            or coco["categories"] != [{"id": 1, "name": "carton"}]):
        raise ValueError("Export and photo list differ. Reopen the labeler.")
    for ann in coco["annotations"]:
        if ann["category_id"] != 1:
            raise ValueError("Expected only the carton class.")
        records[ann["image_id"]][1].append(ann["bbox"])
    for i in images:
        name, boxes = records[i["id"]]
        with Image.open(dataset.source / name) as im:
            im.load()
            w, h = im.size
        if (w, h) != (i["width"], i["height"]) or boxes != dataset.rows[name]["boxes"]:
            raise ValueError(f"Check dimensions or stale labels for {name}")
        for x, y, bw, bh in boxes:
            if not (0 <= x < x+bw <= w and 0 <= y < y+bh <= h):
                raise ValueError(f"Out-of-bounds box in {name}")
    return sorted(records.values())


def split(records):
    rng = random.Random(42)
    groups = {"train": [], "validation": [], "test": []}
    for positive in (True, False):
        subset = [r for r in records if bool(r[1]) == positive]
        if positive and len(subset) < 3:
            raise ValueError("At least three photos with carton boxes are needed.")
        rng.shuffle(subset)
        n = max(1, round(len(subset)*0.15)) if len(subset) >= 3 else 0
        groups["validation"].extend(subset[:n])
        groups["test"].extend(subset[n:2*n])
        groups["train"].extend(subset[2*n:])
    return groups


def batches(rows, source, device, train):
    import torch
    from torchvision.transforms.functional import to_tensor
    rows = list(rows)
    if train:
        random.shuffle(rows)
    for start in range(0, len(rows), 2):
        images, targets = [], []
        for name, boxes in rows[start:start+2]:
            with Image.open(source / name) as im:
                image = to_tensor(im.convert("RGB"))
            coords = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            coords[:, 2:] += coords[:, :2]
            if train and random.random() < 0.5:
                image = image.flip(-1)
                coords[:, [0, 2]] = image.shape[-1] - coords[:, [2, 0]]
            images.append(image.to(device))
            targets.append(dict(boxes=coords.to(device),
                                labels=torch.ones(len(boxes), dtype=torch.int64, device=device)))
        yield images, targets


def evaluate(model, rows, source, device):
    import torch
    from torchvision.ops import box_iou
    model.eval()
    tp = fp = fn = 0
    with torch.inference_mode():
        for images, targets in batches(rows, source, device, False):
            for prediction, target in zip(model(images), targets):
                truth = target["boxes"].cpu()
                boxes = prediction["boxes"][prediction["scores"] >= 0.5].cpu()
                overlaps = box_iou(boxes, truth)
                used = set()
                for row in overlaps:
                    candidates = [i for i in range(len(truth)) if i not in used and row[i] >= 0.5]
                    if candidates:
                        used.add(max(candidates, key=lambda i: float(row[i])))
                    else:
                        fp += 1
                tp += len(used)
                fn += len(truth)-len(used)
    return dict(precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), tp=tp, fp=fp, fn=fn)


def train(groups, source, out, epochs, device):
    import torch
    from .carton_model import build, restore, FORMAT
    random.seed(42)
    torch.manual_seed(42)
    print(f"Training on {device}. First run downloads pretrained weights.", flush=True)
    model = build().to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=0.002, momentum=0.9, weight_decay=0.0005)
    out.mkdir(parents=True, exist_ok=True)
    best = -1
    path = out / "best.pth"
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        model.backbone.eval()
        for step, (images, targets) in enumerate(batches(groups["train"], source, device, True), 1):
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise ValueError("Non-finite loss. Check labels before retrying.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                print(f"Epoch {epoch}/{epochs} batch {step}/{(len(groups['train'])+1)//2} loss {loss.item():.4f}", flush=True)
        metrics = evaluate(model, groups["validation"], source, device)
        history.append(metrics)
        print(f"Epoch {epoch} validation: {metrics}", flush=True)
        if metrics["f1"] >= best:
            best = metrics["f1"]
            temp = out / "best.tmp"
            torch.save(dict(format=FORMAT, epoch=epoch, state=model.state_dict()), temp)
            temp.replace(path)
            atomic_save(out / "split.json", {k: [n for n, _ in v] for k, v in groups.items()})
            print(f"Saved {path}", flush=True)
    test = evaluate(restore(path).to(device), groups["test"], source, device)
    atomic_save(out / "metrics.json", dict(validation=history, test=test))
    print("Held-out test:", test)
    if best == 0:
        print("No correct validation detections at this threshold. Inspect labels and predictions.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Validate labels without training")
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("Use a positive epoch count.")
    try:
        data = Dataset()
        records = read_data(data)
        groups = split(records)
        print(f"Photos: {len(records)} | Boxes: {sum(len(b) for _, b in records)} | Empty: {sum(not b for _, b in records)}")
        print("Split:", {k: len(v) for k, v in groups.items()})
        if args.check:
            print("Dataset check passed.")
            return
        import torch
        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        train(groups, data.source, Path("models/carton"), args.epochs, device)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        cli.exit(1, f"Training stopped: {exc}\n")


if __name__ == "__main__":
    main()
