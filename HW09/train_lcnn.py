"""Train LCNN on ASVspoof LA. Select on development EER and report evaluation EER."""
import argparse
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from antispoof import LADataset, LCNN
from evaluate_lcnn import atomic_json, evaluate, write_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-real-batch", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(51)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    root = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home()/"master")
    archive = root/"datasets/ai/dls-speech-antispoof/LA.zip"
    files = Path(__file__).resolve().parent
    train = LADataset(archive, "train", random_crop=True)
    model = LCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    targets = np.asarray([item[1] for item in train.rows])
    frequency = torch.as_tensor(np.bincount(targets), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=frequency.sum() / (2 * frequency))
    if args.check_real_batch:
        genuine, spoof = [int(np.flatnonzero(targets == label)[0]) for label in (1, 0)]
        items = [train[i] for i in (genuine, spoof)]
        x = torch.stack([item[0] for item in items]).to(device)
        y = torch.tensor([item[1] for item in items], device=device)
        loss = loss_fn(model(x), y)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.features[0].weight.grad).all()
        evidence = dict(examples=[item[2] for item in items], labels=y.tolist(),
                        train_examples=len(train), feature_shape=list(x.shape), loss=float(loss.detach()))
        atomic_json(files/"real-batch-check.json", evidence)
        print(evidence, flush=True)
        return
    dev = LADataset(archive, "dev")
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    dev_loader = DataLoader(dev, batch_size=args.batch_size)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for n, (x, y, _) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            if n % 100 == 0:
                print(f"Epoch {epoch}: train {n}/{len(loader)}, loss={total/n:.4f}", flush=True)
        score, dev_scores = evaluate(model, dev_loader, device)
        history.append(dict(epoch=epoch, train_loss=total/len(loader), dev=score))
        print(history[-1], flush=True)
        if score["eer"] < best:
            best = score["eer"]
            checkpoint = files/"lcnn-best.tmp"
            torch.save(dict(model_state=model.state_dict(), epoch=epoch, dev=score), checkpoint)
            checkpoint.replace(files/"lcnn-best.pt")
            best_dev_scores = dev_scores
        atomic_json(files/"lcnn-history.json", history)
    selected = torch.load(files/"lcnn-best.pt", map_location=device, weights_only=True)
    model.load_state_dict(selected["model_state"])
    test_loader = DataLoader(LADataset(archive, "eval"), batch_size=args.batch_size)
    evaluation, eval_scores = evaluate(model, test_loader, device)
    score_dir = files/"lcnn-official-scores"
    score_dir.mkdir(exist_ok=False)
    write_scores(score_dir/"dev", best_dev_scores)
    write_scores(score_dir/"eval", eval_scores)
    report = dict(selected_epoch=selected["epoch"], dev=selected["dev"], evaluation=evaluation, raw_scores=score_dir.name)
    atomic_json(files/"lcnn-evaluation.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()

