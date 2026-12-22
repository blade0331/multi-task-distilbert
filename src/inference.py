import os

import torch
from dataset import LongDocDataset
from collate import collate_longdoc
from model import load_checkpoint
from config import LongDocConfig


config = LongDocConfig()
if not os.path.exists(config.checkpoint_path):
    raise SystemExit(f"{config.checkpoint_path} not found; run src/train.py first")
model, task_ids = load_checkpoint(config.checkpoint_path)


sample = LongDocDataset(["finance risk document" * 100], [1], [task_ids[0]])[0]
batch = collate_longdoc([sample])


with torch.no_grad():
    out = model(batch)
    print(torch.sigmoid(out["logits"]))
