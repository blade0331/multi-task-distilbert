from dataclasses import asdict

import torch
import torch.nn as nn
from transformers import DistilBertModel
from peft import LoraConfig, get_peft_model, TaskType
from config import LongDocConfig


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scorer = nn.Linear(dim, 1)

    def forward(self, x):
        scores = self.scorer(x).squeeze(-1)
        scores = scores - scores.max()
        weights = torch.softmax(scores, dim=0)
        return torch.sum(weights.unsqueeze(-1) * x, dim=0)


class LongDocClassifier(nn.Module):
    def __init__(self, config: LongDocConfig, task_ids):
        super().__init__()
        base_encoder = DistilBertModel.from_pretrained(config.base_model_name)

        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_lin", "k_lin", "v_lin", "lin1", "lin2"],
        )

        self.encoder = get_peft_model(base_encoder, lora_config)
        self.shared = nn.Sequential(
            nn.Linear(config.hidden_dim, config.shared_dim),
            nn.LayerNorm(config.shared_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.shared_dim, config.shared_dim // 2),
            nn.GELU(),
        )
        self.pooler = AttentionPooling(config.shared_dim // 2)
        self.task_heads = nn.ModuleDict(
            {str(t): nn.Linear(config.shared_dim // 2, 1) for t in task_ids}
        )

    def forward(self, batch):
        device = next(self.parameters()).device

        input_ids = torch.nn.utils.rnn.pad_sequence(
            batch["input_ids"], batch_first=True
        ).to(device)
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            batch["attention_mask"], batch_first=True
        ).to(device)

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embs = outputs.last_hidden_state[:, 0, :]
        cls_embs = self.shared(cls_embs)

        docs, offset = [], 0
        for n in batch["chunk_counts"]:
            docs.append(self.pooler(cls_embs[offset : offset + n]))
            offset += n

        docs = torch.stack(docs)
        logits = []
        for i, tid in enumerate(batch["task_ids"]):
            logits.append(self.task_heads[str(int(tid))](docs[i]))

        return {
            "logits": torch.stack(logits).squeeze(-1),
            "labels": batch["labels"].to(device),
        }


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, config: LongDocConfig, task_ids, path):
    """Save only the trained weights; the frozen base encoder is re-downloaded on load."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {n: t.cpu() for n, t in model.state_dict().items() if n in trainable}
    torch.save(
        {"config": asdict(config), "task_ids": list(task_ids), "state_dict": state},
        path,
    )


def load_checkpoint(path, device=None):
    """Return (model, task_ids) with the model in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LongDocClassifier(LongDocConfig(**ckpt["config"]), ckpt["task_ids"])

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if trainable != set(ckpt["state_dict"]):
        raise ValueError(f"{path} does not match the current model; retrain it")
    model.load_state_dict(ckpt["state_dict"], strict=False)

    return model.to(device or get_device()).eval(), ckpt["task_ids"]
