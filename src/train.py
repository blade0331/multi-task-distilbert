import os

import torch
from torch.utils.data import DataLoader
import mlflow
import mlflow.pytorch
from dataset import LongDocDataset
from collate import collate_longdoc
from model import LongDocClassifier, get_device, save_checkpoint
from config import LongDocConfig
from sklearn.metrics import accuracy_score, roc_auc_score

import pandas as pd
from typing import List
from sklearn.model_selection import train_test_split

import warnings

warnings.filterwarnings("ignore")


def build_dataset(df: pd.DataFrame):
    train = pd.DataFrame()
    test = pd.DataFrame()
    val = pd.DataFrame()

    for i in [1, 2, 3]:
        df_ = df[["Text", i]].head(20)
        df_.columns = ["Text", "Label"]
        df_["TaskId"] = i
        train_, test_ = train_test_split(df_, test_size=0.2, stratify=df_["Label"])
        train_, val_ = train_test_split(train_, test_size=0.2, stratify=train_["Label"])
        train = pd.concat([train_, train])
        test = pd.concat([test_, test])
        val = pd.concat([val_, val])

    return train.dropna(), test.dropna(), val.dropna()


def evaluate(model, dataloader, loss_fn):
    """Loss over the whole dataloader, plus accuracy and AUC per task."""
    model.eval()
    logits, labels, tasks = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            out = model(batch)
            logits.append(out["logits"].cpu())
            labels.append(out["labels"].cpu())
            tasks.append(batch["task_ids"])

    logits, labels, tasks = torch.cat(logits), torch.cat(labels), torch.cat(tasks)
    probs = torch.sigmoid(logits)
    metrics = {"val_loss": loss_fn(logits, labels).item()}

    for task_id in tasks.unique().tolist():
        y_true = labels[tasks == task_id].numpy()
        y_prob = probs[tasks == task_id].numpy()

        metrics[f"val_acc_task_{task_id}"] = accuracy_score(y_true, y_prob >= 0.5)
        # AUC is undefined when only one class is present
        if len(set(y_true)) == 2:
            metrics[f"val_auc_task_{task_id}"] = roc_auc_score(y_true, y_prob)

    return metrics


def main():
    df = pd.read_excel("data/Dataset.xlsx")

    train, test, val = build_dataset(df)

    train_texts, train_labels, train_task_ids = (
        train["Text"].tolist(),
        train["Label"].tolist(),
        train["TaskId"].tolist(),
    )
    test_texts, test_labels, test_task_ids = (
        test["Text"].tolist(),
        test["Label"].tolist(),
        test["TaskId"].tolist(),
    )
    val_texts, val_labels, val_task_ids = (
        val["Text"].tolist(),
        val["Label"].tolist(),
        val["TaskId"].tolist(),
    )

    config = LongDocConfig()

    train_dataset = LongDocDataset(train_texts, train_labels, train_task_ids)
    test_dataset = LongDocDataset(test_texts, test_labels, test_task_ids)
    val_dataset = LongDocDataset(val_texts, val_labels, val_task_ids)

    train_dataloader = DataLoader(train_dataset, batch_size=2, collate_fn=collate_longdoc)
    test_dataloader = DataLoader(test_dataset, batch_size=2, collate_fn=collate_longdoc)
    val_dataloader = DataLoader(val_dataset, batch_size=2, collate_fn=collate_longdoc)

    # Keep local runs out of experiments/mlflow.db, which is tracked in git
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///experiments/mlflow_local.db")
    mlflow.set_experiment("longdoc_multitask_classifier")

    device = get_device()
    print(f"device: {device}")

    task_ids = [1, 2, 3]
    model = LongDocClassifier(config, task_ids=task_ids).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    with mlflow.start_run():
        mlflow.log_params(config.__dict__)

        step = 0
        for epoch in range(config.epochs):
            model.train()

            for batch in train_dataloader:
                out = model(batch)
                loss = loss_fn(out["logits"], out["labels"])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                mlflow.log_metric("train_loss", loss.item(), step=step)
                step += 1

            val_metrics = evaluate(model, val_dataloader, loss_fn)
            mlflow.log_metrics(val_metrics, step=step)
            print(f"epoch {epoch + 1}/{config.epochs}: {val_metrics}")

        save_checkpoint(model, config, task_ids, config.checkpoint_path)
        print(f"saved {config.checkpoint_path}")


if __name__ == "__main__":
    main()
