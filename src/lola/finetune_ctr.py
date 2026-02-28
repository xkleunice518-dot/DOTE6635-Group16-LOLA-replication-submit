from __future__ import annotations

import argparse
import inspect
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

from .metrics import significance_test_one_news, winner_accuracy_from_long_df
from .utils import ensure_dir, set_global_seed


@dataclass
class Standardizer:
    mean: float
    std: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


def _load_train_test_csvs(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test CSVs (prefer code_dataset/LoRA_CTR_*.csv)."""
    data_dir = Path(data_dir)
    train_path = data_dir / "code_dataset" / "LoRA_CTR_train.csv"
    test_path = data_dir / "code_dataset" / "LoRA_CTR_test.csv"

    if not train_path.exists():
        train_path = data_dir / "train.csv"
    if not test_path.exists():
        test_path = data_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Cannot find train/test CSVs under {data_dir}. "
            "Expected either code_dataset/LoRA_CTR_train.csv and code_dataset/LoRA_CTR_test.csv "
            "or train.csv and test.csv."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def build_dataset_dict(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[DatasetDict, Standardizer, list[int], pd.DataFrame, pd.DataFrame]:
    """Clean dataframes, standardize labels, build HF DatasetDict.

    Returns:
        (datasets, scaler, significant_test_ids, train_df_clean, test_df_clean)
    """
    keep_cols = ["test_id", "headline", "CTR", "impressions", "clicks"]

    train_df_clean = train_df[keep_cols].dropna().copy()
    test_df_clean = test_df[keep_cols].dropna().copy()

    # Deterministic row order for reproducibility (stable across pandas versions)
    train_df_clean = train_df_clean.reset_index(drop=True)
    test_df_clean = test_df_clean.reset_index(drop=True)

    # Standardize labels using train mean/std (matches common practice in this repo)
    mean = float(train_df_clean["CTR"].mean())
    std = float(train_df_clean["CTR"].std())
    if std <= 0:
        raise ValueError("Train CTR std is non-positive; cannot standardize.")

    scaler = Standardizer(mean=mean, std=std)
    train_df_clean["labels"] = (train_df_clean["CTR"] - mean) / std
    test_df_clean["labels"] = (test_df_clean["CTR"] - mean) / std

    # Identify significant test_ids on the test split
    significant_test_ids: list[int] = []
    for tid, g in test_df_clean.groupby("test_id"):
        impressions = g["impressions"].to_list()
        clicks = g["clicks"].to_list()
        ctrs = g["CTR"].to_list()
        if significance_test_one_news(impressions, clicks, ctrs):
            significant_test_ids.append(int(tid))

    data = DatasetDict(
        {
            "train": Dataset.from_pandas(train_df_clean, preserve_index=False),
            "test": Dataset.from_pandas(test_df_clean, preserve_index=False),
        }
    )
    return data, scaler, significant_test_ids, train_df_clean, test_df_clean


def tokenize_dataset(data: DatasetDict, tokenizer) -> DatasetDict:
    def preprocess_function(examples):
        return tokenizer(examples["headline"], truncation=True)

    return data.map(preprocess_function, batched=True)


def _as_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def mse(preds: np.ndarray, labels: np.ndarray) -> float:
    preds = _as_numpy(preds).astype(float)
    labels = _as_numpy(labels).astype(float)
    return float(np.mean((preds - labels) ** 2))


def compute_metrics(eval_pred) -> dict:
    """Compatibility-safe compute_metrics for Trainer (optional)."""
    # transformers may pass EvalPrediction or a (preds, labels) tuple
    if hasattr(eval_pred, "predictions"):
        preds = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        preds, labels = eval_pred

    preds = _as_numpy(preds)

    # allow preds shape (N,) or (N,1)

    if getattr(preds, 'ndim', 0) > 1:

        if preds.shape[-1] == 1:

            preds = preds.squeeze(-1)

        else:

            raise ValueError(f"Unexpected preds shape {preds.shape}; expected (N,) or (N,1) for regression")

    else:

        preds = preds.reshape(-1)
    labels = _as_numpy(labels)
    # allow labels shape (N,) or (N,1)
    if getattr(labels, 'ndim', 0) > 1:
        if labels.shape[-1] == 1:
            labels = labels.squeeze(-1)
        else:
            raise ValueError(f"Unexpected labels shape {labels.shape}; expected (N,) or (N,1)")
    else:
        labels = labels.reshape(-1)
    return {"mse": mse(preds, labels)}


def evaluate_winner_accuracy(
    tokenized_split: Dataset,
    preds_std: np.ndarray,
    scaler: Standardizer,
    subset_test_ids: Optional[set[int]] = None,
) -> float:
    df = pd.DataFrame(
        {
            "test_id": tokenized_split["test_id"],
            "real_CTR": tokenized_split["CTR"],
            "pred_CTR": scaler.inverse(preds_std),
        }
    )
    if subset_test_ids is not None:
        df = df[df["test_id"].isin(subset_test_ids)].copy()
    return winner_accuracy_from_long_df(df, true_col="real_CTR", pred_col="pred_CTR")


class EpochEndEvalCallback(TrainerCallback):
    """Evaluate train + test at epoch boundaries to reproduce Figure-4-style logs."""

    def __init__(
        self,
        trainer: Trainer,
        tokenized_train: Dataset,
        tokenized_test: Dataset,
        scaler: Standardizer,
        significant_test_ids: list[int],
        log_store: dict,
    ):
        self.trainer = trainer
        self.tokenized_train = tokenized_train
        self.tokenized_test = tokenized_test
        self.scaler = scaler
        self.significant_test_ids = set(significant_test_ids)
        self.log_store = log_store

    def _eval_split(self, split: Dataset) -> tuple[float, float, float]:
        out = self.trainer.predict(split)
        preds_std = _as_numpy(out.predictions)
        # allow preds_std shape (N,) or (N,1)
        if getattr(preds_std, 'ndim', 0) > 1:
            if preds_std.shape[-1] == 1:
                preds_std = preds_std.squeeze(-1)
            else:
                raise ValueError('Unexpected preds_std shape %s; expected (N,) or (N,1)' % (preds_std.shape,))
        else:
            preds_std = preds_std.reshape(-1)
        labels = _as_numpy(split["labels"]).astype(float)
        loss = mse(preds_std, labels)
        acc_all = evaluate_winner_accuracy(split, preds_std, self.scaler, subset_test_ids=None)
        acc_sig = evaluate_winner_accuracy(split, preds_std, self.scaler, subset_test_ids=self.significant_test_ids)
        return loss, acc_all, acc_sig

    def on_train_begin(self, args, state, control, **kwargs):
        # epoch 0 evaluation (before training)
        train_loss, train_acc_all, _ = self._eval_split(self.tokenized_train)
        test_loss, test_acc_all, test_acc_sig = self._eval_split(self.tokenized_test)

        self.log_store["epoch_rec"].append(0)
        self.log_store["global_step_rec"].append(0)
        self.log_store["train_loss_rec"].append(train_loss)
        self.log_store["test_loss_rec"].append(test_loss)
        self.log_store["train_accuracy_rec"].append(train_acc_all)
        self.log_store["test_accuracy_rec_all"].append(test_acc_all)
        self.log_store["test_accuracy_rec_significant"].append(test_acc_sig)

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch)) if state.epoch is not None else len(self.log_store["epoch_rec"])
        train_loss, train_acc_all, _ = self._eval_split(self.tokenized_train)
        test_loss, test_acc_all, test_acc_sig = self._eval_split(self.tokenized_test)

        self.log_store["epoch_rec"].append(epoch)
        self.log_store["global_step_rec"].append(int(state.global_step))
        self.log_store["train_loss_rec"].append(train_loss)
        self.log_store["test_loss_rec"].append(test_loss)
        self.log_store["train_accuracy_rec"].append(train_acc_all)
        self.log_store["test_accuracy_rec_all"].append(test_acc_all)
        self.log_store["test_accuracy_rec_significant"].append(test_acc_sig)


def _training_args(**kwargs) -> TrainingArguments:
    """Create TrainingArguments compatible with old/new transformers.

    transformers has renamed some arguments across versions (e.g., evaluation_strategy -> eval_strategy).
    This helper tries the provided kwargs first, then falls back to common aliases.
    """
    # Disable reporting by default; accept both older/newer formats
    if kwargs.get("report_to") == "none":
        kwargs["report_to"] = []

    try:
        return TrainingArguments(**kwargs)
    except TypeError as e:
        msg = str(e)

        # Alias: eval_strategy <-> evaluation_strategy
        if "unexpected keyword argument" in msg:
            if "eval_strategy" in msg and "eval_strategy" in kwargs:
                kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
                return TrainingArguments(**kwargs)
            if "evaluation_strategy" in msg and "evaluation_strategy" in kwargs:
                kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
                return TrainingArguments(**kwargs)

        raise


def finetune_llama3_lora(
    model_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    lr: float = 2e-5,
    train_batch_size: int = 16,
    eval_batch_size: int = 16,
    weight_decay: float = 0.05,
    grad_accum_steps: int = 1,
    seed: int = 42,
    fp16: bool = True,
    use_4bit: bool = False,
) -> dict:
    """Fine-tune Llama-3-8B with LoRA for CTR regression + log Figure-4 curves."""
    set_global_seed(seed)
    # Mixed precision: prefer BF16 on Ampere+ (A100) to avoid FP16 GradScaler/unscale issues
    use_bf16 = fp16 and torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    use_fp16 = fp16 and (not use_bf16)

    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "logs")
    ensure_dir(output_dir / "model")

    train_df_raw, test_df_raw = _load_train_test_csvs(data_dir)
    data, scaler, significant_test_ids, train_df, test_df = build_dataset_dict(train_df_raw, test_df_raw)

    # Tokenizer (offline)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    tokenized = tokenize_dataset(data, tokenizer)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Model (offline)
    quantization_config = None
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            )
        except Exception as e:
            raise RuntimeError("use_4bit=True requires bitsandbytes + BitsAndBytesConfig.") from e

    mp_kwargs = dict(
        num_labels=1,
        local_files_only=True,
    )

    # Prefer loading directly onto GPU when available.
    if torch.cuda.is_available():
        mp_kwargs["device_map"] = "auto"

    # Quantization (optional)
    if quantization_config is not None:
        mp_kwargs["quantization_config"] = quantization_config

    # Prefer new keyword "dtype" (newer transformers); fall back if needed.
    if fp16:
        mp_kwargs["dtype"] = torch.float16

    try:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path), **mp_kwargs)
    except TypeError as e:
        # Fall back: dtype -> torch_dtype (older transformers)
        if "dtype" in mp_kwargs:
            mp_kwargs["torch_dtype"] = mp_kwargs.pop("dtype")

        # Some older versions may not support device_map
        if "device_map" in mp_kwargs and "device_map" in str(e):
            mp_kwargs.pop("device_map", None)

        model = AutoModelForSequenceClassification.from_pretrained(str(model_path), **mp_kwargs)
    model.config.pad_token_id = model.config.eos_token_id
    model.config.problem_type = "regression"

    # LoRA config (match paper package defaults)
    lora_config = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.3,
        bias="none",
        task_type=TaskType.SEQ_CLS,  # important: avoid generation-only hooks
        modules_to_save=["score"],   # keep regression head trainable + saved
    )

    # If quantized, make model trainable for k-bit + LoRA
    if use_4bit:
        try:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
        except Exception:
            # If unavailable in older peft, continue; training may still work depending on setup.
            pass

    model = get_peft_model(model, lora_config)

    training_args = _training_args(
        output_dir=str(output_dir / "model"),
        learning_rate=lr,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        fp16=use_fp16,
        bf16=use_bf16,
        # We do our own evaluation/logging via callback (Figure 4)
        eval_strategy="no",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=False,
        logging_strategy="epoch",
        report_to=[],
        remove_unused_columns=True,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=data_collator,
        # Optional: only used if you enable evaluation in TrainingArguments.
        compute_metrics=compute_metrics,
    )

    # Newer transformers uses processing_class, older uses tokenizer
    try:
        trainer = Trainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = Trainer(**trainer_kwargs, tokenizer=tokenizer)

    log_store = {
        "train_loss_rec": [],
        "test_loss_rec": [],
        "train_accuracy_rec": [],
        "test_accuracy_rec_all": [],
        "test_accuracy_rec_significant": [],
        "epoch_rec": [],
        "global_step_rec": [],
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "significant_test_ids": significant_test_ids,
    }

    callback = EpochEndEvalCallback(
        trainer=trainer,
        tokenized_train=tokenized["train"],
        tokenized_test=tokenized["test"],
        scaler=scaler,
        significant_test_ids=significant_test_ids,
        log_store=log_store,
    )
    trainer.add_callback(callback)

    trainer.train()

    # Save adapter + tokenizer
    model.save_pretrained(str(output_dir / "model"))
    tokenizer.save_pretrained(str(output_dir / "model"))

    # Save log
    with open(output_dir / "logs" / "train_log.pkl", "wb") as f:
        pickle.dump(log_store, f)

    # Save predictions on test set (IMPORTANT: preserve row alignment)
    pred_out = trainer.predict(tokenized["test"])
    preds_std = _as_numpy(pred_out.predictions)
    # allow preds_std shape (N,) or (N,1)
    if getattr(preds_std, 'ndim', 0) > 1:
        if preds_std.shape[-1] == 1:
            preds_std = preds_std.squeeze(-1)
        else:
            raise ValueError('Unexpected preds_std shape %s; expected (N,) or (N,1)' % (preds_std.shape,))
    else:
        preds_std = preds_std.reshape(-1)
    preds_ctr = scaler.inverse(preds_std)

    pred_df = test_df.reset_index(drop=True).copy()
    pred_df["pred_CTR"] = preds_ctr
    pred_df.rename(columns={"CTR": "real_CTR"}, inplace=True)
    pred_df = pred_df.sort_values(["test_id"]).reset_index(drop=True)

    pred_df.to_csv(output_dir / "predictions_test.csv", index=False)

    return log_store


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--train_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--use_4bit", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    finetune_llama3_lora(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        fp16=not args.no_fp16,
        use_4bit=args.use_4bit,
    )


if __name__ == "__main__":
    main()
