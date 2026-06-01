# ============================================================
#  WandB Post-Training Integration Guide
#  Gemma-1B Finetune LLMOps Pipeline
# ============================================================

# Why WandB instead of MLflow?
#
# For LLM projects, WandB offers:
#   - Native prompt/completion logging with rich UI
#   - Model Registry with lineage to training runs
#   - Artifact versioning (models, datasets, configs)
#   - W&B Tables for eval result comparison
#   - No self-hosting complexity (cloud SaaS or local server)
#
# This guide covers integration at every stage of the pipeline.

import os
import json
from pathlib import Path
import wandb
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── 0. Setup ─────────────────────────────────────────────────────────────────

WANDB_PROJECT = os.getenv("WANDB_PROJECT", "gemma-finetune")
WANDB_ENTITY  = os.getenv("WANDB_ENTITY",  "your-entity")   # org or username
MINIO_BUCKET  = os.getenv("MINIO_BUCKET",  "models")
MODEL_NAME    = "gemma-1b-finetune"

# Initialize once at the start of your training script:
# wandb.init(
#     project=WANDB_PROJECT,
#     entity=WANDB_ENTITY,
#     config={
#         "model": "google/gemma-3-1b-it",
#         "dataset": "tool-call-60k",
#         "lr": 2e-4,
#         "epochs": 3,
#         "batch_size": 4,
#     },
#     tags=["gemma", "finetune", "tool-call"],
# )

# ── 1. Log Training Metrics (inside your train loop) ─────────────────────────

def log_training_step(step, loss, lr, grad_norm=None):
    """Call this every N steps inside your train loop."""
    metrics = {"train/loss": loss, "train/lr": lr, "train/step": step}
    if grad_norm is not None:
        metrics["train/grad_norm"] = grad_norm
    wandb.log(metrics, step=step)


def log_eval_results(step, eval_loss, eval_accuracy=None):
    """Call at the end of each eval epoch."""
    metrics = {"eval/loss": eval_loss}
    if eval_accuracy:
        metrics["eval/accuracy"] = eval_accuracy
    wandb.log(metrics, step=step)


# ── 2. Log Model Artifact + MinIO Location ───────────────────────────────────

def log_model_artifact(
    model_local_path: str,
    minio_bucket: str = MINIO_BUCKET,
    model_prefix: str = MODEL_NAME,
    metadata: dict = None,
):
    """
    Log the fine-tuned model as a WandB artifact with a reference to MinIO.

    This creates a 'lineage' record without uploading the multi-GB files
    to WandB servers — instead WandB stores a reference URI.
    """
    artifact = wandb.Artifact(
        name=MODEL_NAME,
        type="model",
        description="Gemma-3 1B finetuned on tool-call dataset via Unsloth",
        metadata=metadata or {
            "base_model": "google/gemma-3-1b-it",
            "framework": "unsloth",
            "minio_bucket": minio_bucket,
            "minio_prefix": model_prefix,
            "minio_endpoint": os.getenv("MINIO_ENDPOINT_PUBLIC", "localhost:9100"),
            "full_s3_path": f"s3://{minio_bucket}/{model_prefix}/",
        },
    )

    # Option A: reference-style (no upload, just tracks the path)
    artifact.add_reference(
        f"s3://{minio_bucket}/{model_prefix}/",
        name="model",
        checksum=False,   # set True to verify integrity (slower)
    )

    # Option B: upload small files (config, tokenizer) and reference large weights
    config_dir = Path(model_local_path)
    for small_file in ["config.json", "tokenizer_config.json", "special_tokens_map.json"]:
        fpath = config_dir / small_file
        if fpath.exists():
            artifact.add_file(str(fpath), name=small_file)

    wandb.log_artifact(artifact)
    print(f"[WandB] Model artifact logged: {MODEL_NAME}")
    return artifact


# ── 3. Register Model in WandB Model Registry ────────────────────────────────

def register_model(artifact, alias: str = "production"):
    """
    Link the artifact to the Model Registry.
    Run this after evaluations pass your quality gate.
    """
    # This links artifact to the registry collection
    artifact.link(f"{WANDB_ENTITY}/model-registry/{MODEL_NAME}", aliases=[alias])
    print(f"[WandB] Model registered with alias: {alias}")


# ── 4. Log Evaluation Results as WandB Table ─────────────────────────────────

def log_eval_table(results: list[dict]):
    """
    Log a structured table of eval results.
    Each dict should have: prompt, expected, generated, score
    """
    table = wandb.Table(
        columns=["prompt", "expected", "generated", "score", "latency_ms"]
    )
    for r in results:
        table.add_data(
            r.get("prompt", ""),
            r.get("expected", ""),
            r.get("generated", ""),
            r.get("score", 0.0),
            r.get("latency_ms", 0.0),
        )
    wandb.log({"eval/results_table": table})


# ── 5. End-to-End Example ────────────────────────────────────────────────────

def full_training_with_wandb_example():
    """
    Pseudocode showing how to integrate WandB into your training script.
    Adapt to your actual Unsloth / HuggingFace Trainer loop.
    """
    run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        config={
            "model_id": "google/gemma-3-1b-it",
            "dataset": "tool-call",
            "epochs": 3,
            "lr": 2e-4,
            "lora_r": 16,
        },
        tags=["gemma3", "1b", "tool-call", "unsloth"],
    )

    # ... your training loop ...
    # log_training_step(step, loss, lr)
    # log_eval_results(step, eval_loss)

    # After training completes:
    artifact = log_model_artifact(
        model_local_path="../gemma-1b-finetune",
        metadata={"wandb_run_id": run.id, "wandb_run_url": run.url},
    )

    # Run your evals then register if passing quality gate
    # results = run_evals()
    # log_eval_table(results)
    # if avg_score > 0.85:
    #     register_model(artifact, alias="production")

    wandb.finish()
    print("[WandB] Training run completed and logged.")
