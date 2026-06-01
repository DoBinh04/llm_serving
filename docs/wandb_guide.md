# WandB Model Registry Guide
## LLM Project Integration (Alternative to MLflow)

---

## Why WandB over MLflow for LLM Projects?

| Feature | WandB | MLflow |
|---------|-------|--------|
| LLM prompt/completion logging | ✅ Native Tables | ⚠️ Plugin only |
| Model Registry (SaaS, no ops) | ✅ Cloud + local | Self-host req. |
| Artifact lineage graph | ✅ Visual DAG | Basic |
| Fine-grained artifact refs (e.g. MinIO S3) | ✅ `add_reference` | Partial |
| Sweep / HPO | ✅ Sweeps | ⚠️ Limited |
| LLM eval / leaderboards | ✅ W&B Weave | ❌ |
| Cost | Free for individuals | Free (open-source) |

---

## 1. Installation

```bash
pip install wandb
wandb login   # enter your API key from https://wandb.ai/authorize
```

Set env vars (add to your `.bashrc` or `.env`):
```bash
export WANDB_API_KEY=your_key_here
export WANDB_PROJECT=gemma-finetune
export WANDB_ENTITY=your-username-or-org
```

---

## 2. Integrating into Your Training Script

Add these three calls around your training loop:

```python
import wandb

# ① Before training
wandb.init(
    project="gemma-finetune",
    config={
        "model":   "google/gemma-3-1b-it",
        "dataset": "tool-call-60k",
        "lr":      2e-4,
        "lora_r":  16,
        "epochs":  3,
    },
    tags=["gemma3", "1b", "unsloth", "tool-call"],
)

# ② Inside training loop (called every step or every N steps)
wandb.log({
    "train/loss":     loss.item(),
    "train/lr":       scheduler.get_last_lr()[0],
    "train/grad_norm": grad_norm,
}, step=global_step)

# ③ After training
wandb.finish()
```

### HuggingFace Trainer integration (auto)

If using `transformers.Trainer`, just set:
```python
from transformers import TrainingArguments

args = TrainingArguments(
    ...
    report_to="wandb",          # enables auto logging
    run_name="gemma-1b-tool-call-v1",
)
```

---

## 3. Logging Model Artifact with MinIO Reference

After training, link your model to MinIO **without uploading weights to WandB**:

```python
artifact = wandb.Artifact(
    name="gemma-1b-finetune",
    type="model",
    metadata={
        "base_model":       "google/gemma-3-1b-it",
        "minio_bucket":     "models",
        "minio_prefix":     "gemma-1b-finetune",
        "minio_endpoint":   "localhost:9100",   # adjust to your host
        "full_s3_path":     "s3://models/gemma-1b-finetune/",
    },
)

# S3 reference — WandB stores the pointer, not the bytes
artifact.add_reference("s3://models/gemma-1b-finetune/", name="model-weights")

# Upload small config files for traceability
for f in ["config.json", "tokenizer_config.json"]:
    artifact.add_file(f"../gemma-1b-finetune/{f}", name=f)

wandb.log_artifact(artifact)
```

> **Note**: For `add_reference` with MinIO, set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_ENDPOINT_URL` so WandB's boto3 client points at your local MinIO:
> ```bash
> export AWS_ACCESS_KEY_ID=minioadmin
> export AWS_SECRET_ACCESS_KEY=minioadmin123
> export AWS_ENDPOINT_URL=http://localhost:9100
> ```

---

## 4. Model Registry — Promoting to Production

```python
# After passing eval quality gate:
artifact.link(
    f"{wandb_entity}/model-registry/gemma-1b-finetune",
    aliases=["production", "v1.0"],
)
```

From the WandB UI:
1. Go to **Model Registry** → your collection  
2. Click the version → **Deploy** or tag with `champion`  
3. View the **lineage graph** showing run → dataset → model artifact

---

## 5. Logging Eval Results as a Table

```python
table = wandb.Table(columns=["prompt", "expected", "generated", "score"])
for r in eval_results:
    table.add_data(r["prompt"], r["expected"], r["generated"], r["score"])

wandb.log({"eval/results": table})
```

View in the WandB UI as a sortable, filterable table — compare across runs.

---

## 6. Complete Post-Training Workflow

```
[Training Run]
    ↓  wandb.init()
    ↓  wandb.log(metrics each step)
    ↓  after training → log_artifact(model → MinIO ref)
    ↓  link to Model Registry
    ↓  wandb.finish()

[Offline Eval]
    ↓  pull artifact → download from MinIO
    ↓  run benchmark → log eval table
    ↓  promote alias: staging → production

[Serving]
    ↓  SGLang loads model from local mount / MinIO
    ↓  LiteLLM proxies with caching
    ↓  Prometheus + Grafana monitor serving metrics
```

---

## 7. WandB Dashboard Recommendations

| Panel | Metric |
|-------|--------|
| Training loss curve | `train/loss` over steps |
| Eval loss per epoch | `eval/loss` |
| LR schedule | `train/lr` |
| Grad norm | `train/grad_norm` |
| Throughput | `train/samples_per_second` |

---

## 8. Artifact Lineage in WandB

WandB automatically creates a lineage DAG:

```
Dataset artifact (xlam-60k JSONL in MinIO)
        ↓
Training Run (gemma-1b-tool-call-v1)
        ↓
Model artifact (gemma-1b-finetune → s3://models/gemma-1b-finetune/)
        ↓
Eval Run (benchmark results table)
        ↓
Model Registry (production alias)
```

View at: **Artifacts** tab → your model → **Graph** view

---

## 9. Using WandB for Online Serving Monitoring (Optional)

```python
import wandb

# Log inference traces
wandb.log({
    "inference/latency_ms": latency,
    "inference/tokens_per_sec": tps,
    "inference/prompt_tokens": p_tokens,
    "inference/completion_tokens": c_tokens,
})
```

> For production serving, prefer Prometheus + Grafana (already set up in this stack). Use WandB for training experiment tracking and model lineage.
