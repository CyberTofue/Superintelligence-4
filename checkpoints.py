import json
import os
import torch

FORMAT = "reasoning-lm-checkpoint-v1"
TOKENIZER_NAME = "microsoft/Phi-3-mini-4k-instruct"
STAGES = ("pretrain", "longctx", "sft", "opd", "grpo")


def stage_paths(cfg, stage: str) -> tuple[str, str, str]:
    latest = {
        "pretrain": cfg.pretrain_output,
        "longctx": cfg.longctx_output,
        "sft": cfg.sft_output,
        "opd": cfg.opd_output,
        "grpo": cfg.grpo_output,
    }[stage]
    directory = os.path.dirname(latest) or os.path.join(cfg.ckpt_dir, stage)
    return latest, os.path.join(directory, "best.pt"), os.path.join(directory, "status.json")


def stage_handoff_path(cfg, stage: str) -> str:
    latest, best, _ = stage_paths(cfg, stage)
    return best if os.path.exists(best) else latest


def build_payload(cfg, stage: str, step: int, model, *, complete: bool = False, metrics: dict | None = None, **extra) -> dict:
    payload = {
        "format": FORMAT,
        "stage": stage,
        "step": int(step),
        "complete": bool(complete),
        "model_class": "model.Model",
        "tokenizer": TOKENIZER_NAME,
        "config": vars(cfg).copy(),
        "metrics": dict(metrics or {}),
        "model": model.state_dict(),
    }
    payload.update(extra)
    return payload


def save_payload(path: str, payload: dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def read_status(cfg, stage: str) -> dict:
    _, _, status_path = stage_paths(cfg, stage)
    if not os.path.exists(status_path):
        return {}
    try:
        with open(status_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_status(cfg, stage: str, *, complete: bool, step: int, metric_name: str | None = None, latest_metric=None, best_metric=None) -> None:
    latest, best, status_path = stage_paths(cfg, stage)
    parent = os.path.dirname(status_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = {
        "stage": stage,
        "complete": bool(complete),
        "step": int(step),
        "metric_name": metric_name,
        "latest_metric": latest_metric,
        "best_metric": best_metric,
        "latest": latest,
        "best": best,
    }
    tmp_path = f"{status_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, status_path)


def stage_complete(cfg, stage: str) -> bool:
    latest, _, status_path = stage_paths(cfg, stage)
    if not os.path.exists(latest) or not os.path.exists(status_path):
        return False
    return bool(read_status(cfg, stage).get("complete"))

