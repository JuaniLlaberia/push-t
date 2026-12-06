from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import EvalConfig, _check_keys, resolve_path
from .data import get_episode_indices, load_metadata
from .split import split_episodes

MIXED_PRECISION = ("no", "bf16", "fp16")

@dataclass
class SmolVLATrainConfig:
    """
    SmolVLA fine-tuning configuration (configs/smolvla_lora.yaml). Separate from Config:
    training runs through lerobot-train, so only the settings it needs are here.

    Args:
        name: run name; outputs go to <output_dir>/<name>/.
        seed: seed of the train/val split (same split_episodes call as BC) and of lerobot-train.
        base_policy: pretrained policy on the Hub.
        dataset_repo_id: LeRobot dataset on the Hub.
        val_fraction: fraction of episodes held out (not trained on).
        rename_map: dataset key -> policy key (Push-T's single camera -> smolvla_base's camera1).
        chunk_size: actions predicted per call.
        n_action_steps: actions executed per predicted chunk (default at evaluation).
        steps: optimizer steps.
        batch_size: batch size.
        save_freq: checkpoint every N steps (and after the last one).
        log_freq: log every N steps.
        lr: peak learning rate.
        warmup_steps: linear warmup steps.
        decay_lr: final learning rate of the cosine decay (decays over all steps).
        lora: fine-tune with LoRA adapters. False uses SmolVLA's default recipe instead: the
            whole action expert and the state/action projections are trained, the VLM and
            vision encoder stay frozen; the lora_* and full_training_modules settings are ignored.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha (scaling = alpha / r).
        lora_target_modules: regex of the modules that get LoRA adapters.
        full_training_modules: module names trained fully (PEFT modules_to_save).
        mixed_precision: "no", "bf16" or "fp16".
        image_augmentation: LeRobot's default image augmentation.
        num_workers: DataLoader workers.
        eval: evaluation settings (same seeds as the BC runs).
        output_dir: root folder for runs.
    """

    name: str = "smolvla_lora"
    seed: int = 0
    base_policy: str = "lerobot/smolvla_base"
    dataset_repo_id: str = "lerobot/pusht"
    val_fraction: float = 0.1
    rename_map: dict[str, str] = field(default_factory=lambda: {"observation.image": "observation.images.camera1"})
    chunk_size: int = 16
    n_action_steps: int = 8
    steps: int = 20000
    batch_size: int = 32
    save_freq: int = 5000
    log_freq: int = 200
    lr: float = 1.0e-4
    warmup_steps: int = 1000
    decay_lr: float = 2.5e-6
    lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: str = (
        r"(model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj|model\.(action_time_mlp_in|action_time_mlp_out))"
    )
    full_training_modules: list[str] = field(default_factory=lambda: ["state_proj", "action_in_proj", "action_out_proj"])
    mixed_precision: str = "bf16"
    image_augmentation: bool = False
    num_workers: int = 4
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "runs"

    def __post_init__(self) -> None:
        if self.mixed_precision is False:  # unquoted `no` in YAML loads as False
            self.mixed_precision = "no"
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be in [1, chunk_size]")
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("steps and batch_size must be >= 1")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError("warmup_steps must be in [0, steps)")
        if self.mixed_precision not in MIXED_PRECISION:
            raise ValueError(f"mixed_precision must be one of {MIXED_PRECISION}, got {self.mixed_precision!r}")

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to plain Python types.

        Returns:
            Nested dict with the same structure as the YAML file.
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SmolVLATrainConfig":
        """
        Build a config from a dict, rejecting unknown keys.

        Args:
            d: dict with the YAML structure.
        Returns:
            The config.
        """
        d = dict(d)
        _check_keys(d, cls, "smolvla config")
        eval_d = d.pop("eval", None) or {}
        _check_keys(eval_d, EvalConfig, "eval")
        return cls(**d, eval=EvalConfig(**eval_d))

def load_smolvla_config(path: str | Path) -> SmolVLATrainConfig:
    """
    Load a SmolVLATrainConfig from YAML. Unknown keys raise a ValueError.

    Args:
        path: YAML file, e.g. configs/smolvla_lora.yaml.
    Returns:
        The config.
    """
    with open(resolve_path(path), encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return SmolVLATrainConfig.from_dict(raw)

def smolvla_run_dir(cfg: SmolVLATrainConfig) -> Path:
    """
    Run folder: <output_dir>/<name>. lerobot-train writes into its train/ subfolder.

    Args:
        cfg: SmolVLA config.
    Returns:
        Absolute path.
    """
    return resolve_path(cfg.output_dir) / cfg.name

def train_val_episodes(cfg: SmolVLATrainConfig) -> tuple[list[int], list[int]]:
    """
    Train/val episode split, computed exactly as for the BC runs.

    Args:
        cfg: SmolVLA config (dataset_repo_id, val_fraction, seed).
    Returns:
        (train_episodes, val_episodes).
    """
    episodes = get_episode_indices(load_metadata(cfg.dataset_repo_id))
    return split_episodes(episodes, cfg.val_fraction, seed=cfg.seed)

def dataset_task(repo_id: str = "lerobot/pusht") -> str:
    """
    The language instruction of a single-task dataset.

    Args:
        repo_id: dataset on the Hub.
    Returns:
        The task string.
    """
    tasks = list(load_metadata(repo_id).tasks.index)
    if len(tasks) != 1:
        raise ValueError(f"{repo_id}: expected a single task, got {tasks}")
    return str(tasks[0])

def local_base_policy(repo_id: str) -> str:
    """
    Download a Hub policy and return its local folder.

    Needed on Windows only: lerobot 0.7.0 turns --policy.path into a Path, so a Hub id becomes
    "lerobot\\smolvla_base", which the Hub rejects. A local folder avoids the conversion.

    Args:
        repo_id: policy on the Hub.
    Returns:
        Local snapshot folder (in the Hugging Face cache).
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors"])

def latest_checkpoint(train_dir: str | Path) -> Path:
    """
    Newest complete checkpoint of a lerobot-train run.

    Used instead of LeRobot's checkpoints/last symlink, which does not survive a copy to
    Google Drive (no symlinks there) or a run on Windows without Developer Mode. A checkpoint
    counts as complete when both its policy config and its training step were written, so a
    checkpoint cut off by a disconnect is skipped.

    Args:
        train_dir: the run's train/ folder (lerobot-train --output_dir).
    Returns:
        The step folder, e.g. <train_dir>/checkpoints/010000.
    """
    ckpts = Path(train_dir) / "checkpoints"
    complete = [
        d for d in ckpts.glob("[0-9]*")
        if (d / "pretrained_model" / "train_config.json").exists()
        and (d / "training_state" / "training_step.json").exists()
    ]
    if not complete:
        raise FileNotFoundError(f"no complete checkpoint in {ckpts}")
    return max(complete, key=lambda d: int(d.name))

def build_train_command(
    cfg: SmolVLATrainConfig,
    train_episodes: list[int],
    steps: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    resume: bool = False,
) -> list[str]:
    """
    lerobot-train command line for a config.

    Args:
        cfg: SmolVLA config.
        train_episodes: episodes to train on.
        steps: override cfg.steps (timing and smoke runs; the LR schedule follows).
        batch_size: override cfg.batch_size.
        device: policy device (None = smolvla_base's "cuda", which LeRobot replaces with the
            best available device).
        resume: resume from the newest complete checkpoint in the run's train/ folder.
    Returns:
        Arguments for subprocess.run.
    """
    steps = cfg.steps if steps is None else steps
    batch_size = cfg.batch_size if batch_size is None else batch_size
    out = smolvla_run_dir(cfg) / "train"
    warmup = min(cfg.warmup_steps, max(steps - 1, 0))
    episodes = "[" + ",".join(str(int(e)) for e in sorted(train_episodes)) + "]"
    full_training = "[" + ",".join(cfg.full_training_modules) + "]"

    cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if resume:
        cmd += [
            f"--config_path={latest_checkpoint(out) / 'pretrained_model' / 'train_config.json'}",
            "--resume=true",
        ]
        return cmd

    cmd += [
        f"--policy.path={cfg.base_policy}",
        "--policy.push_to_hub=false",
        f"--policy.chunk_size={cfg.chunk_size}",
        f"--policy.n_action_steps={cfg.n_action_steps}",
        f"--policy.optimizer_lr={cfg.lr}",
        f"--policy.scheduler_warmup_steps={warmup}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--policy.scheduler_decay_lr={cfg.decay_lr}",
        f"--dataset.repo_id={cfg.dataset_repo_id}",
        f"--dataset.episodes={episodes}",
        f"--dataset.image_transforms.enable={str(cfg.image_augmentation).lower()}",
        f"--rename_map={json.dumps(cfg.rename_map)}",
        f"--output_dir={out}",
        f"--job_name={cfg.name}",
        f"--seed={cfg.seed}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={cfg.save_freq}",
        f"--log_freq={cfg.log_freq}",
        f"--num_workers={cfg.num_workers}",
        "--env_eval_freq=0",
    ]
    if cfg.lora:
        cmd += [
            "--peft.method_type=LORA",
            f"--peft.r={cfg.lora_r}",
            f"--peft.lora_alpha={cfg.lora_alpha}",
            f"--peft.target_modules={cfg.lora_target_modules}",
            f"--peft.full_training_modules={full_training}",
        ]
    # draccus reads CLI values as YAML, so "no" would arrive as False; it is LeRobot's default anyway.
    if cfg.mixed_precision != "no":
        cmd.append(f"--accelerator.mixed_precision={cfg.mixed_precision}")
    if device is not None:
        cmd.append(f"--policy.device={device}")
    return cmd

def write_run_info(cfg: SmolVLATrainConfig, train_episodes: list[int], val_episodes: list[int], cmd: list[str]) -> Path:
    """
    Write <run>/run_info.json: split, task, config and the exact lerobot-train command.

    Args:
        cfg: SmolVLA config.
        train_episodes: episodes trained on.
        val_episodes: held-out episodes.
        cmd: lerobot-train command.
    Returns:
        Path of the file.
    """
    out = smolvla_run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "task": dataset_task(cfg.dataset_repo_id),
        "train_episodes": list(train_episodes),
        "val_episodes": list(val_episodes),
        "config": cfg.to_dict(),
        "command": cmd[1:],
    }
    path = out / "run_info.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path

def main(argv: list[str] | None = None) -> list[str]:
    """
    CLI: python -m pusht_bc.smolvla_train --config configs/smolvla_lora.yaml [--dry-run] [--steps N]

    Args:
        argv: command-line arguments (None = sys.argv).
    Returns:
        The lerobot-train command.
    """
    ap = argparse.ArgumentParser(description="Fine-tune SmolVLA on Push-T with lerobot-train.")
    ap.add_argument("--config", required=True, help="YAML config, e.g. configs/smolvla_lora.yaml")
    ap.add_argument("--name", default=None, help="override cfg.name (output folder under runs/)")
    ap.add_argument("--steps", type=int, default=None, help="override cfg.steps (timing and smoke runs)")
    ap.add_argument("--batch-size", type=int, default=None, help="override cfg.batch_size")
    ap.add_argument("--mixed-precision", choices=MIXED_PRECISION, default=None, help="override cfg.mixed_precision")
    ap.add_argument("--num-workers", type=int, default=None, help="override cfg.num_workers")
    ap.add_argument("--log-freq", type=int, default=None, help="override cfg.log_freq")
    ap.add_argument("--device", default=None, help="policy device (default: best available)")
    ap.add_argument("--resume", action="store_true", help="resume from the run's last checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="print the command without running it")
    args = ap.parse_args(argv)

    cfg = load_smolvla_config(args.config)
    if args.name:
        cfg.name = args.name
    if args.mixed_precision:
        cfg.mixed_precision = args.mixed_precision
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.log_freq is not None:
        cfg.log_freq = args.log_freq
    if os.name == "nt" and not args.resume and not Path(cfg.base_policy).exists():
        cfg.base_policy = local_base_policy(cfg.base_policy)

    train_episodes, val_episodes = train_val_episodes(cfg)
    cmd = build_train_command(cfg, train_episodes, args.steps, args.batch_size, args.device, args.resume)
    print(f"{cfg.name}: {len(train_episodes)} train / {len(val_episodes)} val episodes")
    print(" ".join(cmd[1:]))
    if args.dry_run:
        return cmd

    if not args.resume:
        print(f"run info: {write_run_info(cfg, train_episodes, val_episodes, cmd)}")
    subprocess.run(cmd, check=True, cwd=resolve_path("."))
    return cmd

if __name__ == "__main__":
    main()
