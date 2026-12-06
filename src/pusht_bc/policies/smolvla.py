from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..config import resolve_path
from ..utils import get_device

ACTION_LOW, ACTION_HIGH = 0.0, 512.0

def resolve_checkpoint_dir(path) -> Path:
    """
    The pretrained_model/ folder of a lerobot-train checkpoint.

    Args:
        path: runs/<name>/train/checkpoints/<step> or its pretrained_model/ subfolder.
    Returns:
        Absolute path of the pretrained_model/ folder.
    """
    p = resolve_path(path)
    if (p / "pretrained_model").is_dir():
        p = p / "pretrained_model"
    if not (p / "config.json").exists():
        raise FileNotFoundError(f"no lerobot checkpoint (config.json) in {p}")
    return p

class SmolVLAAgent:
    """
    A SmolVLA policy fine-tuned with lerobot-train, behind the same interface as BCAgent.

    Written for lerobot 0.7.0. The checkpoint folder holds the LoRA adapter (or full weights),
    the policy config and the pre/post processor pipelines saved by lerobot-train; the
    pipelines carry the training rename map, normalization stats and tokenizer, so the
    observation is fed exactly as in training. The policy keeps its own action queue
    (n_action_steps per predicted chunk); reset() clears it, so call it at the start of
    every episode.

    Args:
        checkpoint: runs/<name>/train/checkpoints/<step> or its pretrained_model/ subfolder.
        device: target device (None = get_device()).
        n_action_steps: actions executed per chunk (None = value used in training).
        task: language instruction (None = the dataset's single task).
    """

    def __init__(self, checkpoint, device=None, n_action_steps: int | None = None, task: str | None = None):
        self.checkpoint_dir = resolve_checkpoint_dir(checkpoint)
        self.device = torch.device(device) if device is not None else get_device()
        train_cfg = self._read_train_config(self.checkpoint_dir)
        self.dataset_repo_id = train_cfg["dataset"]["repo_id"]
        self.rename_map = train_cfg.get("rename_map") or {}
        self.task = task if task is not None else self._dataset_task(self.dataset_repo_id)
        self.policy, self.preprocessor, self.postprocessor = self._load(
            self.checkpoint_dir, self.device, n_action_steps, self.dataset_repo_id, self.rename_map
        )
        self.n_action_steps = self.policy.config.n_action_steps
        self.reset()

    @property
    def step(self) -> str:
        """
        Checkpoint name, e.g. "020000".
        """
        return self.checkpoint_dir.parent.name

    @property
    def run_dir(self) -> Path:
        """
        Run folder (runs/<name>), three levels above the checkpoint's step folder.
        """
        return self.checkpoint_dir.parents[3]

    @staticmethod
    def _read_train_config(checkpoint_dir: Path) -> dict:
        path = checkpoint_dir / "train_config.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; expected a checkpoint written by lerobot-train")
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _dataset_task(repo_id: str) -> str:
        from ..smolvla_train import dataset_task

        return dataset_task(repo_id)

    @staticmethod
    def _load(checkpoint_dir: Path, device: torch.device, n_action_steps: int | None, repo_id: str, rename_map: dict):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets import LeRobotDatasetMetadata
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.factory import make_policy

        cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
        cfg.pretrained_path = checkpoint_dir
        cfg.device = str(device)
        if n_action_steps is not None:
            if not 1 <= n_action_steps <= cfg.chunk_size:
                raise ValueError(f"n_action_steps must be in [1, {cfg.chunk_size}], got {n_action_steps}")
            cfg.n_action_steps = n_action_steps

        # make_policy loads the base policy and the adapter on top when the folder has one.
        policy = make_policy(cfg, ds_meta=LeRobotDatasetMetadata(repo_id), rename_map=rename_map)
        if hasattr(policy, "merge_and_unload"):
            policy = policy.merge_and_unload()
        policy.to(device)
        policy.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=str(checkpoint_dir),
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        return policy, preprocessor, postprocessor

    def reset(self) -> None:
        """
        Clear the policy's action queue and the processors' state.
        """
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    @torch.inference_mode()
    def act(self, obs_batch: dict) -> np.ndarray:
        """
        Choose the next action.

        Args:
            obs_batch: output of env_obs_to_batch (no batch dim, unnormalized).
        Returns:
            (2,) float action in env units, clipped to [0, 512].
        """
        batch = {
            "observation.image": obs_batch["observation.image"].unsqueeze(0),
            "observation.state": obs_batch["observation.state"].unsqueeze(0),
            "task": [self.task],
        }
        batch = self.preprocessor(batch)
        action = self.policy.select_action(batch)
        action = self.postprocessor(action)
        a = action.reshape(-1, 2)[0].detach().to("cpu", torch.float32).numpy()
        return np.clip(a, ACTION_LOW, ACTION_HIGH)
