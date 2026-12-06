from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fakes import FakePushTEnv
from pusht_bc.evaluate import main as evaluate_main
from pusht_bc.evaluate import rollout
from pusht_bc.policies.smolvla import SmolVLAAgent, resolve_checkpoint_dir
from pusht_bc.smolvla_train import (
    SmolVLATrainConfig,
    build_train_command,
    latest_checkpoint,
    load_smolvla_config,
    smolvla_run_dir,
    train_val_episodes,
)

TASK = "Push the T-shaped block onto the T-shaped target."

class FakeSmolVLAPolicy:
    """
    select_action / reset interface of a LeRobot policy; returns a fixed (1, 2) action.

    Args:
        action: the action returned by every select_action().
        n_action_steps: stored in self.config like a real policy config.
    """

    def __init__(self, action=(700.0, -5.0), n_action_steps: int = 8):
        self.action = torch.tensor([action], dtype=torch.float32)
        self.config = SimpleNamespace(n_action_steps=n_action_steps)
        self.batches: list[dict] = []
        self.resets = 0

    def select_action(self, batch: dict) -> torch.Tensor:
        self.batches.append(batch)
        return self.action.clone()

    def reset(self) -> None:
        self.resets += 1

class FakeProcessor:
    """
    Identity pipeline that counts calls and resets.
    """

    def __init__(self):
        self.calls = 0
        self.resets = 0

    def __call__(self, x):
        self.calls += 1
        return x

    def reset(self) -> None:
        self.resets += 1

def make_checkpoint(root, step: str = "000010"):
    """
    Folder layout written by lerobot-train, with only the files the agent reads itself.

    Args:
        root: tmp folder standing in for runs/.
        step: checkpoint name.
    Returns:
        The step folder (runs/smolvla_test/train/checkpoints/<step>).
    """
    step_dir = root / "smolvla_test" / "train" / "checkpoints" / step
    pm = step_dir / "pretrained_model"
    pm.mkdir(parents=True)
    (pm / "config.json").write_text("{}", encoding="utf-8")
    train_cfg = {"dataset": {"repo_id": "lerobot/pusht"}, "rename_map": {"observation.image": "observation.images.camera1"}}
    (pm / "train_config.json").write_text(json.dumps(train_cfg), encoding="utf-8")
    return step_dir

@pytest.fixture()
def fake_agent(tmp_path, monkeypatch):
    policy, pre, post = FakeSmolVLAPolicy(), FakeProcessor(), FakeProcessor()
    seen = {}

    def fake_load(checkpoint_dir, device, n_action_steps, repo_id, rename_map):
        seen.update(checkpoint_dir=checkpoint_dir, repo_id=repo_id, rename_map=rename_map)
        return policy, pre, post

    monkeypatch.setattr(SmolVLAAgent, "_load", staticmethod(fake_load))
    monkeypatch.setattr(SmolVLAAgent, "_dataset_task", staticmethod(lambda repo_id: TASK))
    agent = SmolVLAAgent(make_checkpoint(tmp_path), device="cpu")
    return agent, policy, pre, post, seen

def test_repo_config_loads():
    cfg = load_smolvla_config("configs/smolvla_lora.yaml")
    assert cfg.name == "smolvla_lora"
    assert (cfg.chunk_size, cfg.n_action_steps) == (16, 8)
    assert cfg.rename_map == {"observation.image": "observation.images.camera1"}
    assert cfg.eval.final_seed_list() == list(range(1000, 1200))

def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        SmolVLATrainConfig.from_dict({"chunk_sise": 16})

@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 8, "n_action_steps": 9},
        {"n_action_steps": 0},
        {"mixed_precision": "fp8"},
        {"steps": 100, "warmup_steps": 100},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        SmolVLATrainConfig(**kwargs)

def test_split_matches_bc_runs():
    from pusht_bc.config import Config
    from pusht_bc.data import load_episode_indices
    from pusht_bc.split import split_episodes

    bc_cfg = Config(use_cached_features=False)
    expected = split_episodes(load_episode_indices(bc_cfg), bc_cfg.val_fraction, seed=bc_cfg.seed)
    train, val = train_val_episodes(load_smolvla_config("configs/smolvla_lora.yaml"))
    assert (train, val) == expected
    assert (len(train), len(val)) == (185, 21)

def test_train_command_flags():
    cfg = SmolVLATrainConfig()
    cmd = build_train_command(cfg, [5, 1, 3])
    args = dict(a.split("=", 1) for a in cmd[3:])
    assert cmd[1:3] == ["-m", "lerobot.scripts.lerobot_train"]
    assert args["--policy.path"] == "lerobot/smolvla_base"
    assert args["--policy.push_to_hub"] == "false"
    assert args["--dataset.episodes"] == "[1,3,5]"
    assert json.loads(args["--rename_map"]) == cfg.rename_map
    assert args["--policy.chunk_size"] == "16"
    assert args["--policy.n_action_steps"] == "8"
    assert args["--peft.full_training_modules"] == "[state_proj,action_in_proj,action_out_proj]"
    assert args["--peft.target_modules"] == cfg.lora_target_modules
    assert args["--policy.scheduler_decay_steps"] == str(cfg.steps)
    assert args["--output_dir"] == str(smolvla_run_dir(cfg) / "train")
    assert "--policy.device" not in args

def test_train_command_overrides():
    cfg = SmolVLATrainConfig()
    args = dict(a.split("=", 1) for a in build_train_command(cfg, [0], steps=2, batch_size=2, device="cpu")[3:])
    assert (args["--steps"], args["--batch_size"], args["--policy.device"]) == ("2", "2", "cpu")
    assert args["--policy.scheduler_decay_steps"] == "2"
    assert int(args["--policy.scheduler_warmup_steps"]) < 2

def test_without_lora_no_peft_flags():
    lora_cmd = build_train_command(SmolVLATrainConfig(), [0])
    expert_cmd = build_train_command(SmolVLATrainConfig(lora=False), [0])
    assert any(a.startswith("--peft.") for a in lora_cmd)
    assert not any(a.startswith("--peft.") for a in expert_cmd)
    assert [a for a in lora_cmd if not a.startswith("--peft.")] == expert_cmd

def test_expert_config_differs_only_in_training_mode():
    lora = load_smolvla_config("configs/smolvla_lora.yaml").to_dict()
    expert = load_smolvla_config("configs/smolvla_expert.yaml").to_dict()
    changed = {k for k in lora if lora[k] != expert[k]}
    assert changed == {"name", "lora", "num_workers"}
    assert expert["lora"] is False and expert["name"] == "smolvla_expert"

def test_mixed_precision_no():
    assert SmolVLATrainConfig.from_dict({"mixed_precision": False}).mixed_precision == "no"
    cmd = build_train_command(SmolVLATrainConfig(mixed_precision="no"), [0])
    assert not any(a.startswith("--accelerator.mixed_precision") for a in cmd)
    cmd = build_train_command(SmolVLATrainConfig(mixed_precision="bf16"), [0])
    assert "--accelerator.mixed_precision=bf16" in cmd

def write_train_checkpoint(train_dir, step: int, complete: bool = True):
    """
    Step folder as written by lerobot-train (only the files latest_checkpoint looks at).

    Args:
        train_dir: the run's train/ folder.
        step: training step.
        complete: also write training_state/training_step.json.
    Returns:
        The step folder.
    """
    d = train_dir / "checkpoints" / f"{step:06d}"
    (d / "pretrained_model").mkdir(parents=True)
    (d / "pretrained_model" / "train_config.json").write_text("{}", encoding="utf-8")
    if complete:
        (d / "training_state").mkdir()
        (d / "training_state" / "training_step.json").write_text("{}", encoding="utf-8")
    return d

def test_latest_checkpoint_skips_incomplete(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_checkpoint(tmp_path)
    write_train_checkpoint(tmp_path, 5000)
    newest_complete = write_train_checkpoint(tmp_path, 10000)
    write_train_checkpoint(tmp_path, 15000, complete=False)
    assert latest_checkpoint(tmp_path) == newest_complete

def test_train_command_resume(tmp_path):
    cfg = SmolVLATrainConfig(output_dir=str(tmp_path))
    ckpt = write_train_checkpoint(smolvla_run_dir(cfg) / "train", 5000)
    cmd = build_train_command(cfg, [0], resume=True)
    assert "--resume=true" in cmd
    assert f"--config_path={ckpt / 'pretrained_model' / 'train_config.json'}" in cmd

def test_resolve_checkpoint_dir(tmp_path):
    step_dir = make_checkpoint(tmp_path)
    assert resolve_checkpoint_dir(step_dir) == step_dir / "pretrained_model"
    assert resolve_checkpoint_dir(step_dir / "pretrained_model") == step_dir / "pretrained_model"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_dir(tmp_path)

def test_agent_reads_checkpoint_layout(fake_agent, tmp_path):
    agent, _, _, _, seen = fake_agent
    assert agent.step == "000010"
    assert agent.run_dir == tmp_path / "smolvla_test"
    assert agent.task == TASK
    assert agent.n_action_steps == 8
    assert seen["repo_id"] == "lerobot/pusht"
    assert seen["rename_map"] == {"observation.image": "observation.images.camera1"}

def test_agent_act_batch_and_clipping(fake_agent):
    agent, policy, pre, post, _ = fake_agent
    obs = {"observation.image": torch.rand(3, 96, 96), "observation.state": torch.tensor([100.0, 200.0])}
    a = agent.act(obs)
    batch = policy.batches[-1]
    assert batch["observation.image"].shape == (1, 3, 96, 96)
    assert batch["observation.state"].shape == (1, 2)
    assert batch["task"] == [TASK]
    assert (pre.calls, post.calls) == (1, 1)
    assert a.shape == (2,)
    np.testing.assert_allclose(a, [512.0, 0.0])

def test_agent_reset_clears_policy_and_processors(fake_agent):
    agent, policy, pre, post, _ = fake_agent
    before = (policy.resets, pre.resets, post.resets)
    agent.reset()
    assert (policy.resets, pre.resets, post.resets) == tuple(n + 1 for n in before)

def test_agent_in_rollout(fake_agent):
    agent, policy, _, _, _ = fake_agent
    env = FakePushTEnv([0.1, 0.5, 0.97])
    result = rollout(agent, env, seed=3, max_steps=10)
    assert result.success and result.steps == 3
    assert len(policy.batches) == 3
    for a in env.actions:
        assert 0.0 <= a.min() and a.max() <= 512.0

def test_n_action_steps_requires_smolvla():
    with pytest.raises(SystemExit):
        evaluate_main(["--pretrained-dp", "--n-action-steps", "8"])
