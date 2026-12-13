from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fakes import ACTION_MAX, ACTION_MIN, FakePushTEnv, make_synthetic_cache, synthetic_stats
from pusht_bc.config import Config
from pusht_bc.data import env_obs_to_batch
from pusht_bc.encoders import make_resnet18_encoder
from pusht_bc.evaluate import BCAgent, load_policy_for_eval
from pusht_bc.model import BCPolicy, ConvVelocityNet, FlowMatchingPolicy, time_embedding
from pusht_bc.normalize import Normalizer
from pusht_bc.train import build_model, compute_val_loss, train, train_one_epoch
from pusht_bc.utils import save_checkpoint

K = 8

def _n_trainable(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def _flow_cfg(**kw) -> Config:
    base = dict(name="t_flow", chunk_size=K, n_execute=4, head="flow")
    base.update(kw)
    return Config(**base)

@pytest.fixture()
def normalizer():
    return Normalizer.from_stats(synthetic_stats())

# ---------------------------------------------------------------- config

def test_config_flow_validation():
    _flow_cfg()
    with pytest.raises(ValueError, match="head"):
        Config(head="diffusion")
    with pytest.raises(ValueError, match="chunk_size"):
        Config(head="flow")
    with pytest.raises(ValueError, match="mse"):
        _flow_cfg(loss="l1")
    with pytest.raises(ValueError, match="flow_steps"):
        _flow_cfg(flow_steps=0)
    _flow_cfg(flow_net="conv1d")
    with pytest.raises(ValueError, match="flow_net"):
        _flow_cfg(flow_net="unet")
    with pytest.raises(ValueError, match="flow_net"):
        Config(flow_net="conv1d")
    with pytest.raises(ValueError, match="checkpoint_every"):
        Config(checkpoint_every=0)

def test_old_config_dict_defaults_to_regression():
    d = Config(chunk_size=K, n_execute=4).to_dict()
    del d["head"], d["flow_steps"], d["flow_net"], d["checkpoint_every"]
    cfg = Config.from_dict(d)
    assert cfg.head == "regression" and cfg.flow_steps == 10
    assert cfg.flow_net == "mlp" and cfg.checkpoint_every == 1

def test_build_model_picks_head(device):
    assert isinstance(build_model(_flow_cfg(flow_steps=7), device), FlowMatchingPolicy)
    assert build_model(_flow_cfg(flow_steps=7), device).flow_steps == 7
    assert type(build_model(Config(chunk_size=K, n_execute=4), device)) is BCPolicy
    assert isinstance(build_model(_flow_cfg(flow_net="conv1d", hidden_dim=64), device).head, ConvVelocityNet)

# ---------------------------------------------------------------- model

def test_time_embedding():
    t = torch.tensor([0.0, 0.5, 1.0])
    e = time_embedding(t, dim=32)
    assert e.shape == (3, 32)
    assert torch.allclose(e[0, :16], torch.zeros(16)) and torch.allclose(e[0, 16:], torch.ones(16))
    assert not torch.allclose(e[1], e[2])

def test_shapes_and_parameter_count():
    m = FlowMatchingPolicy(chunk_size=K)
    feat, state = torch.randn(5, 512), torch.rand(5, 2) * 2 - 1
    assert m(feat, state).shape == (5, K, 2)
    cond = m.condition(feat, state)
    assert cond.shape == (5, 514)
    assert m.velocity(torch.randn(5, K, 2), torch.rand(5), cond).shape == (5, K, 2)
    # (16 + 32 + 514) * 256 + 256  +  256 * 256 + 256  +  256 * 16 + 16
    assert _n_trainable(m) == _n_trainable(m.head) == 214_032

def test_conv_head_shapes_and_parameter_count():
    m = FlowMatchingPolicy(chunk_size=K, hidden_dim=64, flow_net="conv1d")
    feat, state = torch.randn(5, 512), torch.rand(5, 2) * 2 - 1
    assert m(feat, state).shape == (5, K, 2)
    assert m.velocity(torch.randn(5, K, 2), torch.rand(5), m.condition(feat, state)).shape == (5, K, 2)
    # input conv 448 + 2 blocks x (2 convs 12,352 + 2 GroupNorms 128 + FiLM 546 * 128 + 128) + output conv 130
    assert _n_trainable(m) == _n_trainable(m.head) == 190_530

def test_conv_head_mixes_neighbouring_steps():
    torch.manual_seed(0)
    m = FlowMatchingPolicy(chunk_size=K, hidden_dim=64, flow_net="conv1d")
    cond, t = torch.randn(1, 514), torch.rand(1)
    x = torch.randn(1, K, 2)
    x2 = x.clone()
    x2[0, 0] += 1.0
    diff = (m.velocity(x2, t, cond) - m.velocity(x, t, cond)).abs().sum(-1)[0]
    assert diff[1] > 0 and diff[K - 1] > 0  # receptive field covers the whole chunk

def test_image_path_with_trainable_encoder():
    m = FlowMatchingPolicy(encoder=make_resnet18_encoder(pretrained=False, frozen=False), chunk_size=K)
    images, state = torch.randn(2, 3, 84, 84), torch.rand(2, 2)
    assert m(images, state).shape == (2, K, 2)
    m.flow_loss(images, state, torch.rand(2, K, 2)).backward()
    assert all(p.grad is not None for p in m.encoder.parameters())

def test_sample_is_euler_integration():
    m = FlowMatchingPolicy(chunk_size=K, flow_steps=4)
    times = []

    def constant_velocity(x_t, t, cond):
        times.append(t[0].item())
        return torch.ones_like(x_t)

    m.velocity = constant_velocity
    noise = torch.randn(3, K, 2)
    out = m.sample(torch.randn(3, 512), torch.rand(3, 2), noise=noise)
    assert torch.allclose(out, noise + 1.0)
    assert times == pytest.approx([0.0, 0.25, 0.5, 0.75])

def test_flow_loss_uses_straight_path():
    torch.manual_seed(0)
    m = FlowMatchingPolicy(chunk_size=K)
    seen = {}

    def capture(x_t, t, cond):
        seen["x_t"], seen["t"] = x_t, t
        return torch.zeros_like(x_t)

    m.velocity = capture
    x1 = torch.rand(4, K, 2) * 2 - 1
    loss = m.flow_loss(torch.randn(4, 512), torch.rand(4, 2), x1, generator=torch.Generator().manual_seed(3))
    g = torch.Generator().manual_seed(3)
    x0 = torch.randn(x1.shape, generator=g)
    t = torch.rand(4, generator=g)
    assert torch.allclose(seen["t"], t)
    assert torch.allclose(seen["x_t"], (1 - t[:, None, None]) * x0 + t[:, None, None] * x1)
    assert torch.allclose(loss, ((x1 - x0) ** 2).mean())

def test_flow_loss_ignores_padded_targets():
    # Padded actions still enter the input x_t (the data pads with the episode's last action, as
    # LeRobot does), so the velocity is fixed here to test only that the loss skips them.
    m = FlowMatchingPolicy(chunk_size=K)
    m.velocity = lambda x_t, t, cond: torch.zeros_like(x_t)
    feat, state = torch.randn(6, 512), torch.rand(6, 2)
    a = torch.rand(6, K, 2)
    pad = torch.zeros(6, K, dtype=torch.bool)
    pad[:3, 5:] = True
    b = a.clone()
    b[pad] = 1.0e4

    def loss(actions, mask):
        return m.flow_loss(feat, state, actions, mask=mask, generator=torch.Generator().manual_seed(0))

    assert torch.allclose(loss(a, ~pad), loss(b, ~pad))
    assert not torch.allclose(loss(a, None), loss(b, None))

@pytest.mark.parametrize("flow_net, hidden_dim", [("mlp", 256), ("conv1d", 64)])
def test_flow_learns_both_modes_where_regression_averages(flow_net, hidden_dim):
    torch.manual_seed(0)
    n = 256
    feat, state = torch.zeros(n, 512), torch.zeros(n, 2)
    flow = FlowMatchingPolicy(chunk_size=K, hidden_dim=hidden_dim, flow_net=flow_net)
    reg = BCPolicy(chunk_size=K)
    opt_f = torch.optim.AdamW(flow.parameters(), lr=1e-3)
    opt_r = torch.optim.AdamW(reg.parameters(), lr=1e-3)
    for _ in range(1500):
        sign = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
        x1 = 0.5 * sign[:, None, None].expand(n, K, 2)
        loss_f = flow.flow_loss(feat, state, x1)
        opt_f.zero_grad()
        loss_f.backward()
        opt_f.step()
        loss_r = ((reg(feat, state) - x1) ** 2).mean()
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()

    with torch.no_grad():
        means = flow(torch.zeros(1000, 512), torch.zeros(1000, 2)).mean(dim=(1, 2))
        reg_mean = reg(feat[:1], state[:1]).mean().item()
    assert (means > 0.35).float().mean() > 0.3
    assert (means < -0.35).float().mean() > 0.3
    assert (means.abs() < 0.15).float().mean() < 0.1
    assert abs(reg_mean) < 0.1

# ---------------------------------------------------------------- training and evaluation

def _cached_chunk_loader(n: int = 32) -> DataLoader:
    g = torch.Generator().manual_seed(0)
    lo_a, hi_a = torch.tensor(ACTION_MIN).float(), torch.tensor(ACTION_MAX).float()
    action = lo_a + torch.rand(n, K, 2, generator=g) * (hi_a - lo_a)
    pad = torch.zeros(n, K, dtype=torch.bool)
    pad[: n // 2, 5:] = True
    samples = [
        {
            "features": torch.randn(512, generator=g),
            "observation.state": torch.rand(2, generator=g) * 400 + 50,
            "action": action[i],
            "action_is_pad": pad[i],
        }
        for i in range(n)
    ]
    return DataLoader(samples, batch_size=n)

def test_train_one_epoch_flow_reduces_loss(normalizer, device):
    torch.manual_seed(0)
    loader = _cached_chunk_loader()
    model = FlowMatchingPolicy(chunk_size=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    val_before = compute_val_loss(model, loader, normalizer, device)
    losses = [train_one_epoch(model, loader, opt, normalizer, device) for _ in range(300)]
    assert all(math.isfinite(x) for x in losses)
    assert compute_val_loss(model, loader, normalizer, device) < 0.5 * val_before

def test_val_loss_is_deterministic(normalizer, device):
    loader = _cached_chunk_loader()
    model = FlowMatchingPolicy(chunk_size=K).to(device)
    assert compute_val_loss(model, loader, normalizer, device) == compute_val_loss(model, loader, normalizer, device)

def test_bcagent_runs_flow_policy(normalizer, device):
    model = FlowMatchingPolicy(encoder=make_resnet18_encoder(pretrained=False), chunk_size=K).to(device).eval()
    calls = []
    sample = model.forward

    def counting_forward(*args):
        calls.append(1)
        return sample(*args)

    model.forward = counting_forward
    agent = BCAgent(model, normalizer, device, n_execute=4)
    agent.reset()
    obs, _ = FakePushTEnv([0.1]).reset(seed=0)
    actions = [agent.act(env_obs_to_batch(obs)) for _ in range(12)]
    assert len(calls) == 3
    assert all(a.shape == (2,) and np.all((a >= 0) & (a <= 512)) for a in actions)

def test_checkpoint_roundtrip(tmp_path, normalizer):
    torch.manual_seed(0)
    cfg = _flow_cfg(flow_steps=5)
    model = FlowMatchingPolicy(chunk_size=K, flow_steps=5)
    path = save_checkpoint(tmp_path / "epoch_001.pt", model, normalizer.state_dict(), cfg, epoch=1)
    loaded, _ = load_policy_for_eval(path, torch.device("cpu"))
    assert isinstance(loaded, FlowMatchingPolicy) and loaded.flow_steps == 5
    cond, x, t = torch.randn(3, 514), torch.randn(3, K, 2), torch.rand(3)
    assert torch.allclose(loaded.velocity(x, t, cond), model.velocity(x, t, cond))

def test_checkpoint_roundtrip_conv(tmp_path, normalizer):
    torch.manual_seed(0)
    cfg = _flow_cfg(flow_net="conv1d", hidden_dim=64)
    model = FlowMatchingPolicy(chunk_size=K, hidden_dim=64, flow_net="conv1d")
    path = save_checkpoint(tmp_path / "epoch_001.pt", model, normalizer.state_dict(), cfg, epoch=1)
    loaded, _ = load_policy_for_eval(path, torch.device("cpu"))
    assert isinstance(loaded.head, ConvVelocityNet)
    cond, x, t = torch.randn(3, 514), torch.randn(3, K, 2), torch.rand(3)
    assert torch.allclose(loaded.velocity(x, t, cond), model.velocity(x, t, cond))

def test_train_saves_every_n_epochs_and_the_last(tmp_path):
    cache = tmp_path / "cache.pt"
    torch.save(make_synthetic_cache([12] * 10), cache)
    cfg = _flow_cfg(cache_path=str(cache), output_dir=str(tmp_path / "runs"), batch_size=16, epochs=5,
                    checkpoint_every=2)
    result = train(cfg)
    assert [p.name for p in result.checkpoint_paths] == ["epoch_002.pt", "epoch_004.pt", "epoch_005.pt"]
    assert len(result.history["val_loss"]) == 5
    assert sorted(p.name for p in (tmp_path / "runs" / "t_flow" / "checkpoints").iterdir()) == [
        "epoch_002.pt", "epoch_004.pt", "epoch_005.pt"]
