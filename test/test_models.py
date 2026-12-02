import pytest
import torch
from simclr.modules import NT_Xent

from simclr_cxr.models import (FEATURE_DIM, PRETRAIN_MODELS, LibrarySimCLR, LinearProbe, SimCLR,
                               build_encoder, nt_xent_loss)


def test_encoder_maps_grayscale_64px_to_512d():
    assert build_encoder()(torch.randn(2, 1, 64, 64)).shape == (2, FEATURE_DIM)


@pytest.mark.parametrize("temperature", [0.2, 0.5])
def test_nt_xent_matches_simclr_library(temperature):
    torch.manual_seed(0)
    z1, z2 = torch.randn(16, 8), torch.randn(16, 8)
    ours, _ = nt_xent_loss(z1, z2, temperature)
    theirs = NT_Xent(16, temperature, world_size=1)(z1, z2)
    assert ours.item() == pytest.approx(theirs.item(), abs=1e-5)


def test_nt_xent_accuracy_is_perfect_for_identical_views():
    z = torch.eye(6)
    loss, acc = nt_xent_loss(z, z.clone(), 0.1)
    assert acc.item() == 1.0
    assert loss.item() < nt_xent_loss(z, torch.roll(z, 1, 0), 0.1)[0].item()


def test_pretrain_model_registry():
    assert PRETRAIN_MODELS == {"scratch": SimCLR, "library": LibrarySimCLR}


@pytest.mark.parametrize("cls, proj_dim, temperature", [(SimCLR, 128, 0.2),
                                                        (LibrarySimCLR, 64, 0.5)])
def test_pretrain_models_defaults_and_forward(cls, proj_dim, temperature):
    model = cls(max_epochs=3)
    assert model.hparams.proj_dim == proj_dim
    assert model.hparams.temperature == temperature
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, FEATURE_DIM)
    [opt], [sched] = model.configure_optimizers()
    assert isinstance(opt, torch.optim.AdamW) and sched.T_max == 3


def test_library_simclr_caches_one_criterion_per_batch_size():
    model = LibrarySimCLR()
    a, b = model._criterion(4), model._criterion(4)
    assert a is b and a.batch_size == 4
    assert model._criterion(6) is not a
    assert model.encoder is model.model.encoder


def test_pretrain_step_returns_differentiable_loss(monkeypatch):
    for cls in (SimCLR, LibrarySimCLR):
        model = cls()
        logged = {}
        monkeypatch.setattr(model, "log", lambda k, v, **_: logged.__setitem__(k, v))
        x = torch.randn(4, 1, 64, 64)
        loss = model.training_step(((x, x + 0.01), torch.zeros(4)), 0)
        loss.backward()
        assert set(logged) == {"pretrain_train/loss", "pretrain_train/contrastive_acc"}


def test_linear_probe_freezes_encoder_and_trains_head_only():
    enc = build_encoder()
    probe = LinearProbe(encoder=enc)
    assert probe.encoder is enc
    assert not any(p.requires_grad for p in probe.encoder.parameters())
    assert all(p.requires_grad for p in probe.head.parameters())
    probe.train()
    assert probe(torch.randn(3, 1, 64, 64)).shape == (3, 2)
    assert not probe.encoder.training  # BN statistics stay frozen
    [opt], _ = probe.configure_optimizers()
    assert opt.param_groups[0]["params"] == list(probe.head.parameters())


def test_linear_probe_builds_its_own_encoder_by_default():
    assert LinearProbe().encoder(torch.randn(1, 1, 64, 64)).shape == (1, FEATURE_DIM)
