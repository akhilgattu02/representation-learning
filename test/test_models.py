import pytest
import torch
from simclr.modules import NT_Xent

from simclr_cxr.models import (FEATURE_DIM, PRETRAIN_MODELS, LibrarySimCLR, LinearProbe,
                               LungGuidedClassifier, SimCLR, build_encoder, feature_maps,
                               high_resolution, nt_xent_loss, outside_lung_penalty)


def test_encoder_maps_grayscale_64px_to_512d():
    assert build_encoder()(torch.randn(2, 1, 64, 64)).shape == (2, FEATURE_DIM)


def test_high_resolution_copy_doubles_feature_maps_and_keeps_weights():
    enc = build_encoder()
    hi = high_resolution(enc)
    x = torch.randn(1, 1, 64, 64)
    assert feature_maps(enc, x).shape == (1, FEATURE_DIM, 4, 4)
    assert feature_maps(hi, x).shape == (1, FEATURE_DIM, 8, 8)
    assert isinstance(enc.maxpool, torch.nn.MaxPool2d)  # original untouched
    assert torch.equal(hi.conv1.weight, enc.conv1.weight) and hi.conv1.weight is not enc.conv1.weight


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


def test_nt_xent_rejects_mismatched_views():
    with pytest.raises(ValueError, match="same shape"):
        nt_xent_loss(torch.randn(4, 8), torch.randn(5, 8), 0.5)


def test_outside_lung_penalty_is_the_share_of_evidence_outside():
    evidence = torch.zeros(2, 4, 4)
    evidence[0, 1, 1] = 3.0  # inside the lungs
    evidence[1, 1, 1] = evidence[1, 0, 3] = 1.0  # half inside, half outside
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, 2:4, 2:4] = 1  # pools to exactly cell (1, 1)
    assert outside_lung_penalty(evidence, mask).item() == pytest.approx((0 + 0.5) / 2, abs=1e-5)
    assert outside_lung_penalty(torch.zeros(1, 4, 4), mask[:1]).item() == 0.0


def test_outside_lung_penalty_checks_shapes():
    with pytest.raises(ValueError, match="expected evidence"):
        outside_lung_penalty(torch.zeros(4, 4), torch.zeros(1, 1, 4, 4))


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
    assert probe.encoder is enc and probe.cam_layer is enc.layer3
    assert not any(p.requires_grad for p in probe.encoder.parameters())
    assert all(p.requires_grad for p in probe.head.parameters())
    probe.train()
    assert probe(torch.randn(3, 1, 64, 64)).shape == (3, 2)
    assert not probe.encoder.training  # BN statistics stay frozen
    [opt], _ = probe.configure_optimizers()
    assert opt.param_groups[0]["params"] == list(probe.head.parameters())


def test_linear_probe_builds_its_own_encoder_by_default():
    assert LinearProbe().encoder(torch.randn(1, 1, 64, 64)).shape == (1, FEATURE_DIM)


def test_classifier_fine_tunes_a_high_resolution_copy():
    enc = build_encoder()
    for p in enc.parameters():
        p.requires_grad = False  # as left by the linear probe
    model = LungGuidedClassifier(encoder=enc, max_epochs=4)
    assert model.encoder is not enc and isinstance(model.encoder.maxpool, torch.nn.Identity)
    assert all(p.requires_grad for p in model.parameters())
    assert model.cam_layer is model.encoder.layer4
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, 2)
    [opt], [sched] = model.configure_optimizers()
    assert [g["lr"] for g in opt.param_groups] == [2e-4, 2e-3] and sched.T_max == 4
    assert isinstance(LungGuidedClassifier().encoder.maxpool, torch.nn.Identity)


def test_classifier_rejects_negative_penalty():
    with pytest.raises(ValueError, match="lung_penalty"):
        LungGuidedClassifier(lung_penalty=-1)


@pytest.mark.parametrize("stage", ["training", "validation", "test"])
def test_classifier_step_logs_penalty_and_backpropagates(monkeypatch, stage):
    torch.manual_seed(0)
    model = LungGuidedClassifier(lung_penalty=2.0)
    logged = {}
    monkeypatch.setattr(model, "log", lambda k, v, **_: logged.__setitem__(k, v))
    batch = (torch.randn(4, 1, 64, 64), torch.tensor([0, 1, 0, 1]), torch.ones(4, 1, 64, 64))
    out = getattr(model, f"{stage}_step")(batch, 0)
    name = {"training": "train", "validation": "val", "test": "test"}[stage]
    assert {f"classifier_{name}/loss", f"classifier_{name}/acc", f"classifier_{name}/outside_lung",
            f"classifier_{name}/cross_entropy"} <= set(logged)
    assert logged[f"classifier_{name}/outside_lung"].item() == pytest.approx(0.0, abs=1e-6)
    if stage == "training":
        out.backward()
        assert model.encoder.conv1.weight.grad is not None
    else:
        assert out is None and f"classifier_{name}/auroc" in logged


def test_classifier_evidence_is_non_negative():
    model = LungGuidedClassifier()
    assert model.evidence(torch.randn(2, FEATURE_DIM, 8, 8)).min() >= 0
