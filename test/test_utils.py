import logging

import pytest
import torch

from simclr_cxr import utils


@pytest.mark.parametrize("mps, cuda, expected", [
    (True, True, "mps"), (False, True, "cuda"), (False, False, "cpu"),
])
def test_pick_device_prefers_mps_then_cuda(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert utils.pick_device().type == expected


@pytest.mark.parametrize("device, expected", [("mps", ["mps"]), ("cuda", ["cuda"]), ("cpu", [])])
def test_synchronize_dispatches_by_device(monkeypatch, device, expected):
    calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("cuda"))
    utils.synchronize(torch.device(device))
    assert calls == expected


def test_seed_everything_is_reproducible():
    utils.seed_everything(7)
    a = torch.rand(3)
    utils.seed_everything(7)
    assert torch.equal(a, torch.rand(3))


def test_setup_logger_is_reentrant(tmp_path):
    first, second = tmp_path / "a" / "first.log", tmp_path / "second.log"
    log = utils.setup_logger("simclr_cxr.test", first)
    log.info("one")
    log = utils.setup_logger("simclr_cxr.test", second)
    log.info("two")
    for h in log.handlers:
        h.flush()
    assert first.read_text() == "one\n"
    assert second.read_text() == "two\n"
    assert len(log.handlers) == 2 and not log.propagate
    assert log.level == logging.INFO


def test_resolve_device_uses_name_or_best(monkeypatch):
    monkeypatch.setattr(utils, "pick_device", lambda: torch.device("cpu"))
    assert utils.resolve_device("meta").type == "meta"
    assert utils.resolve_device(None).type == "cpu" and utils.resolve_device("").type == "cpu"
