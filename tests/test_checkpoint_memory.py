from pathlib import Path

import pytest
import torch
from accelerate import Accelerator

from modules.training import _prepare_retain_model, _save_latest_checkpoint
from modules.utils import delete_optimizer, move_optimizer_state


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


class FakeAccelerator:
    def __init__(self):
        self._models = []

    def prepare_model(self, model):
        self._models.append(model)
        return model


def test_frozen_retain_model_is_not_registered_for_checkpointing():
    accelerator = FakeAccelerator()
    model = FakeModel()

    prepared = _prepare_retain_model(model, accelerator)

    assert prepared is model
    assert not prepared.training
    assert accelerator._models == []


def test_latest_checkpoint_survives_interruption_and_restores_optimizer(tmp_path, monkeypatch):
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    model, optimizer = accelerator.prepare(model, torch.optim.AdamW(model.parameters()))
    for step in [20, 40]:
        optimizer.zero_grad()
        accelerator.backward(model(torch.ones(1, 2)).sum())
        optimizer.step()
        if step == 40:
            def interrupt(path):
                Path(path).mkdir()
                (Path(path) / "partial").touch()
                raise RuntimeError("interrupted")

            with monkeypatch.context() as patch:
                patch.setattr(accelerator, "save_state", interrupt)
                with pytest.raises(RuntimeError, match="interrupted"):
                    _save_latest_checkpoint(accelerator, tmp_path / "step-40")
            assert (tmp_path / "step-20").is_dir()
            assert not (tmp_path / "step-40").exists()
        _save_latest_checkpoint(accelerator, tmp_path / f"step-{step}")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-40"]
    assert not (tmp_path / "step-40" / "partial").exists()
    weight = model.weight.detach().clone()
    model.weight.data.zero_()
    optimizer.state.clear()
    accelerator.load_state(str(tmp_path / "step-40"))
    torch.testing.assert_close(model.weight, weight)
    assert optimizer.state[model.weight]["step"].item() == 2


def test_move_and_delete_optimizer_state():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    model, optimizer = accelerator.prepare(model, torch.optim.AdamW(model.parameters()))
    optimizer.zero_grad()
    accelerator.backward(model(torch.ones(1, 2)).sum())
    optimizer.step()

    move_optimizer_state(optimizer, torch.device("cpu"))
    for state in optimizer.optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                assert value.device.type == "cpu"

    delete_optimizer(optimizer)
    assert len(optimizer.optimizer.state) == 0
    assert optimizer.optimizer.param_groups == []
