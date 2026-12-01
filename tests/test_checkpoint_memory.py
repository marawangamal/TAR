import torch

from modules.training import _prepare_retain_model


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
