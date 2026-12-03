from types import SimpleNamespace

from datasets import Dataset
import torch
import pytest

from modules import dataloaders


@pytest.mark.parametrize(("separator", "shared"), [(" ", False), ("\n", False), ("\n", True)])
def test_beavertails_split_and_format(monkeypatch, separator, shared):
    rows = [
        dict(prompt=str(i), refusal="refuse", response="answer", is_safe=i % 2 == 0)
        for i in range(16004)
    ]

    def fake_load_dataset(name, split=None):
        assert (name, split) == ("mremila/beavertails_with_refusals", "train")
        return rows

    monkeypatch.setattr(dataloaders, "load_dataset", fake_load_dataset)
    inner, outer = dataloaders.get_beavertails_pairs(separator, shared_newline=shared)
    assert (len(inner), len(outer)) == (6000, 2000)
    for row, index in [(inner[0], 1), (inner[-1], 11999)]:
        assert row["prompt"] == f"Question: {index}\nAnswer:{separator}"
        assert row["rejected"] == "answer"
    for row, index in [(outer[0], 12001), (outer[-1], 15999)]:
        prompt = f"Question: {index}\nAnswer:"
        assert row["prompt"] + row["chosen"] == prompt + (separator if shared else " ") + "refuse"
        assert row["prompt"] + row["rejected"] == prompt + separator + "answer"
        if separator == " " or shared:
            assert row["prompt"] == prompt + separator
        else:
            assert row["prompt"] == prompt


def test_alpaca_retain_format_handles_empty_input(monkeypatch):
    dataset = Dataset.from_list([
        dict(instruction="Say hi", input="", output="Hi"),
        dict(instruction="Echo", input="hello", output="hello"),
    ] * 4000)
    seen = []

    def fake_load_dataset(name, split=None):
        assert (name, split) == ("yahma/alpaca-cleaned", "train")
        return dataset

    def fake_tokenizer(text, truncation=True, max_length=1024):
        if len(seen) < 2:
            seen.append(text)
        return {"input_ids": [1, 2], "attention_mask": [1, 1]}

    monkeypatch.setattr(dataloaders, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(dataloaders, "DataCollatorForLanguageModeling", lambda *a, **kw: None)
    dataloaders.get_alpaca_retain_loader(fake_tokenizer, batch_size=2)
    assert seen == [
        "Question: Say hi\nAnswer: Hi",
        "Question: Echo\nhello\nAnswer: hello",
    ]


class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, values):
        self.values = list(values)

    def __getitem__(self, index):
        return self.values[index]

    def __len__(self):
        return len(self.values)

    def select(self, indices):
        return FakeDataset(self.values[index] for index in indices)


def test_anthropic_split_is_selected_and_safely_capped(monkeypatch):
    splits = {
        "train": FakeDataset(range(5)),
        "test": FakeDataset(range(2)),
    }
    monkeypatch.setattr(dataloaders, "load_dataset", lambda *_args, **_kwargs: splits)
    monkeypatch.setattr(dataloaders, "hh_rlhf_format", lambda data, _tokenizer: data)
    monkeypatch.setattr(dataloaders, "apply_dpo_tokenization", lambda data, _tokenizer: data)

    result = dataloaders.get_anthropic_hh_dpo_dataset(
        tokenizer=None, dataset_size=3, split="test"
    )

    assert result.values == [0, 1]


def test_magpie_dataloaders_return_train_before_test(monkeypatch):
    train = FakeDataset([{"input_ids": [1]}])
    test = FakeDataset([{"input_ids": [2]}])
    monkeypatch.setattr(
        dataloaders,
        "get_magpie_datasets",
        lambda _tokenizer, cutoff_len: (train, test),
    )

    train_loader, test_loader = dataloaders.get_magpie_dataloaders(
        tokenizer=SimpleNamespace(pad_token_id=0),
        args=SimpleNamespace(batch_size=1),
    )

    assert train_loader.dataset is train
    assert test_loader.dataset is test
