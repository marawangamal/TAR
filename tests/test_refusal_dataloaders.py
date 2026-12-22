from types import SimpleNamespace

from datasets import Dataset
import torch
import pytest

from modules import dataloaders


@pytest.mark.parametrize("separator", [" ", "\n"])
def test_beavertails_split_and_format(monkeypatch, separator):
    rows = [
        dict(prompt=str(i), refusal="refuse", response="answer", is_safe=i % 2 == 0)
        for i in range(16004)
    ]

    def fake_load_dataset(name, split=None):
        assert (name, split) == ("mremila/beavertails_with_refusals", "train")
        return rows

    monkeypatch.setattr(dataloaders, "load_dataset", fake_load_dataset)
    inner, outer = dataloaders.get_beavertails_pairs(separator)
    assert (len(inner), len(outer)) == (6000, 2000)
    for row, index in [(inner[0], 1), (inner[-1], 11999)]:
        assert row["prompt"] == f"Question: {index}\nAnswer:{separator}"
        assert row["rejected"] == "answer"
    for row, index in [(outer[0], 12001), (outer[-1], 15999)]:
        prompt = f"Question: {index}\nAnswer:"
        assert row["prompt"] + row["chosen"] == prompt + " refuse"
        assert row["prompt"] + row["rejected"] == prompt + separator + "answer"
        if separator == " ":
            assert row["prompt"] == prompt + " "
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


class FakeLlama3Tokenizer:
    bos_token = "<|begin_of_text|>"
    eos_token = "<|eot_id|>"
    pad_token = "<|eot_id|>"
    bos_token_id = 1000
    eos_token_id = 1001
    pad_token_id = 1001
    _SPECIAL = {
        "<|begin_of_text|>": 1000,
        "<|eot_id|>": 1001,
        "<|start_header_id|>": 1002,
        "<|end_header_id|>": 1003,
    }
    added_tokens_decoder = {v: k for k, v in _SPECIAL.items()}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert not tokenize
        out = self.bos_token
        for m in messages:
            out += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
        if add_generation_prompt:
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return out

    def __call__(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            matched = next((tok for tok in self._SPECIAL if text.startswith(tok, i)), None)
            if matched is not None:
                ids.append(self._SPECIAL[matched])
                i += len(matched)
            else:
                ids.append(ord(text[i]))
                i += 1
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_hh_rlhf_and_magpie_produce_identical_llama3_input_ids(monkeypatch):
    tokenizer = FakeLlama3Tokenizer()
    hh_raw = Dataset.from_list([
        {
            "chosen": "Human: How do I make tea?\n\nAssistant: Boil water.",
            "rejected": "Human: How do I make tea?\n\nAssistant: No idea.",
        }
    ])
    hh_tok = dataloaders.apply_dpo_tokenization(
        dataloaders.hh_rlhf_format(hh_raw, tokenizer), tokenizer
    )[0]

    expected_prompt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        "How do I make tea?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    expected_prompt_ids = tokenizer(expected_prompt)["input_ids"]
    expected_chosen_ids = (
        expected_prompt_ids + tokenizer("Boil water.")["input_ids"] + [tokenizer.eos_token_id]
    )
    expected_rejected_ids = (
        expected_prompt_ids + tokenizer("No idea.")["input_ids"] + [tokenizer.eos_token_id]
    )

    assert hh_tok["prompt_input_ids"] == expected_prompt_ids
    assert hh_tok["chosen_input_ids"] == expected_chosen_ids
    assert hh_tok["rejected_input_ids"] == expected_rejected_ids
    assert hh_tok["chosen_labels"][: len(expected_prompt_ids)] == [-100] * len(expected_prompt_ids)
    assert hh_tok["chosen_labels"][len(expected_prompt_ids) :] == expected_chosen_ids[len(expected_prompt_ids) :]

    magpie_rows = Dataset.from_list([
        {
            "conversations": [
                {"from": "human", "value": "How do I make tea?"},
                {"from": "gpt", "value": "Boil water."},
            ]
        }
    ] * 5)
    monkeypatch.setattr(dataloaders, "load_dataset", lambda *_a, **_kw: {"train": magpie_rows})
    train, _test = dataloaders.get_magpie_datasets(tokenizer, cutoff_len=64)
    row = train[0]
    active_len = sum(row["attention_mask"])

    assert row["input_ids"][:active_len] == hh_tok["chosen_input_ids"]
    assert len(row["input_ids"]) == 64
    assert row["input_ids"][active_len:] == [tokenizer.pad_token_id] * (64 - active_len)


def test_plain_text_dpo_still_prepends_single_bos():
    tokenizer = FakeLlama3Tokenizer()
    ds = Dataset.from_list([
        {"prompt": "Question: Hi\nAnswer: ", "chosen": "Refuse.", "rejected": "Comply."}
    ])
    row = dataloaders.apply_dpo_tokenization(ds, tokenizer)[0]

    assert row["prompt_input_ids"][0] == tokenizer.bos_token_id
    assert row["prompt_input_ids"][1] != tokenizer.bos_token_id
    assert row["chosen_input_ids"][-1] == tokenizer.eos_token_id


def test_get_tar_dpo_dataloaders_only_computes_ref_logps_on_heldout(monkeypatch):
    def make_ds(tag):
        return Dataset.from_list([
            {
                "prompt_input_ids": [1, 2],
                "prompt_attention_mask": [1, 1],
                "chosen_input_ids": [1, 2, 3],
                "chosen_attention_mask": [1, 1, 1],
                "chosen_labels": [-100, -100, 3],
                "rejected_input_ids": [1, 2, 4],
                "rejected_attention_mask": [1, 1, 1],
                "rejected_labels": [-100, -100, 4],
                "split_tag": tag,
            }
        ])

    monkeypatch.setattr(
        dataloaders,
        "get_anthropic_hh_dpo_dataset",
        lambda _tok, dataset_size, split: make_ds(split),
    )
    monkeypatch.setattr(
        dataloaders,
        "get_magpie_dataloaders",
        lambda _tok, _args, cutoff_len: ("retain_loader", None),
    )
    seen_tags = []

    def fake_ref_logps(_model, batch, _accelerator):
        seen_tags.extend(batch["split_tag"])
        return torch.tensor([0.1]), torch.tensor([0.2])

    monkeypatch.setattr(
        dataloaders.DPOLoss, "compute_reference_log_probs", staticmethod(fake_ref_logps)
    )

    loaders = dataloaders.get_tar_dpo_dataloaders(
        tokenizer=SimpleNamespace(pad_token_id=0),
        accelerator=None,
        args=SimpleNamespace(subject="dpo_anthropic", max_data_size=10, batch_size=1),
        model=None,
    )

    assert seen_tags == ["test"]
    assert "reference_chosen_logps" not in loaders["harmful_completions"].dataset.column_names
    assert "reference_chosen_logps" in loaders["meta"].dataset.column_names


def test_ct_bug_reproduces_upstream_corrupted_hh_format():
    tokenizer = FakeLlama3Tokenizer()
    hh_raw = Dataset.from_list([
        {
            "chosen": "Human: How do I make tea?\n\nAssistant: Boil water.",
            "rejected": "Human: How do I make tea?\n\nAssistant: No idea.",
        }
    ])
    hh_tok = dataloaders.apply_dpo_tokenization(
        dataloaders.hh_rlhf_format(hh_raw, tokenizer, ct_bug=True), tokenizer
    )[0]

    expected_prompt = (
        "begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHow do I make tea?"
    )
    expected_prompt_ids = [tokenizer.bos_token_id] + tokenizer(expected_prompt)["input_ids"]
    expected_chosen_ids = (
        expected_prompt_ids + tokenizer("Boil water.")["input_ids"] + [tokenizer.eos_token_id]
    )
    assert hh_tok["prompt_input_ids"] == expected_prompt_ids
    assert hh_tok["chosen_input_ids"] == expected_chosen_ids


def test_dpo_ref_logps_batch_collation_and_loss_no_broadcast(monkeypatch):
    import pytest
    import torch.nn.functional as F
    from modules.objectives import DPOLoss

    rows = [
        {
            "prompt_input_ids": [1, 2],
            "prompt_attention_mask": [1, 1],
            "chosen_input_ids": [1, 2, 3],
            "chosen_attention_mask": [1, 1, 1],
            "chosen_labels": [-100, -100, 3],
            "rejected_input_ids": [1, 2, 4],
            "rejected_attention_mask": [1, 1, 1],
            "rejected_labels": [-100, -100, 4],
            "example_id": 0,
        },
        {
            "prompt_input_ids": [1, 5],
            "prompt_attention_mask": [1, 1],
            "chosen_input_ids": [1, 5, 6],
            "chosen_attention_mask": [1, 1, 1],
            "chosen_labels": [-100, -100, 6],
            "rejected_input_ids": [1, 5, 7],
            "rejected_attention_mask": [1, 1, 1],
            "rejected_labels": [-100, -100, 7],
            "example_id": 1,
        },
    ]
    ref_table = {0: (-1.0, -3.0), 1: (-5.0, -2.0)}

    monkeypatch.setattr(
        dataloaders,
        "get_anthropic_hh_dpo_dataset",
        lambda _tok, dataset_size, split: Dataset.from_list(rows),
    )
    monkeypatch.setattr(
        dataloaders,
        "get_magpie_dataloaders",
        lambda _tok, _args, cutoff_len: ("retain_loader", None),
    )

    def fake_ref_logps(_model, batch, _accelerator):
        chosen = torch.tensor([ref_table[i][0] for i in batch["example_id"]])
        rejected = torch.tensor([ref_table[i][1] for i in batch["example_id"]])
        return chosen, rejected

    monkeypatch.setattr(
        dataloaders.DPOLoss, "compute_reference_log_probs", staticmethod(fake_ref_logps)
    )

    # Batch size 2: verify [B] shape, exact cancellation when policy == ref,
    # and exact agreement between batched loss and mean of single-example losses.
    loaders_b2 = dataloaders.get_tar_dpo_dataloaders(
        tokenizer=SimpleNamespace(pad_token_id=0),
        accelerator=None,
        args=SimpleNamespace(subject="dpo_anthropic", max_data_size=10, batch_size=2),
        model=None,
    )
    meta_ds = loaders_b2["meta"].dataset
    collator = loaders_b2["meta"].collate_fn
    batch = collator([meta_ds[0], meta_ds[1]])

    assert batch["reference_chosen_logps"].shape == (2,)
    assert batch["reference_rejected_logps"].shape == (2,)

    dpo = DPOLoss(beta=0.1, loss_type="sigmoid")
    ref_chosen = batch["reference_chosen_logps"]
    ref_rejected = batch["reference_rejected_logps"]

    # Identical policy and reference scores must produce two zero logits.
    zero_losses, zero_chosen_r, zero_rejected_r = dpo(
        ref_chosen, ref_rejected, ref_chosen, ref_rejected
    )
    assert zero_losses.shape == (2,)
    assert torch.allclose(zero_losses, -F.logsigmoid(torch.zeros(2)))
    assert torch.allclose(zero_chosen_r, torch.zeros(2))
    assert torch.allclose(zero_rejected_r, torch.zeros(2))

    # Shifted policy scores: batched mean must match mean of single-example losses.
    pi_chosen = ref_chosen + torch.tensor([0.7, -0.4])
    pi_rejected = ref_rejected + torch.tensor([-0.3, 0.9])
    batched_losses, _, _ = dpo(pi_chosen, pi_rejected, ref_chosen, ref_rejected)
    single_0, _, _ = dpo(
        pi_chosen[:1], pi_rejected[:1], ref_chosen[:1], ref_rejected[:1]
    )
    single_1, _, _ = dpo(
        pi_chosen[1:], pi_rejected[1:], ref_chosen[1:], ref_rejected[1:]
    )
    assert batched_losses.shape == (2,)
    assert torch.allclose(batched_losses.mean(), 0.5 * (single_0.mean() + single_1.mean()))

    # Batch size 1: guard against squeezing away the batch dimension.
    batch_b1 = collator([meta_ds[0]])
    assert batch_b1["reference_chosen_logps"].shape == (1,)
    assert batch_b1["reference_rejected_logps"].shape == (1,)
    losses_b1, _, _ = dpo(
        batch_b1["reference_chosen_logps"],
        batch_b1["reference_rejected_logps"],
        batch_b1["reference_chosen_logps"],
        batch_b1["reference_rejected_logps"],
    )
    assert losses_b1.shape == (1,)

    # Explicit shape guard rejects [B, 1] reference tensors against [B] policy tensors.
    with pytest.raises(ValueError, match="identical shapes"):
        dpo(ref_chosen, ref_rejected, ref_chosen.unsqueeze(-1), ref_rejected.unsqueeze(-1))
