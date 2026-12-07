"""CPU test for AdaptiveReplayTrainer active batch injection with Hugging Face Trainer."""

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import Dataset
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, TrainingArguments

from geometric_sentinel import AdaptiveController, ControllerConfig, RiskConfig, Sentinel, SentinelConfig
from geometric_sentinel.integrations import AdaptiveReplayTrainer


class DictDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def _build_tiny_gpt2_and_tokenizer():
    words = ["hello", "world", "card", "freeze", "bank", "weather", "tokyo", "alarm", "music", "play"]
    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
    for i, w in enumerate(words, start=3):
        vocab[w] = i
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw_tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=32, n_embd=16, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(cfg)
    return model, tok


def test_adaptive_replay_trainer_injects_replay_batches(tmp_path):
    torch.manual_seed(42)
    model, tok = _build_tiny_gpt2_and_tokenizer()

    sentinels = ["card freeze bank", "hello bank card", "freeze card hello", "bank card freeze"]
    sentinel = Sentinel(
        model,
        tokenizer=tok,
        config=SentinelConfig(layers=[0, 1], grouping="clustered", num_clusters=2, monitoring_interval=1),
    )
    sentinel.calibrate(sentinels, noise_passes=0)

    # Low fixed thresholds so rehearsal triggers immediately on step 1
    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset=["card freeze bank", "hello bank card"],
        config=ControllerConfig(monitoring_interval=1, rehearsal_windows=2, cooldown_windows=1),
        risk_config=RiskConfig(calibration_mode="fixed", tau_subspace=1e-6, vel_subspace=1e-6, tau_mei=1.001),
    )

    train_texts = ["weather tokyo alarm", "music play alarm"] * 4
    enc = [
        {
            **{k: v.squeeze(0) for k, v in tok(t, padding="max_length", max_length=8, return_tensors="pt").items()},
            "labels": tok(t, padding="max_length", max_length=8, return_tensors="pt")["input_ids"].squeeze(0),
        }
        for t in train_texts
    ]

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        max_steps=4,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
    )
    trainer = AdaptiveReplayTrainer(
        model=model,
        args=args,
        train_dataset=DictDataset(enc),
        controller=controller,
    )
    trainer.train()

    assert trainer.replay_batches_injected >= 1
    assert len(controller.history) >= 3
