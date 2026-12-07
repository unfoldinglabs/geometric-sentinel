"""CPU example using a real Hugging Face Transformer + PEFT LoRA adapter.

By default this runs with a tiny causal LM (`sshleifer/tiny-gpt2`) so it finishes
in seconds on CPU. Pass `--model_id Qwen/Qwen2.5-0.5B` to run on a larger model.
If offline and the model is not cached, it falls back to a tiny local GPT2Config model.
"""

import argparse
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from geometric_sentinel import (
    AdaptiveController,
    ControllerConfig,
    Policy,
    RiskConfig,
    Sentinel,
    SentinelConfig,
)


SKILL_A_SENTINELS = [
    "Customer: I lost my debit card and need to freeze it.\nIntent:",
    "Customer: Why was I charged an international fee?\nIntent:",
    "Customer: How do I increase my daily transfer limit?\nIntent:",
    "Customer: My wire transfer from yesterday is still pending.\nIntent:",
    "Customer: I forgot my mobile banking PIN.\nIntent:",
    "Customer: Can I order a replacement credit card?\nIntent:",
    "Customer: There is an unrecognized charge on my statement.\nIntent:",
    "Customer: What is the exchange rate for EUR to USD?\nIntent:",
]

SKILL_A_REPLAY = [
    "Customer: Freeze my card immediately.\nIntent: card_freeze",
    "Customer: Explain this foreign transaction fee.\nIntent: fee_inquiry",
    "Customer: Raise my ATM withdrawal limit.\nIntent: limit_increase",
    "Customer: Track my pending bank transfer.\nIntent: transfer_status",
]

SKILL_B_STREAM = [
    "User: Set an alarm for 7am tomorrow.\nDomain: utility",
    "User: What is the weather in Tokyo?\nDomain: weather",
    "User: Play some jazz music.\nDomain: media",
    "User: Translate hello to Spanish.\nDomain: translation",
]


def load_model_and_tokenizer(model_id: str):
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        base = AutoModelForCausalLM.from_pretrained(model_id)
        return base, tok, model_id
    except Exception:
        # Offline / uncached fallback: build a tiny GPT-2 with a standard BPE-free vocab
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        words = sorted(set(" ".join(SKILL_A_SENTINELS + SKILL_A_REPLAY + SKILL_B_STREAM).split()))
        vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
        for i, w in enumerate(words, start=3):
            vocab[w] = i
        raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        raw_tok.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw_tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
        cfg = GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=32, n_layer=4, n_head=4)
        base = GPT2LMHeadModel(cfg)
        return base, tok, "local-tiny-gpt2-fallback"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="sshleifer/tiny-gpt2")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cpu")
    base_model, tokenizer, resolved_name = load_model_and_tokenizer(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Attach LoRA adapter (auto-detect attention projection module names)
    target_modules = ["c_attn"] if "gpt2" in resolved_name.lower() else ["q_proj", "v_proj"]
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=target_modules, task_type="CAUSAL_LM")
    model = get_peft_model(base_model, lora_cfg).to(device)
    print(f"Loaded {resolved_name} on {device} (trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,})")

    # Unlabelled prompts -> grouping="auto" automatically selects spherical k-means clustering
    sentinel = Sentinel(
        model=model,
        tokenizer=tokenizer,
        config=SentinelConfig(
            layers="auto",
            grouping="auto",
            num_clusters=4,
            sentinel_count=len(SKILL_A_SENTINELS),
            monitoring_interval=3,
            track_logit_kl=True,
        ),
    )
    baseline = sentinel.calibrate(SKILL_A_SENTINELS, noise_passes=2)
    print(f"Calibrated with grouping={sentinel.grouping_used.value}, layers={sentinel.target_layers}, baseline MEI={baseline.mei_rel:.2f}")

    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset=SKILL_A_REPLAY,
        config=ControllerConfig(
            policy=Policy.ADAPTIVE_REPLAY,
            monitoring_interval=3,
            rehearsal_windows=1,
            cooldown_windows=1,
        ),
        risk_config=RiskConfig(calibration_mode="zscore", sensitivity="high"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    model.train()

    for step in range(args.steps):
        batch_texts = [SKILL_B_STREAM[(step + i) % len(SKILL_B_STREAM)] for i in range(2)]
        if controller.active_replay:
            batch_texts = [batch_texts[0]] + controller.sample_replay(1)

        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=48, return_tensors="pt").to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100

        optimizer.zero_grad()
        loss = model(**enc, labels=labels).loss
        loss.backward()
        optimizer.step()

        report = controller.step(step)
        if report is not None:
            print(
                f"step={report.step:2d} | state={report.state.value:8s} | "
                f"d_sub={report.metrics.drift_subspace:.4f} | "
                f"S_sub={report.metrics.subspace_preservation:.3f} | "
                f"MEI={report.metrics.mei_rel:.2f} | "
                f"KL={report.metrics.logit_kl:.4f} | "
                f"risk={report.risk.risk_score:.2f}"
            )


if __name__ == "__main__":
    main()
