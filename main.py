import os
import sys
import gc
import json
import time
import platform
import random
import logging
import argparse
import textwrap
from datetime import datetime
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import datasets
import transformers
import peft
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sentinel-probing")

TARGET_LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEFAULT_PROBE_LAYERS = [6, 12, 18, 23]
DECISION_LAYERS = [18, 23]
CANONICAL_SCALAR_LAYER = 18
CANONICAL_SCALAR_K = 32
LAYER_TAUS = {6: 0.015, 12: 0.030, 18: 0.045, 23: 0.060}


# =============================================================================
# 1. REPRODUCIBILITY, RUN MANIFEST & DETERMINISTIC RUNTIME
# =============================================================================

def set_seed(seed: int = 42, strict_deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if strict_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def clean_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def init_run_directory(args) -> Dict[str, str]:
    if args.run_dir:
        run_dir = args.run_dir
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join("runs", f"final_{ts}")

    paths = {
        "root": run_dir,
        "checkpoints": os.path.join(run_dir, "checkpoints"),
        "results": os.path.join(run_dir, "results"),
        "figures": os.path.join(run_dir, "figures"),
        "config": os.path.join(run_dir, "config.json"),
        "env": os.path.join(run_dir, "environment.json"),
        "thresholds": os.path.join(run_dir, "frozen_thresholds.json"),
        "skill_a_ckpt": os.path.join(run_dir, "checkpoints", "skill_a_converged.pt"),
    }
    for k in ("root", "checkpoints", "results", "figures"):
        os.makedirs(paths[k], exist_ok=True)

    if not os.path.exists(paths["config"]):
        with open(paths["config"], "w") as f:
            json.dump(vars(args), f, indent=4)

    if not os.path.exists(paths["env"]):
        env_info = {
            "timestamp": datetime.now().isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "datasets": datasets.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        }
        with open(paths["env"], "w") as f:
            json.dump(env_info, f, indent=4)

    logger.info(f"Active Run Directory: {run_dir}")
    return paths


def build_tokenizer_and_peft_model(model_id: str, device: torch.device):
    clean_gpu()
    logger.info(f"Loading Base Architecture: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map=device.type if device.type == "cuda" else None,
        trust_remote_code=True,
    )
    if device.type == "cpu":
        base_model.to(device)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=TARGET_LORA_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return tokenizer, get_peft_model(base_model, lora_config)


# =============================================================================
# 2. DATASET, LEFT-PADDING & DETERMINISTIC STREAMS
# =============================================================================

class PromptCompletionDataset(Dataset):
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, max_length: int = 96):
        self.samples = []
        for item in data_list:
            prompt_str = item["prompt"].strip()
            label_str = item["completion"].strip()
            full_str = f"{prompt_str} {label_str}"

            p_enc = tokenizer(prompt_str, truncation=True, max_length=max_length)
            f_enc = tokenizer(full_str, truncation=True, max_length=max_length)

            input_ids = f_enc["input_ids"]
            prompt_len = min(len(p_enc["input_ids"]), len(input_ids))
            labels = ([-100] * prompt_len + input_ids[prompt_len:])[:len(input_ids)]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": f_enc["attention_mask"],
                "labels": labels,
                "prompt_len": prompt_len,
                "class_id": item.get("class_id", 0),
                "prompt": prompt_str,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def left_pad_collate_fn(batch: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad_len = max_len - len(x["input_ids"])
        input_ids.append([pad_token_id] * pad_len + x["input_ids"])
        attention_mask.append([0] * pad_len + x["attention_mask"])
        labels.append([-100] * pad_len + x["labels"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "batch_items": batch,
    }


def make_loader(dataset: Dataset, batch_size: int, pad_id: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda b: left_pad_collate_fn(b, pad_id))


def build_fixed_batch_stream(dataset: Dataset, batch_size: int, pad_id: int, total_batches: int, seed: int) -> List[Dict[str, Any]]:
    """Pre-materializes an exact deterministic list of batches shared identically across all policies."""
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    batches = []
    pos = len(indices)
    for _ in range(total_batches):
        items = []
        for _ in range(batch_size):
            if pos >= len(indices):
                rng.shuffle(indices)
                pos = 0
            items.append(dataset[indices[pos]])
            pos += 1
        batches.append(left_pad_collate_fn(items, pad_id))
    return batches


def _format_intent_records(raw_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "prompt": f"Inquiry: {x['text'].strip()}\nCategory:",
            "completion": x["label_name"].replace("_", " ").strip(),
            "class_id": x.get("class_id", 0),
            "text": x["text"].strip(),
            "label_name": x["label_name"],
        }
        for x in raw_list
    ]


def load_canonical_banking_clinc_data(
    tokenizer,
    max_train: int = 3000,
    max_eval: int = 500,
    manifold_classes: int = 8,
    max_samples_per_class: int = 16,
    samples_per_class: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Canonical disjoint Skill A (Banking77) -> Skill B (CLINC150) split with explicit
    leakage assertions across sentinels, rehearsal, training, and test sets.
    Reserves up to `manifold_classes x max_samples_per_class` (128) manifold probe strata
    so sample-size sensitivity (4, 8, 16 per stratum) is strictly disjoint from train_a.
    """
    rng = random.Random(seed)
    ds_a = load_dataset("PolyAI/banking77")
    a_names = ds_a["train"].features["label"].names
    num_classes = len(a_names)

    seen_texts = set()
    a_train_all = []
    for x in ds_a["train"]:
        t = x["text"].strip()
        if t not in seen_texts:
            seen_texts.add(t)
            a_train_all.append({"text": t, "label_name": a_names[x["label"]], "class_id": x["label"]})

    a_test_all = [
        {"text": x["text"].strip(), "label_name": a_names[x["label"]], "class_id": x["label"]}
        for x in ds_a["test"] if x["text"].strip() not in seen_texts
    ]
    rng.shuffle(a_train_all)
    rng.shuffle(a_test_all)

    used_indices = set()
    by_class_idx = defaultdict(list)
    for idx, x in enumerate(a_train_all):
        by_class_idx[x["class_id"]].append(idx)

    class_order = list(range(num_classes))
    rng.shuffle(class_order)
    sentinel_77_indices = []
    for c in class_order:
        if by_class_idx[c]:
            idx = by_class_idx[c][0]
            sentinel_77_indices.append(idx)
            used_indices.add(idx)

    eligible_classes = [
        c for c in class_order
        if sum(1 for i in by_class_idx[c] if i not in used_indices) >= max_samples_per_class
    ]
    selected_m_classes = eligible_classes[:manifold_classes]
    manifold_pool_by_k = {k: [] for k in (4, 8, 16) if k <= max_samples_per_class}
    for pseudo_id, c in enumerate(selected_m_classes):
        avail = [i for i in by_class_idx[c] if i not in used_indices][:max_samples_per_class]
        for pos_in_cls, i in enumerate(avail):
            used_indices.add(i)
            rec = dict(a_train_all[i])
            rec["class_id"] = pseudo_id
            for k in manifold_pool_by_k:
                if pos_in_cls < k:
                    manifold_pool_by_k[k].append(rec)

    remaining_a = [x for idx, x in enumerate(a_train_all) if idx not in used_indices]
    rehearsal_raw = remaining_a[:500]
    train_a_raw = remaining_a[500 : 500 + max_train]
    test_a_raw = a_test_all[:max_eval]
    sentinel_77_raw = [a_train_all[i] for i in sentinel_77_indices]
    sentinel_manifold_raw = manifold_pool_by_k[samples_per_class]

    fmt_train_a = _format_intent_records(train_a_raw)
    fmt_reh = _format_intent_records(rehearsal_raw)
    fmt_s77 = _format_intent_records(sentinel_77_raw)
    fmt_sm = _format_intent_records(sentinel_manifold_raw)
    fmt_test_a = _format_intent_records(test_a_raw)

    p_train_a = {x["prompt"] for x in fmt_train_a}
    p_reh = {x["prompt"] for x in fmt_reh}
    p_sent = {x["prompt"] for x in fmt_s77} | {x["prompt"] for x in fmt_sm}
    p_test_a = {x["prompt"] for x in fmt_test_a}

    assert len(p_train_a & p_reh) == 0, "Leakage: train_a overlaps rehearsal!"
    assert len(p_train_a & p_sent) == 0, "Leakage: train_a overlaps sentinels!"
    assert len(p_reh & p_sent) == 0, "Leakage: rehearsal overlaps sentinels!"
    assert len(p_test_a & p_train_a) == 0, "Leakage: test_a overlaps train_a!"
    assert len(p_test_a & p_sent) == 0, "Leakage: test_a overlaps sentinels!"

    try:
        ds_b = load_dataset("clinc/clinc_oos", "plus")
        b_names = ds_b["train"].features["intent"].names
        b_train_all = [{"text": x["text"].strip(), "label_name": b_names[x["intent"]], "class_id": x["intent"]} for x in ds_b["train"]]
        b_test_all = [{"text": x["text"].strip(), "label_name": b_names[x["intent"]], "class_id": x["intent"]} for x in ds_b["test"]]
    except Exception:
        ds_b = load_dataset("SetFit/amazon_massive_intent_en-US")
        b_train_all = [{"text": x["text"].strip(), "label_name": str(x["label_text"]), "class_id": 0} for x in ds_b["train"]]
        b_test_all = [{"text": x["text"].strip(), "label_name": str(x["label_text"]), "class_id": 0} for x in ds_b["test"]]

    rng.shuffle(b_train_all)
    rng.shuffle(b_test_all)
    train_b_raw = b_train_all[:max_train]
    b_train_texts = {x["text"] for x in train_b_raw}
    test_b_raw = [x for x in b_test_all if x["text"] not in b_train_texts][:max_eval]

    fmt_train_b = _format_intent_records(train_b_raw)
    fmt_test_b = _format_intent_records(test_b_raw)
    assert len({x["prompt"] for x in fmt_train_b} & {x["prompt"] for x in fmt_test_b}) == 0, "Leakage: B train/test overlap!"

    return {
        "ds_a_train": PromptCompletionDataset(fmt_train_a, tokenizer),
        "ds_a_test": PromptCompletionDataset(fmt_test_a, tokenizer),
        "ds_b_train": PromptCompletionDataset(fmt_train_b, tokenizer),
        "ds_b_test": PromptCompletionDataset(fmt_test_b, tokenizer),
        "ds_rehearsal": PromptCompletionDataset(fmt_reh, tokenizer),
        "sentinel_77": fmt_s77,
        "sentinel_manifold": fmt_sm,
        "manifold_pools": {k: _format_intent_records(v) for k, v in manifold_pool_by_k.items()},
        "num_classes_a": num_classes,
    }


def load_regime_data(
    regime_id: int,
    tokenizer,
    max_train: int = 3000,
    max_eval: int = 500,
    samples_per_class: int = 4,
    seed: int = 42,
):
    """Exp 4.3: Regime 1 (Banking77 -> CLINC150 clash) vs Regime 2 (MNLI -> ANLI R1 shift)."""
    rng = random.Random(seed)
    if regime_id == 1:
        cdata = load_canonical_banking_clinc_data(tokenizer, max_train, max_eval, 8, 16, samples_per_class, seed)
        return (
            cdata["ds_a_train"], cdata["ds_a_test"],
            cdata["ds_b_train"], cdata["ds_b_test"],
            cdata["sentinel_manifold"],
        )
    elif regime_id == 2:
        ds_a = load_dataset("SetFit/mnli")
        a_lbl_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
        a_raw = [
            {
                "prompt": f"Premise: {x['text1'].strip()}\nHypothesis: {x['text2'].strip()}\nRelation:",
                "completion": a_lbl_map[x["label"]],
                "class_id": x["label"],
            }
            for x in ds_a["train"] if x["label"] in a_lbl_map
        ]
        a_test_raw = [
            {
                "prompt": f"Premise: {x['text1'].strip()}\nHypothesis: {x['text2'].strip()}\nRelation:",
                "completion": a_lbl_map[x["label"]],
                "class_id": x["label"],
            }
            for x in ds_a["validation"] if x["label"] in a_lbl_map
        ]

        try:
            ds_b = load_dataset("stanfordnlp/snli")
        except Exception:
            ds_b = load_dataset("snli")

        b_lbl_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
        b_train_raw = [
            {
                "prompt": f"Claim: {x['hypothesis'].strip()}\nEvidence: {x['premise'].strip()}\nLabel:",
                "completion": b_lbl_map[x["label"]],
                "class_id": x["label"],
            }
            for x in ds_b["train"] if x["label"] in b_lbl_map
        ]
        b_test_raw = [
            {
                "prompt": f"Claim: {x['hypothesis'].strip()}\nEvidence: {x['premise'].strip()}\nLabel:",
                "completion": b_lbl_map[x["label"]],
                "class_id": x["label"],
            }
            for x in ds_b["validation"] if x["label"] in b_lbl_map
        ]
        logger.info(f"[Regime 2] Loaded Swapped-SNLI Skill B: {len(b_train_raw)} train / {len(b_test_raw)} dev samples")
    else:
        raise ValueError(f"Exp 4.3 only runs regimes 1 and 2 (got {regime_id}).")

    rng.shuffle(a_raw); rng.shuffle(a_test_raw); rng.shuffle(b_train_raw); rng.shuffle(b_test_raw)
    class_to_items = defaultdict(list)
    for item in a_raw:
        class_to_items[item["class_id"]].append(item)

    sentinel_items, sentinel_prompts = [], set()
    n_sent_per_cls = max(samples_per_class, 8)
    for c in sorted(class_to_items.keys()):
        picked = 0
        for item in class_to_items[c]:
            if len(tokenizer(item["prompt"])["input_ids"]) <= 90:
                sentinel_items.append(item)
                sentinel_prompts.add(item["prompt"])
                picked += 1
                if picked >= n_sent_per_cls:
                    break

    a_train_filtered = [x for x in a_raw if x["prompt"] not in sentinel_prompts][:max_train]
    a_test_filtered = [x for x in a_test_raw if x["prompt"] not in sentinel_prompts][:max_eval]
    assert len({x["prompt"] for x in a_train_filtered} & sentinel_prompts) == 0

    return (
        PromptCompletionDataset(a_train_filtered, tokenizer, max_length=160),
        PromptCompletionDataset(a_test_filtered, tokenizer, max_length=160),
        PromptCompletionDataset(b_train_raw[:max_train], tokenizer, max_length=160),
        PromptCompletionDataset(b_test_raw[:max_eval], tokenizer, max_length=160),
        sentinel_items,
    )



# =============================================================================
# 3. EVALUATION, TRAINING STEP & REPLAY CONTROLLER
# =============================================================================

@torch.no_grad()
def evaluate_retention(model, dataloader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item() * len(input_ids)
        preds = torch.argmax(outputs.logits, dim=-1)
        for i, item in enumerate(batch["batch_items"]):
            pad_len = input_ids.shape[1] - len(item["input_ids"])
            p_len = pad_len + item["prompt_len"]
            lbl_ids = item["input_ids"][item["prompt_len"]:]
            if not lbl_ids:
                continue
            if preds[i, p_len - 1 : p_len - 1 + len(lbl_ids)].cpu().tolist() == lbl_ids:
                correct += 1
            total += 1
    return correct / max(total, 1), total_loss / max(total, 1)


def get_or_train_skill_a(
    model, loader_a_train: DataLoader, loader_a_test: DataLoader,
    args, device: torch.device, ckpt_path: Optional[str],
) -> Tuple[Dict[str, torch.Tensor], float, float]:
    if ckpt_path and os.path.exists(ckpt_path) and not args.force_retrain_a:
        logger.info(f"Loading Skill A checkpoint: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=device)
        set_peft_model_state_dict(model, state_dict)
        acc_a, loss_a = evaluate_retention(model, loader_a_test, device)
        return state_dict, acc_a, loss_a

    logger.info(f"Training Skill A ({args.steps_skill_a} steps, lr={args.lr_skill_a})...")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_a, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 20, args.steps_skill_a)
    model.train()
    it_a = iter(loader_a_train)
    for step in range(1, args.steps_skill_a + 1):
        try:
            batch = next(it_a)
        except StopIteration:
            it_a = iter(loader_a_train)
            batch = next(it_a)
        opt.zero_grad()
        loss = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    acc_a, loss_a = evaluate_retention(model, loader_a_test, device)
    state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(state_dict, ckpt_path)
    logger.info(f"[Skill A Ready] Acc_A: {acc_a*100:.2f}%, Loss_A: {loss_a:.4f}")
    return state_dict, acc_a, loss_a


def execute_training_step(
    model, optimizer, scheduler,
    batch_b: Dict[str, Any],
    batch_a: Optional[Dict[str, Any]],
    device: torch.device,
    replay_weight: float = 0.5,
    b_weight: float = 1.0,
) -> Tuple[int, int]:
    """Pure Skill-B step (for 4.1/4.3/5.1 unmitigated) or weighted Skill-A/B loss (for 5.2 mix sweep)."""
    optimizer.zero_grad()
    b_toks, a_toks = 0, 0

    if b_weight > 0.0:
        b_ids = batch_b["input_ids"].to(device)
        b_mask = batch_b["attention_mask"].to(device)
        b_lbls = batch_b["labels"].to(device)
        loss_b = b_weight * model(input_ids=b_ids, attention_mask=b_mask, labels=b_lbls).loss
        loss_b.backward()
        b_toks = int(b_mask.sum().item())

    if batch_a is not None and replay_weight > 0.0:
        a_ids = batch_a["input_ids"].to(device)
        a_mask = batch_a["attention_mask"].to(device)
        a_lbls = batch_a["labels"].to(device)
        loss_a = replay_weight * model(input_ids=a_ids, attention_mask=a_mask, labels=a_lbls).loss
        loss_a.backward()
        a_toks = int(a_mask.sum().item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    return b_toks, a_toks


def execute_slot_budgeted_step(
    model, optimizer, scheduler,
    items_b: List[Dict[str, Any]],
    items_a: List[Dict[str, Any]],
    pad_id: int, device: torch.device,
) -> Tuple[int, int, int, int]:
    """
    Fixed Total Prompt-Slot Budget (600 steps x batch_size=4 = 2,400 total prompts):
    Packs `items_b + items_a` into one batch of size 4 and runs a single forward/backward pass.
    Returns `(skill_b_tokens, skill_a_tokens, skill_b_prompts, skill_a_prompts)`.
    """
    assert len(items_b) + len(items_a) > 0
    combined = left_pad_collate_fn(items_b + items_a, pad_id)
    optimizer.zero_grad()
    loss = model(
        input_ids=combined["input_ids"].to(device),
        attention_mask=combined["attention_mask"].to(device),
        labels=combined["labels"].to(device),
    ).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    b_toks = sum(len(x["input_ids"]) for x in items_b)
    a_toks = sum(len(x["input_ids"]) for x in items_a)
    return b_toks, a_toks, len(items_b), len(items_a)


class ReplayController:
    """Deterministic W-chunk window / C-chunk refractory controller."""

    def __init__(self, w_replay: int = 2, c_cool: int = 2):
        self.w_replay = max(1, w_replay)
        self.c_cool = max(0, c_cool)
        self.replay_window_remaining = 0
        self.cooldown_remaining = 0
        self.just_finished_window = False
        self.active_replay = False

    def step_chunk_start(self) -> bool:
        if self.replay_window_remaining > 0:
            self.active_replay = True
            self.replay_window_remaining -= 1
            self.just_finished_window = (self.replay_window_remaining == 0)
            if self.just_finished_window:
                self.cooldown_remaining = self.c_cool
        else:
            self.active_replay = False
            self.just_finished_window = False
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
        return self.active_replay

    def can_evaluate_trigger(self) -> bool:
        if self.cooldown_remaining > 0:
            return False
        if self.active_replay and not (self.just_finished_window and self.c_cool == 0):
            return False
        return True

    def fire_trigger(self):
        self.replay_window_remaining = self.w_replay


# =============================================================================
# 4. SENTINEL PROBES & SILENCE DIAGNOSTICS
# =============================================================================

@torch.no_grad()
def extract_hidden_states(model, encoded_inputs: Dict[str, torch.Tensor], layers: List[int]) -> Dict[int, torch.Tensor]:
    model.eval()
    outputs = model(**encoded_inputs, output_hidden_states=True)
    return {lyr: outputs.hidden_states[lyr + 1][:, -1, :].clone().detach().to(torch.float32) for lyr in layers}


class ScalarSentinelProbe:
    """Canonical Scalar Cosine Drift Probe: Layer 18, 32 sentinels, mean aggregation."""

    def __init__(self, model, tokenizer, sentinel_prompts: List[str], target_layers: List[int], device: torch.device):
        self.model = model
        self.target_layers = sorted(list(set(target_layers)))
        self.device = device
        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        self.encoded_sentinels = tokenizer(sentinel_prompts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        tokenizer.padding_side = orig_pad
        self.num_tokens = int(self.encoded_sentinels["attention_mask"].sum().item())
        self.h0_pristine: Dict[int, torch.Tensor] = {}
        self.h_local_ref: Dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def calibrate_baseline(self):
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        for lyr, h in states.items():
            normed = h / (h.norm(dim=-1, keepdim=True) + 1e-8)
            self.h0_pristine[lyr] = normed
            self.h_local_ref[lyr] = normed.clone()

    @torch.no_grad()
    def reset_local_reference(self):
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        for lyr, h in states.items():
            self.h_local_ref[lyr] = h / (h.norm(dim=-1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def compute_drift(self) -> Dict[str, Any]:
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        pris_l, loc_l = {}, {}
        for lyr, h in states.items():
            ht = h / (h.norm(dim=-1, keepdim=True) + 1e-8)
            pris_l[lyr] = float((1.0 - torch.clamp((ht * self.h0_pristine[lyr]).sum(-1), -1.0, 1.0)).mean().item())
            loc_l[lyr] = float((1.0 - torch.clamp((ht * self.h_local_ref[lyr]).sum(-1), -1.0, 1.0)).mean().item())
        return {
            "pristine_mean": float(np.mean(list(pris_l.values()))),
            "local_mean": float(np.mean(list(loc_l.values()))),
            "pristine_layers": pris_l,
            "local_layers": loc_l,
        }


def make_canonical_scalar_probe(model, tokenizer, data: Dict[str, Any], device: torch.device) -> ScalarSentinelProbe:
    probe = ScalarSentinelProbe(
        model, tokenizer,
        [x["prompt"] for x in data["sentinel_77"][:CANONICAL_SCALAR_K]],
        [CANONICAL_SCALAR_LAYER],
        device,
    )
    probe.calibrate_baseline()
    return probe


class ManifoldProbe:
    """
    Composite Geometric Manifold Probe:
    Tracks D_subspace (in-subspace drift), D_nullspace, null energy ratio,
    and decomposed MEI components: radius R_M, margin Delta_min, and Grassmannian overlap S(V0, Vt).
    """

    def __init__(
        self, model, tokenizer, sentinel_items: List[Dict[str, Any]],
        target_layers: List[int] = DEFAULT_PROBE_LAYERS,
        decision_layers: List[int] = DECISION_LAYERS,
        device: torch.device = torch.device("cuda"),
        rank_subspace: int = 8,
    ):
        self.model = model
        self.target_layers = sorted(list(set(target_layers)))
        self.decision_layers = decision_layers
        self.device = device
        self.classes = np.array([x["class_id"] for x in sentinel_items])
        self.unique_classes = np.unique(self.classes)
        self.rank_subspace = min(rank_subspace, max(2, len(sentinel_items) - 1))

        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        self.encoded_sentinels = tokenizer([x["prompt"] for x in sentinel_items], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        tokenizer.padding_side = orig_pad
        self.num_tokens = int(self.encoded_sentinels["attention_mask"].sum().item())

        self.h0_layer, self.P0_subspace = {}, {}
        self.h_ref_layer, self.P_ref_subspace = {}, {}
        self.initial_mei: Optional[float] = None

    def _fit_basis(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H_c = H - H.mean(dim=0, keepdim=True)
        _, _, V = torch.linalg.svd(H_c, full_matrices=False)
        r = min(self.rank_subspace, V.shape[0])
        V_r = V[:r, :].T
        return V_r, V_r @ V_r.T

    @torch.no_grad()
    def calibrate_baseline(self):
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        for lyr, H0 in states.items():
            _, P_r = self._fit_basis(H0)
            self.h0_layer[lyr], self.P0_subspace[lyr] = H0, P_r
            self.h_ref_layer[lyr], self.P_ref_subspace[lyr] = H0.clone(), P_r.clone()
        self.initial_mei = None
        self.initial_mei = max(self.compute_metrics()["mei_raw"], 1e-6)

    @torch.no_grad()
    def reset_local_reference(self):
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        for lyr, H_curr in states.items():
            _, P_r = self._fit_basis(H_curr)
            self.h_ref_layer[lyr], self.P_ref_subspace[lyr] = H_curr, P_r

    @torch.no_grad()
    def compute_metrics(self) -> Dict[str, Any]:
        states = extract_hidden_states(self.model, self.encoded_sentinels, self.target_layers)
        scalar_d, sub_d, sub_pris_d, null_d, null_e_rat = [], [], [], [], []
        overlaps, radii, margins = [], [], []
        last_centroids = np.empty((0, 0))

        for lyr in self.target_layers:
            Ht, H0, P0 = states[lyr], self.h0_layer[lyr], self.P0_subspace[lyr]
            H_ref, P_ref = self.h_ref_layer[lyr], self.P_ref_subspace[lyr]

            h0_n = H0 / (H0.norm(dim=-1, keepdim=True) + 1e-7)
            ht_n = Ht / (Ht.norm(dim=-1, keepdim=True) + 1e-7)
            scalar_d.append(float((1.0 - torch.clamp((ht_n * h0_n).sum(-1), -1.0, 1.0)).mean().item()))

            Delta_H = Ht - H_ref
            Delta_par = Delta_H @ P_ref
            Delta_perp = Delta_H - Delta_par
            norm_ref = H_ref.norm(dim=-1) + 1e-7
            sub_d.append(float((Delta_par.norm(dim=-1) / norm_ref).mean().item()))
            null_d.append(float((Delta_perp.norm(dim=-1) / norm_ref).mean().item()))
            sub_pris_d.append(float((((Ht - H0) @ P0).norm(dim=-1) / (H0.norm(dim=-1) + 1e-7)).mean().item()))
            null_e_rat.append(float((Delta_perp.norm(dim=-1) ** 2).sum().item()) / (float((Delta_H.norm(dim=-1) ** 2).sum().item()) + 1e-8))

            if lyr in self.decision_layers:
                Ht_c = Ht - Ht.mean(dim=0, keepdim=True)
                H0_c = H0 - H0.mean(dim=0, keepdim=True)
                Ht_ang = Ht_c / (Ht_c.norm(dim=-1, keepdim=True) + 1e-7)
                H0_ang = H0_c / (H0_c.norm(dim=-1, keepdim=True) + 1e-7)
                V0_a, _ = self._fit_basis(H0_ang)
                Vt_a, _ = self._fit_basis(Ht_ang)
                r_eff = min(V0_a.shape[1], Vt_a.shape[1])
                overlaps.append(float((torch.norm(V0_a.T @ Vt_a, p="fro") ** 2 / max(r_eff, 1)).item()))

                Ht_cpu = Ht_ang.cpu()
                centroids, dispersions = [], []
                for c in self.unique_classes:
                    mask = (self.classes == c)
                    if not np.any(mask):
                        continue
                    ch = Ht_cpu[mask]
                    mu = ch.mean(dim=0)
                    centroids.append(mu)
                    dispersions.append((ch - mu).norm(dim=-1).mean().item())
                radii.append(float(np.mean(dispersions)))
                if len(centroids) > 1:
                    dist_m = torch.cdist(torch.stack(centroids), torch.stack(centroids), p=2)
                    dist_m.fill_diagonal_(float("inf"))
                    margins.append(float(dist_m.min(dim=1).values.mean().item()))
                else:
                    margins.append(1.0)
                if lyr == self.decision_layers[-1] and centroids:
                    last_centroids = torch.stack(centroids).numpy()

        m_ov, m_rad, m_mar = float(np.mean(overlaps)), float(np.mean(radii)), float(np.mean(margins))
        raw_mei = m_rad / (max(m_mar, 1e-5) * max(m_ov, 1e-3))
        return {
            "drift_scalar": float(np.mean(scalar_d)),
            "drift_subspace": float(np.mean(sub_d)),
            "drift_subspace_pristine": float(np.mean(sub_pris_d)),
            "drift_nullspace": float(np.mean(null_d)),
            "null_energy_ratio": float(np.mean(null_e_rat)),
            "subspace_preservation": m_ov,
            "radius": m_rad,
            "margin": m_mar,
            "mei_raw": raw_mei,
            "mei_rel": raw_mei / self.initial_mei if self.initial_mei is not None else 1.0,
            "centroids": last_centroids,
        }


def compute_binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    if len(y_true) < 4 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    s_scores = y_score[order]
    i = 0
    while i < len(s_scores):
        j = i
        while j + 1 < len(s_scores) and s_scores[j + 1] == s_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def compute_silence_diagnostics(
    acc_a: List[float],
    signal: List[float],
    tau: float,
    split_chunk: int = 15,
    drop_event_pp: float = 0.01,
) -> Dict[str, Any]:
    """Quantifies early vs late sensitivity, predictive corr, AUROC, and false-negative rate."""
    acc = np.array(acc_a, dtype=float)
    sig = np.array(signal, dtype=float)
    d_sig = np.diff(sig)
    drops_next = -np.diff(acc)

    def _window_stats(s_idx: int, e_idx: int) -> Dict[str, Any]:
        if e_idx - s_idx < 3:
            return {}
        ds = d_sig[s_idx:e_idx]
        sn = sig[s_idx + 1 : e_idx + 1]
        dr = drops_next[s_idx:e_idx]
        pos_drop = np.maximum(0.0, dr)
        sensitivity = float(np.sum(np.maximum(0.0, ds)) / max(np.sum(pos_drop), 1e-6))

        if len(ds) > 3 and np.std(ds[:-1]) > 1e-8 and np.std(dr[1:]) > 1e-8:
            pred_corr = float(np.corrcoef(ds[:-1], dr[1:])[0, 1])
        else:
            pred_corr = 0.0

        y_bin = (dr >= drop_event_pp).astype(int)
        auroc_level = compute_binary_auroc(y_bin, sn)
        auroc_vel = compute_binary_auroc(y_bin, ds)

        events = dr >= drop_event_pp
        fnr = float(np.mean(sn[events] < tau)) if np.any(events) else 0.0
        return {
            "mean_drop_pp": float(np.mean(pos_drop) * 100.0),
            "mean_signal": float(np.mean(sn)),
            "sensitivity": sensitivity,
            "predictive_corr_lag1": pred_corr,
            "auroc_level": auroc_level,
            "auroc_velocity": auroc_vel,
            "false_negative_rate": fnr,
        }

    return {
        "early": _window_stats(0, min(split_chunk, len(d_sig))),
        "late": _window_stats(min(split_chunk, len(d_sig)), len(d_sig)),
    }


# =============================================================================
# 5. INDEPENDENT CALIBRATION PHASE (NO POST-HOC TUNING LEAKAGE)
# =============================================================================

DEFAULT_THRESHOLDS = {
    "tau_scalar": 0.028,
    "vel_scalar": 0.008,
    "tau_subspace": 0.055,
    "vel_subspace": 0.020,
    "tau_mei": 1.65,
    "mei_hysteresis": 0.12,
    "calibrated_on_seed": None,
}


def run_calibration_phase(args, paths: Dict[str, str], device: torch.device) -> Dict[str, Any]:
    """
    Runs an open-loop calibration trajectory on an independent seed (`args.seed + 1000`)
    using 5-step early resolution (steps 0..100) to derive and freeze early-warning
    thresholds before evaluation.
    """
    if args.thresholds_file and os.path.exists(args.thresholds_file):
        with open(args.thresholds_file, "r") as f:
            th = json.load(f)
        with open(paths["thresholds"], "w") as f:
            json.dump(th, f, indent=4)
        logger.info(f"Loaded frozen thresholds from {args.thresholds_file}")
        return th

    if os.path.exists(paths["thresholds"]):
        with open(paths["thresholds"], "r") as f:
            return json.load(f)

    calib_seed = args.seed + 1000
    logger.info(f"=== Running Independent Calibration Phase (calib_seed={calib_seed}) ===")
    set_seed(calib_seed)
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id

    cdata = load_canonical_banking_clinc_data(
        tokenizer, args.train_samples, args.eval_samples,
        args.manifold_classes, max(16, args.samples_per_class), args.samples_per_class, calib_seed,
    )
    la_tr = make_loader(cdata["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(cdata["ds_a_test"], args.batch_size, pad_id, shuffle=False)
    calib_ckpt = os.path.join(paths["checkpoints"], "skill_a_calib.pt")
    _, acc_a_init, _ = get_or_train_skill_a(model, la_tr, la_te, args, device, calib_ckpt)

    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(cdata["ds_b_train"], args.batch_size, pad_id, total_steps, calib_seed)
    scalar_probe = make_canonical_scalar_probe(model, tokenizer, cdata, device)
    manifold_probe = ManifoldProbe(
        model, tokenizer, cdata["sentinel_manifold"], DEFAULT_PROBE_LAYERS, DECISION_LAYERS, device,
        rank_subspace=min(8, max(2, args.manifold_classes - 1)),
    )
    manifold_probe.calibrate_baseline()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

    d_scalar_early, d_sub_early, acc_early, steps_early = [0.0], [0.0], [acc_a_init], [0]
    d_scalar_ch, d_sub_ch, mei_ch, acc_ch = [0.0], [0.0], [1.0], [acc_a_init]

    for step in range(1, total_steps + 1):
        model.train()
        execute_training_step(model, opt, sched, b_stream[step - 1], None, device, 0.0, 1.0)
        if step <= 100 and step % 5 == 0:
            s_v = scalar_probe.compute_drift()["pristine_mean"]
            m_v = manifold_probe.compute_metrics()
            a_v, _ = evaluate_retention(model, la_te, device)
            d_scalar_early.append(s_v); d_sub_early.append(m_v["drift_subspace"])
            acc_early.append(a_v); steps_early.append(step)
        if step % args.chunk_size == 0:
            s_v = scalar_probe.compute_drift()["pristine_mean"]
            m_v = manifold_probe.compute_metrics()
            a_v, _ = evaluate_retention(model, la_te, device)
            d_scalar_ch.append(s_v); d_sub_ch.append(m_v["drift_subspace"])
            mei_ch.append(m_v["mei_rel"]); acc_ch.append(a_v)

    early_idx = next((i for i, a in enumerate(acc_early) if i > 0 and a <= acc_a_init * 0.95), 2)
    pre_idx = max(1, early_idx - 1)
    tau_scalar = float(np.clip(d_scalar_early[pre_idx], 0.008, 0.022))
    tau_sub = float(np.clip(d_sub_early[early_idx], 0.045, 0.070))

    pos_vel_s = [max(0.0, d_scalar_ch[i] - d_scalar_ch[i - 1]) for i in range(1, min(len(d_scalar_ch), 10))]
    vel_scalar = float(np.clip(np.percentile(pos_vel_s, 60), 0.004, 0.012))
    pos_vel_sub = [max(0.0, d_sub_ch[i] - d_sub_ch[i - 1]) for i in range(1, min(len(d_sub_ch), 10))]
    vel_sub = float(np.clip(np.percentile(pos_vel_sub, 65), 0.015, 0.028))

    tau_mei = float(np.clip(np.percentile(mei_ch[2:], 50), 1.50, 1.75))

    frozen = {
        "tau_scalar": round(tau_scalar, 4),
        "vel_scalar": round(vel_scalar, 4),
        "tau_subspace": round(tau_sub, 4),
        "vel_subspace": round(vel_sub, 4),
        "tau_mei": round(tau_mei, 3),
        "mei_hysteresis": 0.16,
        "calibrated_on_seed": calib_seed,
        "calib_early_step": int(steps_early[pre_idx]),
    }
    with open(paths["thresholds"], "w") as f:
        json.dump(frozen, f, indent=4)
    logger.info(f"[Calibration Frozen]: {frozen}")
    del model, opt
    clean_gpu()
    return frozen


# =============================================================================
# 6. EXPERIMENT 4.1: EARLY WARNING VALIDATION (CANONICAL SCALAR PROBE)
# =============================================================================

def plot_exp_4_1(traces: Dict[str, Any], target_tau: float, fig_dir: str):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(23, 6.2), gridspec_kw={"wspace": 0.32})
    steps = np.array(traces["step"])
    acc_a = np.array([x * 100.0 for x in traces["acc_a"]])
    drift = np.array(traces["drift_sensor"])

    mask = steps <= 80
    s_plot, a_plot, d_plot = steps[mask], acc_a[mask], drift[mask]

    acc_drop_thresh = a_plot[0] * 0.85
    tc = next((int(s) for s, d in zip(s_plot, d_plot) if s > 0 and d >= target_tau), int(s_plot[1]))
    dc = next((int(s) for s, a in zip(s_plot, a_plot) if a <= acc_drop_thresh), int(s_plot[-1]))

    ax1 = axes[0]
    ax1_t = ax1.twinx()
    ax1.set_ylim(min(a_plot) - 8.5, max(a_plot) + 14.5)
    ax1_t.set_ylim(-0.008, max(d_plot) * 1.18)

    ax1.axvspan(0, tc, color="#2980b9", alpha=0.06)
    ax1.axvspan(tc, dc, color="#f39c12", alpha=0.16)
    ax1.axvspan(dc, max(s_plot), color="#c0392b", alpha=0.06)
    ax1.axvline(tc, color="#2980b9", ls=":", lw=1.4)
    ax1.axvline(dc, color="#c0392b", ls=":", lw=1.4)

    y_top = max(a_plot) + 10.8
    if tc > 0:
        ax1.text(tc / 2.0, max(a_plot) + 5.8, "Phase I\nLatent", ha="center", va="center", color="#2980b9", weight="bold", fontsize=8.8)
    if dc > tc:
        ax1.text((tc + dc) / 2.0, y_top, "Phase II\nWarning Window", ha="center", va="center", color="#d35400", weight="bold", fontsize=8.8)
        y_arr = max(a_plot) + 2.2
        ax1.annotate("", xy=(dc, y_arr), xytext=(tc, y_arr), arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=1.8))
        ax1.text((tc + dc) / 2.0, y_arr + 2.3, f"Lead $\\Delta t = +{dc - tc}$ Steps",
                 ha="center", weight="bold", fontsize=8.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2c3e50", alpha=0.95))
    ax1.text((dc + max(s_plot)) / 2.0, y_top, "Phase III\nCollapse", ha="center", va="center", color="#c0392b", weight="bold", fontsize=8.8)

    p1, = ax1.plot(s_plot, a_plot, color="#c0392b", marker="o", lw=2.2, ms=5.5, label=r"Held-Out $\mathrm{Acc}_A$")
    p2, = ax1_t.plot(s_plot, d_plot, color="#2980b9", marker="s", ls="--", lw=2.2, ms=5.5, label=r"Canonical Layer-18 Drift $D_{\mathrm{scalar}}(t)$")
    ax1.set_xlabel("Adaptation Step ($\\mathrm{lr}_B=1.2\\times 10^{-4}$)", weight="bold")
    ax1.set_ylabel(r"Held-Out Accuracy $\mathrm{Acc}_A$ (%)", color="#c0392b", weight="bold")
    ax1_t.set_ylabel(r"Cosine Drift $D_{\mathrm{scalar}}(t)$", color="#2980b9", weight="bold")
    ax1.set_title("(a) Semantic drift accelerates faster than accuracy degrades", weight="bold", pad=12)
    ax1.legend(handles=[p1, p2], loc="lower left", frameon=True)

    ax2 = axes[1]
    tau_sweep = np.linspace(0.004, max(0.050, float(np.max(d_plot))), 100)
    lead_times = np.array([max(0, dc - next((int(s) for s, d in zip(s_plot, d_plot) if s > 0 and d >= t), dc)) for t in tau_sweep])
    ax2.step(tau_sweep, lead_times, where="post", color="#16a085", lw=2.5, label=r"Lead Horizon $\Delta t(\tau)$")
    ax2.fill_between(tau_sweep, 0, lead_times, step="post", color="#16a085", alpha=0.14)
    target_lead = int(lead_times[np.argmin(np.abs(tau_sweep - target_tau))])
    ax2.scatter([target_tau], [target_lead], color="#d35400", s=85, zorder=5, edgecolors="black")
    ax2.axvline(target_tau, color="#d35400", ls="--", lw=1.5)
    ax2.annotate(f"Calibrated $\\tau = {target_tau:.3f}$\nLead: +{target_lead} Steps",
                 xy=(target_tau, target_lead), xytext=(target_tau + 0.008, target_lead + max(2.5, int(max(lead_times) * 0.15))),
                 arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.5), weight="bold", color="#d35400",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d35400", alpha=0.95))
    ax2.set_xlabel(r"Drift Threshold $\tau$", weight="bold"); ax2.set_ylabel("Advance Lead Time (Steps)", weight="bold")
    ax2.set_title("(b) Yielding an operational rehearsal window across thresholds", weight="bold", pad=12)
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "exp4_1_early_warning.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "exp4_1_early_warning.pdf"), bbox_inches="tight")
    plt.close(fig)


def run_exp_4_1(args, paths: Dict[str, str], thresholds: Dict[str, Any]):
    metrics_path = os.path.join(paths["results"], "exp4_1_early_warning_traces.json")
    if args.plot_only:
        with open(metrics_path, "r") as f:
            plot_exp_4_1(json.load(f)["traces"], thresholds["tau_scalar"], paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id
    data = load_canonical_banking_clinc_data(tokenizer, args.train_samples, args.eval_samples, args.manifold_classes, 16, args.samples_per_class, args.seed)
    la_tr = make_loader(data["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(data["ds_a_test"], args.batch_size, pad_id, shuffle=False)
    lb_te = make_loader(data["ds_b_test"], args.batch_size, pad_id, shuffle=False)
    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(data["ds_b_train"], args.batch_size, pad_id, total_steps, args.seed)

    base_sd, acc_a_init, loss_a_init = get_or_train_skill_a(model, la_tr, la_te, args, device, paths["skill_a_ckpt"])
    set_peft_model_state_dict(model, base_sd)
    acc_b_init, loss_b_init = evaluate_retention(model, lb_te, device)

    scalar_probe = make_canonical_scalar_probe(model, tokenizer, data, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

    traces = {
        "step": [0], "chunk": [0.0], "drift_sensor": [0.0],
        "acc_a": [acc_a_init], "loss_a": [loss_a_init],
        "acc_b": [acc_b_init], "loss_b": [loss_b_init],
    }

    for step in range(1, total_steps + 1):
        model.train()
        execute_training_step(model, opt, sched, b_stream[step - 1], None, device, 0.0, 1.0)
        if (step <= 100 and step % 5 == 0) or (step > 100 and step % args.chunk_size == 0):
            d_val = scalar_probe.compute_drift()["pristine_mean"]
            acc_a, loss_a = evaluate_retention(model, la_te, device)
            acc_b, loss_b = evaluate_retention(model, lb_te, device)
            traces["step"].append(step)
            traces["chunk"].append(step / float(args.chunk_size))
            traces["drift_sensor"].append(d_val)
            traces["acc_a"].append(acc_a); traces["loss_a"].append(loss_a)
            traces["acc_b"].append(acc_b); traces["loss_b"].append(loss_b)
            logger.info(f"[4.1] Step {step:03d} | D_scalar(L18,K32): {d_val:.4f} | Acc_A: {acc_a*100:.2f}%")

    chunk_idx = [i for i, s in enumerate(traces["step"]) if s % args.chunk_size == 0]
    silence = compute_silence_diagnostics(
        [traces["acc_a"][i] for i in chunk_idx],
        [traces["drift_sensor"][i] for i in chunk_idx],
        thresholds["tau_scalar"],
    )
    with open(metrics_path, "w") as f:
        json.dump({"traces": traces, "silence_diagnostics": silence, "thresholds": thresholds}, f, indent=4)
    plot_exp_4_1(traces, thresholds["tau_scalar"], paths["figures"])
    del model, opt
    clean_gpu()


# =============================================================================
# 7. EXPERIMENTS 4.2 & 4.4: PARETO BENCHMARK ENGINE (FIXED SKILL-B EXPOSURE)
# =============================================================================

def execute_pareto_policy_run(
    policy_name: str,
    base_state_dict: Dict[str, torch.Tensor],
    model, tokenizer, data: Dict[str, Any],
    b_stream: List[Dict[str, Any]],
    r_items: List[Dict[str, Any]],
    loader_a_test: DataLoader, loader_b_test: DataLoader,
    thresholds: Dict[str, Any], args, device: torch.device,
    random_active_chunks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    logger.info(f"\n{'='*70}\n[POLICY BENCHMARK]: {policy_name.upper()}\n{'='*70}")
    set_peft_model_state_dict(model, base_state_dict)
    pad_id = tokenizer.pad_token_id

    need_scalar = policy_name in ("no_replay", "sentinel_probing")
    need_manifold = policy_name in ("no_replay", "sentinel_probing_manifold")

    scalar_probe = make_canonical_scalar_probe(model, tokenizer, data, device) if need_scalar else None
    manifold_probe = (
        ManifoldProbe(
            model, tokenizer, data["sentinel_manifold"], DEFAULT_PROBE_LAYERS, DECISION_LAYERS, device,
            rank_subspace=min(8, max(2, len({x["class_id"] for x in data["sentinel_manifold"]}) - 1)),
        )
        if need_manifold else None
    )
    if manifold_probe is not None:
        manifold_probe.calibrate_baseline()

    forecast_batch = (
        next(iter(make_loader(data["ds_rehearsal"], min(64, len(data["ds_rehearsal"])), pad_id, shuffle=False)))
        if policy_name == "sample_forecasting" else None
    )
    forecast_tokens = int(forecast_batch["attention_mask"].sum().item()) if forecast_batch is not None else 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 10, args.num_chunks * args.chunk_size)
    model_params = sum(p.numel() for p in model.parameters())

    acc_a_init, loss_a_init = evaluate_retention(model, loader_a_test, device)
    acc_b_init, loss_b_init = evaluate_retention(model, loader_b_test, device)
    init_geom = manifold_probe.compute_metrics() if manifold_probe is not None else {
        "radius": 0.0, "margin": 1.0, "subspace_preservation": 1.0,
    }

    history = {
        "chunk": [0], "step": [0],
        "acc_a": [acc_a_init], "loss_a": [loss_a_init],
        "acc_b": [acc_b_init], "loss_b": [loss_b_init],
        "drift_scalar_local": [0.0], "drift_scalar_pristine": [0.0],
        "drift_subspace": [0.0], "drift_subspace_pristine": [0.0],
        "drift_nullspace": [0.0], "null_energy_ratio": [0.0],
        "radius": [init_geom["radius"]], "margin": [init_geom["margin"]],
        "subspace_preservation": [init_geom["subspace_preservation"]], "mei_rel": [1.0],
        "replay_tokens_chunk": [0], "cumulative_replay_tokens": [0], "total_compute_gflops": [0.0],
    }

    controller = ReplayController(w_replay=2, c_cool=2)
    prev_d_local, prev_d_sub, d_sub_int = 0.0, 0.0, 0.0
    last_post_replay_mei, has_replayed_m = 1.0, False
    rehearse_next_chunk, initial_cand_loss = False, None
    rand_set = set(random_active_chunks or [])

    base_flops, replay_flops, mon_flops = 0.0, 0.0, 0.0
    skill_b_tokens, skill_a_tokens, skill_b_prompts, skill_a_prompts, opt_steps = 0, 0, 0, 0, 0
    actuated_chunks = []
    b_idx, r_idx = 0, 0

    for chunk in range(1, args.num_chunks + 1):
        if policy_name in ("sentinel_probing", "sentinel_probing_manifold"):
            active_replay = controller.step_chunk_start()
        elif policy_name == "no_replay":
            active_replay = False
        elif policy_name == "uniform_20":
            active_replay = True
        elif policy_name == "periodic_c3":
            active_replay = (chunk % 3 == 0)
        elif policy_name == "random_matched":
            active_replay = (chunk in rand_set)
        elif policy_name == "sample_forecasting":
            active_replay = rehearse_next_chunk
            rehearse_next_chunk = False
        else:
            raise ValueError(policy_name)

        if active_replay and policy_name != "uniform_20":
            actuated_chunks.append(chunk)

        model.train()
        chunk_replay_tokens = 0
        for step_in_chunk in range(args.chunk_size):
            b_items = b_stream[b_idx]["batch_items"]
            b_idx += 1
            opt_steps += 1

            if policy_name == "uniform_20":
                n_a = 1 if (step_in_chunk % 5 != 4) else 0
            elif active_replay:
                n_a = args.batch_size // 2
            else:
                n_a = 0

            n_b = args.batch_size - n_a
            sel_b = b_items[:n_b]
            sel_a = [r_items[(r_idx + k) % len(r_items)] for k in range(n_a)]
            r_idx += n_a

            b_toks, a_toks, nb_used, na_used = execute_slot_budgeted_step(
                model, optimizer, scheduler, sel_b, sel_a, pad_id, device
            )
            skill_b_tokens += b_toks
            skill_a_tokens += a_toks
            skill_b_prompts += nb_used
            skill_a_prompts += na_used
            chunk_replay_tokens += a_toks
            base_flops += 6.0 * model_params * b_toks
            replay_flops += 6.0 * model_params * a_toks

        s_res = scalar_probe.compute_drift() if scalar_probe is not None else {"local_mean": 0.0, "pristine_mean": 0.0}
        geom = manifold_probe.compute_metrics() if manifold_probe is not None else {
            "drift_subspace": 0.0, "drift_subspace_pristine": 0.0, "drift_nullspace": 0.0,
            "null_energy_ratio": 0.0, "radius": 0.0, "margin": 1.0,
            "subspace_preservation": 1.0, "mei_rel": 1.0,
        }
        d_loc, d_pris = s_res["local_mean"], s_res["pristine_mean"]
        d_sub = geom["drift_subspace"]

        if policy_name == "sentinel_probing":
            mon_flops += 2.0 * model_params * scalar_probe.num_tokens
            d_vel = max(0.0, d_loc - prev_d_local) if prev_d_local > 0.0 else 0.0
            prev_d_local = d_loc
            if controller.just_finished_window:
                scalar_probe.reset_local_reference()
                prev_d_local, d_loc = 0.0, 0.0
            if controller.can_evaluate_trigger():
                if (d_loc >= thresholds["tau_scalar"]) or (d_vel >= thresholds["vel_scalar"]):
                    controller.fire_trigger()

        elif policy_name == "sentinel_probing_manifold":
            mon_flops += 2.0 * model_params * manifold_probe.num_tokens
            d_vel = max(0.0, d_sub - prev_d_sub) if prev_d_sub > 0.0 else 0.0
            prev_d_sub = d_sub
            if not active_replay:
                d_sub_int += d_sub
            if controller.just_finished_window:
                manifold_probe.reset_local_reference()
                prev_d_sub, d_sub_int = 0.0, 0.0
                last_post_replay_mei = geom["mei_rel"]
                has_replayed_m = True
            elif controller.cooldown_remaining > 0 and not active_replay:
                last_post_replay_mei = min(last_post_replay_mei, geom["mei_rel"])
            if controller.can_evaluate_trigger():
                mei_delta = (geom["mei_rel"] - last_post_replay_mei) if has_replayed_m else 0.0
                trig_sub = (d_sub >= thresholds["tau_subspace"]) or (d_vel >= thresholds["vel_subspace"])
                trig_mei = (mei_delta >= thresholds["mei_hysteresis"]) or (
                    geom["mei_rel"] >= thresholds["tau_mei"] and (not has_replayed_m or mei_delta > 0.03)
                )
                if trig_sub or trig_mei:
                    controller.fire_trigger()

        elif policy_name == "sample_forecasting":
            mon_flops += 2.0 * model_params * forecast_tokens
            with torch.no_grad():
                model.eval()
                cand_loss = model(
                    input_ids=forecast_batch["input_ids"].to(device),
                    attention_mask=forecast_batch["attention_mask"].to(device),
                    labels=forecast_batch["labels"].to(device),
                ).loss.item()
            if initial_cand_loss is None:
                initial_cand_loss = cand_loss
            if cand_loss > initial_cand_loss * 1.25:
                rehearse_next_chunk = True

        acc_a, loss_a = evaluate_retention(model, loader_a_test, device)
        acc_b, loss_b = evaluate_retention(model, loader_b_test, device)
        tot_gflops = (base_flops + replay_flops + mon_flops) / 1e9

        history["chunk"].append(chunk); history["step"].append(opt_steps)
        history["acc_a"].append(acc_a); history["loss_a"].append(loss_a)
        history["acc_b"].append(acc_b); history["loss_b"].append(loss_b)
        history["drift_scalar_local"].append(d_loc); history["drift_scalar_pristine"].append(d_pris)
        history["drift_subspace"].append(d_sub); history["drift_subspace_pristine"].append(geom["drift_subspace_pristine"])
        history["drift_nullspace"].append(geom["drift_nullspace"]); history["null_energy_ratio"].append(geom["null_energy_ratio"])
        history["radius"].append(geom["radius"]); history["margin"].append(geom["margin"])
        history["subspace_preservation"].append(geom["subspace_preservation"]); history["mei_rel"].append(geom["mei_rel"])
        history["replay_tokens_chunk"].append(chunk_replay_tokens)
        history["cumulative_replay_tokens"].append(skill_a_tokens)
        history["total_compute_gflops"].append(tot_gflops)

    return {
        "policy": policy_name,
        "initial_acc_a": float(acc_a_init),
        "final_acc_a": float(history["acc_a"][-1]),
        "final_acc_b": float(history["acc_b"][-1]),
        "stream_auc_a": float(np.mean(history["acc_a"])),
        "rar": float(history["acc_a"][-1] / max(acc_a_init, 1e-5)),
        "total_optimizer_steps": int(opt_steps),
        "skill_b_prompts": int(skill_b_prompts),
        "skill_a_prompts": int(skill_a_prompts),
        "skill_b_tokens": int(skill_b_tokens),
        "total_replay_tokens": int(skill_a_tokens),
        "active_chunks_count": len(actuated_chunks),
        "actuated_chunks": actuated_chunks,
        "total_compute_gflops": float((base_flops + replay_flops + mon_flops) / 1e9),
        "base_compute_gflops": float(base_flops / 1e9),
        "replay_compute_gflops": float(replay_flops / 1e9),
        "monitoring_compute_gflops": float(mon_flops / 1e9),
        "silence_scalar": compute_silence_diagnostics(history["acc_a"], history["drift_scalar_local"], thresholds["tau_scalar"]) if need_scalar else {},
        "silence_manifold": compute_silence_diagnostics(history["acc_a"], history["mei_rel"], thresholds["tau_mei"]) if need_manifold else {},
        "history": history,
    }




def plot_exp_4_2(results: Dict[str, Dict[str, Any]], thresholds: Dict[str, Any], fig_dir: str):
    from matplotlib.ticker import MultipleLocator, FuncFormatter

    DISPLAY = {
        "sentinel_probing": "Sentinel Probing",
        "sample_forecasting": "Sample Forecasting",
        "periodic_c3": "Periodic (c=3)",
        "uniform_20": "Uniform (20%)",
        "random_matched": "Random Matched",
        "no_replay": "No Replay"
    }

    COLORS = {
        "no_replay": "#6c757d",
        "uniform_20": "#ff7f0e",
        "periodic_c3": "#9467bd",
        "random_matched": "#8c564b",
        "sample_forecasting": "#d62728",
        "sentinel_probing": "#1f77b4"
    }

    MARKERS = {
        "no_replay": "X",
        "uniform_20": "s",
        "periodic_c3": "^",
        "random_matched": "D",
        "sample_forecasting": "v",
        "sentinel_probing": "o"
    }

    OFFSETS = {
        "no_replay": (4, -14),
        "uniform_20": (0, 10),
        "periodic_c3": (14, -14),
        "random_matched": (0, 10),
        "sample_forecasting": (0, 10),
        "sentinel_probing": (-12, 10),
    }

    fig = plt.figure(figsize=(22, 6.5))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[0.95, 1.15, 1.15],
        wspace=0.35
    )

    # ---------------------------------------------------------
    # (a) Compute overhead
    # ---------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.invert_yaxis()

    ordered = sorted(
        [
            k for k in results
            if k in {
                "no_replay", "uniform_20", "periodic_c3",
                "random_matched", "sample_forecasting",
                "sentinel_probing"
            }
        ],
        key=lambda k: results[k]["total_compute_gflops"],
        reverse=True
    )

    y_pos = np.arange(len(ordered))
    bg = [results[k]["base_compute_gflops"] for k in ordered]
    rg = [results[k]["replay_compute_gflops"] for k in ordered]
    mg = [results[k]["monitoring_compute_gflops"] for k in ordered]

    ax_a.barh(
        y_pos, bg, color="#a6a6a6",
        edgecolor="black", label="Base Skill-B"
    )
    ax_a.barh(
        y_pos, rg, left=bg, color="#1f77b4",
        edgecolor="black", label="Replay"
    )
    ax_a.barh(
        y_pos, mg,
        left=[b + r for b, r in zip(bg, rg)],
        color="#ff7f0e", edgecolor="black",
        label="Monitoring"
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([
        textwrap.fill(DISPLAY[k], 12) for k in ordered
    ])

    ax_a.set_xlabel("Total Compute (GFLOPs)")

    ax_a.set_title(
        "(a) Sentinel probing adds some monitoring overhead",
        weight="bold",
        loc="center"
    )

    ax_a.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x / 1000:g}k")
    )

    ax_a.margins(x=0.08)
    ax_a.legend(loc="lower right")

    # ---------------------------------------------------------
    # (b) Stability-plasticity frontier
    # ---------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])

    for k, d in results.items():
        xr = d["final_acc_a"] * 100.0
        ya = d["final_acc_b"] * 100.0

        ax_b.scatter(
            xr, ya,
            color=COLORS.get(k, "black"),
            marker=MARKERS.get(k, "o"),
            s=140,
            edgecolors="black",
            zorder=5
        )

        ax_b.annotate(
            DISPLAY.get(k, k),
            (xr, ya),
            textcoords="offset points",
            xytext=OFFSETS.get(k, (0, 10)),
            ha="center",
            fontsize=8.2
        )

    ax_b.set_xlabel("Skill A Retention (%)")
    ax_b.set_ylabel("Skill B Acquisition (%)")

    ax_b.set_title(
        "(b) It achieves good retention at minimal acquisition loss",
        weight="bold",
        loc="center"
    )

    ax_b.xaxis.set_major_locator(MultipleLocator(5))
    ax_b.yaxis.set_major_locator(MultipleLocator(5))

    ax_b.grid(True, ls="--", alpha=0.5)

    # ---------------------------------------------------------
    # (c) Sentinel drift and late-stage forgetting
    # ---------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs[2],
        height_ratios=[1.9, 1.0],
        hspace=0.14
    )

    ax_ct = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1])

    s_d = results.get("sentinel_probing", {})
    nr_d = results.get("no_replay", {})

    chunks = (s_d or nr_d)["history"]["chunk"]

    if nr_d:
        ax_ct.plot(
            chunks,
            [v * 100 for v in nr_d["history"]["acc_a"]],
            color=COLORS["no_replay"],
            ls=":",
            lw=1.8,
            label="No Replay"
        )

    if s_d:
        acc_s = [v * 100 for v in s_d["history"]["acc_a"]]

        ax_ct.plot(
            chunks, acc_s,
            color=COLORS["sentinel_probing"],
            lw=2.4,
            label="Sentinel Scalar"
        )

        ax_cb.plot(
            chunks,
            s_d["history"]["drift_scalar_local"],
            color="#1f77b4",
            lw=1.8,
            label=r"Local Drift $D_{\mathrm{loc}}(t)$"
        )

        ax_cb.axhline(
            thresholds["tau_scalar"],
            color="crimson",
            ls="--",
            lw=1.2,
            label=rf"$\tau={thresholds['tau_scalar']:.3f}$"
        )

        for act in s_d.get("actuated_chunks", []):
            ax_ct.axvspan(
                act - 0.45, act + 0.45,
                color="#1f77b4", alpha=0.15
            )
            ax_cb.axvspan(
                act - 0.45, act + 0.45,
                color="#1f77b4", alpha=0.15
            )

        silent_start = 22
        silent_end = max(chunks)

        ax_ct.axvspan(
            silent_start, silent_end,
            color="crimson", alpha=0.10
        )
        ax_cb.axvspan(
            silent_start, silent_end,
            color="crimson", alpha=0.10
        )

    ax_ct.set_ylabel("Skill A Accuracy (%)")
    ax_ct.legend(loc="lower left")
    plt.setp(ax_ct.get_xticklabels(), visible=False)

    ax_cb.set_xlabel("Chunk")
    ax_cb.set_ylabel(r"$D_{\mathrm{loc}}(t)$")
    ax_cb.legend(loc="upper left")

    ax_ct.set_title(
        "(c) But the trigger goes silent in later stages despite the slow forgetting",
        weight="bold",
        loc="center"
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------
    plt.savefig(
        os.path.join(fig_dir, "exp4_2_pareto_frontier.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
        os.path.join(fig_dir, "exp4_2_pareto_frontier.pdf"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)





def plot_exp_4_4(results: Dict[str, Dict[str, Any]], thresholds: Dict[str, Any], fig_dir: str):
    from matplotlib.ticker import FuncFormatter

    DISPLAY = {
        "sentinel_probing_manifold": "Sentinel (Manifold)",
        "sentinel_probing": "Sentinel (Scalar)",
        "sample_forecasting": "Sample Forecast",
        "periodic_c3": "Periodic (c=3)",
        "uniform_20": "Uniform (20%)",
        "random_matched": "Random Matched",
        "no_replay": "No Replay"
    }

    COLORS = {
        "no_replay": "#6c757d",
        "uniform_20": "#ff7f0e",
        "periodic_c3": "#9467bd",
        "random_matched": "#8c564b",
        "sample_forecasting": "#d62728",
        "sentinel_probing": "#1f77b4",
        "sentinel_probing_manifold": "#2ca02c"
    }

    MARKERS = {
        "no_replay": "X",
        "uniform_20": "s",
        "periodic_c3": "^",
        "random_matched": "D",
        "sample_forecasting": "v",
        "sentinel_probing": "o",
        "sentinel_probing_manifold": "*"
    }

    OFFSETS = {
        "no_replay": (4, -14),
        "sample_forecasting": (0, 10),
        "periodic_c3": (-12, -18),
        "sentinel_probing": (-14, 10),
        "sentinel_probing_manifold": (12, -22),
        "uniform_20": (0, 10),
        "random_matched": (14, -14),
    }

    fig = plt.figure(figsize=(22, 6.5))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[0.95, 1.15, 1.15],
        wspace=0.35
    )

    # ---------------------------------------------------------
    # (a) Compute overhead
    # ---------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.invert_yaxis()

    ordered = sorted(
        [
            k for k in [
                "no_replay", "uniform_20", "periodic_c3",
                "random_matched", "sample_forecasting",
                "sentinel_probing", "sentinel_probing_manifold"
            ]
            if k in results
        ],
        key=lambda k: results[k]["total_compute_gflops"],
        reverse=True
    )

    y_pos = np.arange(len(ordered))

    bg = [results[k]["base_compute_gflops"] for k in ordered]
    rg = [results[k]["replay_compute_gflops"] for k in ordered]
    mg = [results[k]["monitoring_compute_gflops"] for k in ordered]

    ax_a.barh(
        y_pos, bg,
        color="#a6a6a6", edgecolor="black",
        label="Base Skill-B"
    )
    ax_a.barh(
        y_pos, rg, left=bg,
        color="#1f77b4", edgecolor="black",
        label="Replay"
    )
    ax_a.barh(
        y_pos, mg,
        left=[b + r for b, r in zip(bg, rg)],
        color="#ff7f0e", edgecolor="black",
        label="Monitoring"
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([DISPLAY[k] for k in ordered])

    ax_a.set_xlabel("Total Compute (GFLOPs)")

    ax_a.set_title(
        "(a) Manifold drift adds less overhead than scalar drift",
        weight="bold",
        loc="center"
    )

    ax_a.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x / 1000:g}k")
    )
    ax_a.margins(x=0.08)

    ax_a.legend(loc="lower right")

    # ---------------------------------------------------------
    # (b) Stability-plasticity frontier
    # ---------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])

    for k, d in results.items():
        xr = d["final_acc_a"] * 100.0
        ya = d["final_acc_b"] * 100.0

        ax_b.scatter(
            xr, ya,
            color=COLORS[k],
            marker=MARKERS[k],
            s=260 if k == "sentinel_probing_manifold" else 130,
            edgecolors="black",
            zorder=5
        )

        ax_b.annotate(
            DISPLAY[k],
            (xr, ya),
            textcoords="offset points",
            xytext=OFFSETS.get(k, (0, 10)),
            ha="center",
            fontsize=8.2,
            weight="bold" if k == "sentinel_probing_manifold" else "normal"
        )

    if "sentinel_probing" in results and "sentinel_probing_manifold" in results:
        sc = results["sentinel_probing"]
        gm = results["sentinel_probing_manifold"]

        sc_x = sc["final_acc_a"] * 100.0
        sc_y = sc["final_acc_b"] * 100.0

        gm_x = gm["final_acc_a"] * 100.0
        gm_y = gm["final_acc_b"] * 100.0

        delta_ret = gm_x - sc_x
        delta_acq = gm_y - sc_y

        ax_b.annotate(
            "",
            xy=(gm_x, gm_y),
            xytext=(sc_x, sc_y),
            arrowprops=dict(
                arrowstyle="->",
                color="#333333",
                lw=1.7,
                connectionstyle="arc3,rad=-0.30"
            ),
            zorder=4
        )

        mid_x = (sc_x + gm_x) / 2
        mid_y = (sc_y + gm_y) / 2

        change_label = (
            f"Retention: {delta_ret:+.1f} pp\n"
            f"Acquisition: {delta_acq:+.1f} pp"
        )

        ax_b.annotate(
            change_label,
            xy=(mid_x, mid_y),
            xytext=(35, 16),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.3",
                fc="white",
                ec="#aaaaaa",
                alpha=0.9
            ),
            zorder=6
        )

    ax_b.set_xlabel("Skill A Retention (%)")
    ax_b.set_ylabel("Skill B Acquisition (%)")

    ax_b.set_title(
        "(b) It improves retention at a minimal acquisition compromise",
        weight="bold",
        loc="center"
    )

    ax_b.grid(True, ls="--", alpha=0.5)

    # ---------------------------------------------------------
    # (c) Manifold drift and forgetting
    # ---------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs[2],
        height_ratios=[1.9, 1.0],
        hspace=0.14
    )

    ax_ct = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1])

    gm = results.get("sentinel_probing_manifold", {})
    sc = results.get("sentinel_probing", {})
    nr = results.get("no_replay", {})

    chunks = (gm or sc or nr)["history"]["chunk"]

    if nr:
        ax_ct.plot(
            chunks,
            [v * 100 for v in nr["history"]["acc_a"]],
            color=COLORS["no_replay"],
            ls=":",
            lw=1.8,
            label="No Replay"
        )

    if sc:
        ax_ct.plot(
            chunks,
            [v * 100 for v in sc["history"]["acc_a"]],
            color=COLORS["sentinel_probing"],
            ls="--",
            lw=1.8,
            label="Sentinel Scalar"
        )

    if gm:
        ax_ct.plot(
            chunks,
            [v * 100 for v in gm["history"]["acc_a"]],
            color=COLORS["sentinel_probing_manifold"],
            lw=2.4,
            label="Sentinel Manifold"
        )

        ax_cbr = ax_cb.twinx()

        l1, = ax_cb.plot(
            chunks,
            gm["history"]["drift_subspace"],
            color="#ff7f0e",
            lw=1.8,
            label=r"$D_{\mathrm{subspace}}$"
        )

        l2 = ax_cb.axhline(
            thresholds["tau_subspace"],
            color="black",
            ls=":",
            lw=1.2,
            label=rf"$\tau_{{sub}}={thresholds['tau_subspace']:.3f}$"
        )

        l3, = ax_cbr.plot(
            chunks,
            gm["history"]["mei_rel"],
            color="#6a3d9a",
            lw=1.8,
            label=r"$\mathrm{MEI}_{\mathrm{rel}}$"
        )

        l4 = ax_cbr.axhline(
            thresholds["tau_mei"],
            color="#6a3d9a",
            ls="--",
            lw=1.2,
            label=rf"$\tau_{{MEI}}={thresholds['tau_mei']:.2f}$"
        )

        for act in gm.get("actuated_chunks", []):
            ax_ct.axvspan(
                act - 0.45, act + 0.45,
                color="#2ca02c", alpha=0.18
            )
            ax_cb.axvspan(
                act - 0.45, act + 0.45,
                color="#2ca02c", alpha=0.18
            )

        ax_cb.legend(
            [l1, l2, l3, l4],
            [l.get_label() for l in [l1, l2, l3, l4]],
            loc="lower left",
            ncol=2,
            fontsize=6.8,
            frameon=True
        )

        ax_cbr.set_ylabel(
            r"$\mathrm{MEI}_{\mathrm{rel}}$",
            color="#6a3d9a"
        )

    ax_ct.set_ylabel("Skill A Accuracy (%)")
    ax_ct.legend(loc="lower left")
    plt.setp(ax_ct.get_xticklabels(), visible=False)

    ax_cb.set_xlabel("Chunk")
    ax_cb.set_ylabel(r"$D_{\mathrm{subspace}}$")

    ax_ct.set_title(
        "(c) Manifold drift prevents the late stage slow bleed",
        weight="bold",
        loc="center"
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------
    plt.savefig(
        os.path.join(fig_dir, "exp4_4_closed_loop_pareto.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
        os.path.join(fig_dir, "exp4_4_closed_loop_pareto.pdf"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)



def run_exp_4_2_or_4_4(args, paths: Dict[str, str], thresholds: Dict[str, Any], include_manifold: bool):
    fname = "exp4_4_pareto_metrics.json" if include_manifold else "exp4_2_pareto_metrics.json"
    metrics_path = os.path.join(paths["results"], fname)
    exp4_2_path = os.path.join(paths["results"], "exp4_2_pareto_metrics.json")

    if args.plot_only:
        with open(metrics_path, "r") as f:
            res = json.load(f)
        if include_manifold:
            plot_exp_4_4(res, thresholds, paths["figures"])
        else:
            plot_exp_4_2(res, thresholds, paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id
    data = load_canonical_banking_clinc_data(tokenizer, args.train_samples, args.eval_samples, args.manifold_classes, 16, args.samples_per_class, args.seed)
    la_tr = make_loader(data["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(data["ds_a_test"], args.eval_batch_size, pad_id, shuffle=False)
    lb_te = make_loader(data["ds_b_test"], args.eval_batch_size, pad_id, shuffle=False)

    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(data["ds_b_train"], args.batch_size, pad_id, total_steps, args.seed)
    r_stream = build_fixed_batch_stream(data["ds_rehearsal"], args.batch_size, pad_id, total_steps, args.seed + 77)
    r_items = [it for b in r_stream for it in b["batch_items"]]
    base_sd, _, _ = get_or_train_skill_a(model, la_tr, la_te, args, device, paths["skill_a_ckpt"])

    default_policies = [
        "no_replay", "uniform_20", "periodic_c3", "sample_forecasting", "sentinel_probing",
        *(["sentinel_probing_manifold"] if include_manifold else []),
        "random_matched",
    ]
    policies = default_policies if args.policy == "all" else [args.policy]
    expected_slots = total_steps * args.batch_size

    results = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            results.update(json.load(f))
    if include_manifold and os.path.exists(exp4_2_path):
        with open(exp4_2_path, "r") as f:
            r42 = json.load(f)
        for k in ("no_replay", "uniform_20", "periodic_c3", "sample_forecasting", "sentinel_probing"):
            if k in r42 and r42[k]["skill_b_prompts"] + r42[k]["skill_a_prompts"] == expected_slots:
                results[k] = r42[k]

    non_threshold_policies = {"no_replay", "uniform_20", "periodic_c3", "sample_forecasting"}

    for pol in policies:
        # Skip recomputing policies already present from the same run_dir
        if pol in results and (pol in non_threshold_policies or (include_manifold and pol == "sentinel_probing")):
            logger.info(f"[Reusing from same run_dir]: {pol}")
            continue

        set_seed(args.seed)
        rand_chunks = None
        if pol == "random_matched":
            ref_pol = "sentinel_probing_manifold" if (include_manifold and "sentinel_probing_manifold" in results) else "sentinel_probing"
            m_count = results[ref_pol]["active_chunks_count"]
            rng_rand = random.Random(args.seed + 555)
            rand_chunks = sorted(rng_rand.sample(range(2, args.num_chunks + 1), min(m_count, args.num_chunks - 1)))

        results[pol] = execute_pareto_policy_run(
            pol, base_sd, model, tokenizer, data, b_stream, r_items, la_te, lb_te, thresholds, args, device, rand_chunks
        )

        assert results[pol]["total_optimizer_steps"] == total_steps
        assert results[pol]["skill_b_prompts"] + results[pol]["skill_a_prompts"] == expected_slots, f"Slot mismatch in {pol}!"
        if pol == "uniform_20":
            assert results[pol]["skill_a_prompts"] == int(expected_slots * 0.20)
        if pol == "random_matched":
            ref_s = results["sentinel_probing_manifold" if (include_manifold and "sentinel_probing_manifold" in results) else "sentinel_probing"]
            assert results[pol]["active_chunks_count"] == ref_s["active_chunks_count"]
            assert results[pol]["skill_a_prompts"] == ref_s["skill_a_prompts"]
            assert results[pol]["skill_b_prompts"] == ref_s["skill_b_prompts"]
            assert results[pol]["total_replay_tokens"] == ref_s["total_replay_tokens"]

        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=4)

    if include_manifold:
        plot_exp_4_4(results, thresholds, paths["figures"])
    else:
        plot_exp_4_2(results, thresholds, paths["figures"])
    del model
    clean_gpu()


# =============================================================================
# 8. EXPERIMENT 4.3: CROSS-REGIME MECHANISM VALIDATION (REGIMES 1 & 2 ONLY)
# =============================================================================

def plot_exp_4_3(results: Dict[str, Any], thresholds: Dict[str, Any], fig_dir: str):
    fig = plt.figure(figsize=(17, 8.5), dpi=300, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1], wspace=0.12, hspace=0.18)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)], dtype=object)

    regime_ids = ["1", "2"]
    titles = [
        ["(a-1) Semantic clash leads to rapid forgetting", "(b-1) Inter-class separability collapses", "(c-1) Both cosine & manifold metrics trigger"],
        ["(a-2) Non-entangling shift preserves Skill A", "(b-2) Inter-class separability stays intact", "(c-2) Cosine triggers while MEI stays quiet"],
    ]
    class_names = {"1": [f"C{i}" for i in range(8)], "2": ["Entail.", "Neut.", "Contr."]}

    for row, r_id in enumerate(regime_ids):
        if r_id not in results:
            continue
        d = results[r_id]
        chunks = d["traces"]["chunk"]

        ax0 = axes[row, 0]
        ax0.plot(chunks, [v * 100 for v in d["traces"]["acc_a"]], color="#1f77b4", lw=2.4, marker="o", ms=3.5, label="Skill A (Retention)")
        ax0.plot(chunks, [v * 100 for v in d["traces"]["acc_b"]], color="#ff7f0e", lw=2.4, ls="--", marker="^", ms=3.5, label="Skill B (Acquisition)")
        ax0.set_title(titles[row][0], fontweight="bold"); ax0.set_xlabel("Chunk"); ax0.set_ylabel("Accuracy (%)"); ax0.set_ylim(-3, 103); ax0.legend(loc="best", fontsize=8)

        ax1 = axes[row, 1]
        c0, c30 = np.array(d["snapshots"]["centroids_t0"]), np.array(d["snapshots"]["centroids_t30"])
        r0 = max(d["snapshots"].get("radius_t0", 1.0), 1e-6)
        r30 = max(d["snapshots"].get("radius_t30", 1.0), 1e-6)
        if c0.size > 0 and c30.size > 0:
            sep0 = np.linalg.norm(c0[:, None, :] - c0[None, :, :], axis=-1) / r0
            sep30 = np.linalg.norm(c30[:, None, :] - c30[None, :, :], axis=-1) / r30
            ratio = sep30 / (sep0 + 1e-6)
            np.fill_diagonal(ratio, 1.0)
            im = ax1.imshow(ratio, cmap="RdYlBu", vmin=0.70, vmax=1.15)
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04).set_label(r"$\mathrm{SNR}_{ij}(30)/\mathrm{SNR}_{ij}(0)$", fontsize=8)
            names = class_names[r_id]
            ax1.set_xticks(range(len(names))); ax1.set_yticks(range(len(names)))
            ax1.set_xticklabels(names, fontsize=8); ax1.set_yticklabels(names, fontsize=8)
        ax1.set_title(titles[row][1], fontweight="bold"); ax1.set_xlabel("Probe Stratum"); ax1.set_ylabel("Probe Stratum")

        ax2 = axes[row, 2]
        ax2_r = ax2.twinx()
        l1, = ax2.plot(chunks, d["traces"]["drift_scalar"], color="crimson", ls="-.", lw=2.2, label=r"$D_{\mathrm{scalar}}$")
        l2 = ax2.axhline(thresholds["tau_scalar"], color="crimson", ls=":", lw=1.3, label=rf"$\tau_{{scalar}}={thresholds['tau_scalar']:.3f}$")
        l3, = ax2.plot(chunks, d["traces"]["drift_subspace"], color="#ff7f0e", lw=2.0, label=r"$D_{\mathrm{subspace}}$")
        l4, = ax2_r.plot(chunks, d["traces"]["mei_rel"], color="#6a3d9a", lw=2.4, label=r"$\mathrm{MEI}_{\mathrm{rel}}$")
        l5 = ax2_r.axhline(thresholds["tau_mei"], color="#6a3d9a", ls="--", lw=1.3, label=rf"$\tau_{{MEI}}={thresholds['tau_mei']:.2f}$")
        ax2_r.set_ylim(0.85, max(thresholds["tau_mei"] * 1.12, max(d["traces"]["mei_rel"]) * 1.08))
        ax2.set_title(titles[row][2], fontweight="bold"); ax2.set_xlabel("Chunk"); ax2.set_ylabel("Cosine / Subspace Drift")
        ax2_r.set_ylabel(r"$\mathrm{MEI}_{\mathrm{rel}}$", color="#6a3d9a")
        ax2.legend([l1, l2, l3, l4, l5], [l.get_label() for l in [l1, l2, l3, l4, l5]], loc="upper left", fontsize=7.0)

    fig.savefig(os.path.join(fig_dir, "exp4_3_manifold_mechanisms.png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(fig_dir, "exp4_3_manifold_mechanisms.pdf"), bbox_inches="tight")
    plt.close(fig)


def run_exp_4_3(args, paths: Dict[str, str], thresholds: Dict[str, Any]):
    metrics_path = os.path.join(paths["results"], "exp4_3_regimes_metrics.json")
    if args.plot_only:
        with open(metrics_path, "r") as f:
            plot_exp_4_3(json.load(f), thresholds, paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    results = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    regimes = [1, 2] if args.regime == "all" else [int(args.regime)]
    eval_bs = min(args.eval_batch_size, 8)  # Prevent float32 logit OOM on long NLI prompts

    for r_id in regimes:
        set_seed(args.seed)
        model = tokenizer = probe = opt = sched = None
        ds_a_tr = ds_a_te = ds_b_tr = ds_b_te = la_tr = la_te = lb_te = b_stream = None
        try:
            tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
            pad_id = tokenizer.pad_token_id
            ds_a_tr, ds_a_te, ds_b_tr, ds_b_te, sentinels = load_regime_data(
                r_id, tokenizer, args.train_samples, args.eval_samples, args.samples_per_class, args.seed
            )
            la_tr = make_loader(ds_a_tr, args.batch_size, pad_id, shuffle=True)
            la_te = make_loader(ds_a_te, eval_bs, pad_id, shuffle=False)
            lb_te = make_loader(ds_b_te, eval_bs, pad_id, shuffle=False)
            total_steps = args.num_chunks * args.chunk_size
            b_stream = build_fixed_batch_stream(ds_b_tr, args.batch_size, pad_id, total_steps, args.seed)

            ckpt = paths["skill_a_ckpt"] if r_id == 1 else os.path.join(paths["checkpoints"], "skill_a_mnli_r2.pt")
            _, acc_a_init, loss_a_init = get_or_train_skill_a(model, la_tr, la_te, args, device, ckpt_path=ckpt)
            acc_b_init, loss_b_init = evaluate_retention(model, lb_te, device)

            n_cls = len({x["class_id"] for x in sentinels})
            probe = ManifoldProbe(
                model, tokenizer, sentinels, DEFAULT_PROBE_LAYERS, DECISION_LAYERS,
                device, rank_subspace=min(8, max(2, n_cls - 1)),
            )
            probe.calibrate_baseline()
            scalar_probe = ScalarSentinelProbe(
                model, tokenizer, [x["prompt"] for x in sentinels], [CANONICAL_SCALAR_LAYER], device
            )
            scalar_probe.calibrate_baseline()
            init_m = probe.compute_metrics()

            opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
            sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

            traces = {
                "chunk": [0], "acc_a": [acc_a_init], "loss_a": [loss_a_init],
                "acc_b": [acc_b_init], "loss_b": [loss_b_init],
                "drift_scalar": [0.0], "drift_subspace": [0.0], "drift_nullspace": [0.0],
                "null_energy_ratio": [0.0], "subspace_preservation": [1.0],
                "radius": [init_m["radius"]], "margin": [init_m["margin"]], "mei_rel": [1.0],
            }
            snaps = {
                "centroids_t0": init_m["centroids"].tolist(), "centroids_t30": None,
                "radius_t0": float(init_m["radius"]), "radius_t30": None,
            }

            step_idx = 0
            for ch in range(1, args.num_chunks + 1):
                model.train()
                for _ in range(args.chunk_size):
                    execute_training_step(model, opt, sched, b_stream[step_idx], None, device, 0.0, 1.0)
                    step_idx += 1
                geom = probe.compute_metrics()
                geom["drift_scalar"] = scalar_probe.compute_drift()["pristine_mean"]
                acc_a, loss_a = evaluate_retention(model, la_te, device)
                acc_b, loss_b = evaluate_retention(model, lb_te, device)
                traces["chunk"].append(ch)
                traces["acc_a"].append(acc_a); traces["loss_a"].append(loss_a)
                traces["acc_b"].append(acc_b); traces["loss_b"].append(loss_b)
                for k in ("drift_scalar", "drift_subspace", "drift_nullspace", "null_energy_ratio",
                          "subspace_preservation", "radius", "margin", "mei_rel"):
                    traces[k].append(geom[k])
                if ch == args.num_chunks:
                    snaps["centroids_t30"] = geom["centroids"].tolist()
                    snaps["radius_t30"] = float(geom["radius"])

            results[str(r_id)] = {
                "regime_id": r_id, "initial_acc_a": float(acc_a_init),
                "final_acc_a": float(traces["acc_a"][-1]), "final_acc_b": float(traces["acc_b"][-1]),
                "traces": traces, "snapshots": snaps,
            }
            with open(metrics_path, "w") as f:
                json.dump(results, f, indent=4)
        finally:
            if probe is not None:
                probe.model = None
                probe.encoded_sentinels = None
                probe.h0_layer.clear(); probe.P0_subspace.clear()
                probe.h_ref_layer.clear(); probe.P_ref_subspace.clear()
            del probe, sched, opt, model, la_tr, la_te, lb_te, b_stream, ds_a_tr, ds_a_te, ds_b_tr, ds_b_te
            if scalar_probe is not None:
                scalar_probe.model = None
                scalar_probe.encoded_sentinels = None
                scalar_probe.h0_pristine.clear(); scalar_probe.h_local_ref.clear()
            del scalar_probe
            clean_gpu()

    plot_exp_4_3(results, thresholds, paths["figures"])



# =============================================================================
# 9. EXPERIMENT 5.1: PROBE ARCHITECTURE & MANIFOLD SAMPLE-SIZE SENSITIVITY
# =============================================================================

def plot_exp_5_1(data: Dict[str, Any], fig_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    chunks = np.arange(len(data["matrix_depth"][0]))

    im = axes[0].imshow(np.array(data["matrix_depth"]), aspect="auto", origin="lower", cmap="magma", extent=[0, len(chunks) - 1, 0, 23])
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04).set_label(r"Cosine Drift $D^{(l)}(t)$")
    axes[0].set_yticks([0, 6, 12, 18, 23]); axes[0].set_xlabel("Chunk"); axes[0].set_ylabel("Layer $l$")
    axes[0].set_title("(a) Layer depth drift profile (32 sentinels)", weight="bold")

    K_vals = [4, 8, 16, 32, 64, 77]
    x_pos = np.arange(len(K_vals))
    axes[1].plot(x_pos, [data["k_drift_variance"][str(k)] * 1e3 for k in K_vals], color="#d62728", marker="o", lw=2.0, ls="--", label="Scalar Variance ($\\times 10^{-3}$)")
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels([f"K={k}" for k in K_vals])
    axes[1].set_xlabel("Sentinel Pool Size"); axes[1].set_ylabel("Variance ($\\times 10^{-3}$)")
    axes[1].set_title("(b) Scalar drift variance across K", weight="bold"); axes[1].grid(True, ls="--", alpha=0.5)

    for k_str, mei_trj in data["manifold_mei_sensitivity"].items():
        axes[2].plot(chunks, mei_trj, lw=2.0, label=f"Manifold N={k_str}")
    axes[2].set_xlabel("Chunk"); axes[2].set_ylabel(r"$\mathrm{MEI}_{\mathrm{rel}}(t)$")
    axes[2].set_title("(c) MEI stability across strata sample sizes", weight="bold"); axes[2].grid(True, ls="--", alpha=0.5); axes[2].legend()

    fig.tight_layout(pad=2.0)
    plt.savefig(os.path.join(fig_dir, "exp5_1_probe_architecture.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "exp5_1_probe_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_exp_5_1(args, paths: Dict[str, str], thresholds: Dict[str, Any]):
    metrics_path = os.path.join(paths["results"], "exp5_1_probe_architecture_metrics.json")
    if args.plot_only:
        with open(metrics_path, "r") as f:
            plot_exp_5_1(json.load(f), paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id
    data = load_canonical_banking_clinc_data(tokenizer, args.train_samples, args.eval_samples, args.manifold_classes, 16, args.samples_per_class, args.seed)
    la_tr = make_loader(data["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(data["ds_a_test"], args.batch_size, pad_id, shuffle=False)
    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(data["ds_b_train"], args.batch_size, pad_id, total_steps, args.seed)
    r_stream = build_fixed_batch_stream(data["ds_rehearsal"], args.batch_size, pad_id, total_steps, args.seed + 77)
    r_items = [it for b in r_stream for it in b["batch_items"]]

    base_sd, init_acc_a, _ = get_or_train_skill_a(model, la_tr, la_te, args, device, paths["skill_a_ckpt"])
    set_peft_model_state_dict(model, base_sd)

    sentinels_77 = data["sentinel_77"]
    all_24 = list(range(24))
    enc_77 = tokenizer([x["prompt"] for x in sentinels_77], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
    h0_all = {k: v.cpu() for k, v in extract_hidden_states(model, enc_77, all_24).items()}

    m_probes = {
        str(len(pool)): ManifoldProbe(model, tokenizer, pool, DEFAULT_PROBE_LAYERS, DECISION_LAYERS, device, rank_subspace=min(8, args.manifold_classes - 1))
        for pool in data["manifold_pools"].values()
    }
    for mp in m_probes.values():
        mp.calibrate_baseline()
    mei_sens = {k: [1.0] for k in m_probes}

    unmit_accs, unmit_states = [init_acc_a], [h0_all]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

    step_idx = 0
    for _ in range(args.num_chunks):
        model.train()
        for _ in range(args.chunk_size):
            execute_training_step(model, opt, sched, b_stream[step_idx], None, device, 0.0, 1.0)
            step_idx += 1
        acc, _ = evaluate_retention(model, la_te, device)
        unmit_accs.append(acc)
        unmit_states.append({k: v.cpu() for k, v in extract_hidden_states(model, enc_77, all_24).items()})
        for k, mp in m_probes.items():
            mei_sens[k].append(mp.compute_metrics()["mei_rel"])

    matrix_depth = np.zeros((24, len(unmit_accs)))
    for l in range(24):
        H0 = unmit_states[0][l][:32]
        for ch_i in range(len(unmit_accs)):
            Hc = unmit_states[ch_i][l][:32]
            cos = (Hc * H0).sum(-1) / (Hc.norm(dim=-1) * H0.norm(dim=-1) + 1e-8)
            matrix_depth[l, ch_i] = float((1.0 - cos).mean().item())

    k_drift_variance = {}
    for k_val in [4, 8, 16, 32, 64, 77]:
        H0_k = unmit_states[0][18][:k_val]
        k_drift_variance[str(k_val)] = float(np.mean([
            float((1.0 - ((unmit_states[c][18][:k_val] * H0_k).sum(-1) / (unmit_states[c][18][:k_val].norm(dim=-1) * H0_k.norm(dim=-1) + 1e-8))).var().item())
            for c in range(len(unmit_accs))
        ]))

    controller_results = {}
    enc_32 = tokenizer([x["prompt"] for x in sentinels_77[:32]], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
    ref_l = {l: h0_all[l][:32].to(device) for l in DEFAULT_PROBE_LAYERS}

    for pol in ["No Replay", "Layer 6", "Layer 12", "Layer 18", "Layer 23", "Ensemble (L12+L18)"]:
        set_seed(args.seed)
        set_peft_model_state_dict(model, base_sd)
        opt_p = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
        sched_p = get_cosine_schedule_with_warmup(opt_p, 10, total_steps)
        ctrl = ReplayController(w_replay=2, c_cool=2)
        replay_tokens, triggers, acc_curve = 0, 0, [init_acc_a]
        b_idx, r_idx = 0, 0

        for _ in range(args.num_chunks):
            active_replay = ctrl.step_chunk_start()
            model.train()
            for _ in range(args.chunk_size):
                b_items = b_stream[b_idx]["batch_items"]; b_idx += 1
                n_a = (args.batch_size // 2) if (active_replay and pol != "No Replay") else 0
                sel_b = b_items[: args.batch_size - n_a]
                sel_a = [r_items[(r_idx + k) % len(r_items)] for k in range(n_a)]
                r_idx += n_a
                _, a_toks, _, _ = execute_slot_budgeted_step(model, opt_p, sched_p, sel_b, sel_a, pad_id, device)
                replay_tokens += a_toks

            if ctrl.can_evaluate_trigger() and pol != "No Replay":
                curr_l = extract_hidden_states(model, enc_32, DEFAULT_PROBE_LAYERS)
                if pol.startswith("Layer"):
                    lyr = int(pol.split()[-1])
                    cos = (curr_l[lyr] * ref_l[lyr]).sum(-1) / (curr_l[lyr].norm(dim=-1) * ref_l[lyr].norm(dim=-1) + 1e-8)
                    fired = float((1.0 - cos).mean().item()) >= LAYER_TAUS[lyr]
                else:
                    c12 = (curr_l[12] * ref_l[12]).sum(-1) / (curr_l[12].norm(dim=-1) * ref_l[12].norm(dim=-1) + 1e-8)
                    c18 = (curr_l[18] * ref_l[18]).sum(-1) / (curr_l[18].norm(dim=-1) * ref_l[18].norm(dim=-1) + 1e-8)
                    fired = (((1.0 - c12).mean().item() / LAYER_TAUS[12]) + ((1.0 - c18).mean().item() / LAYER_TAUS[18])) / 2.0 >= 1.0
                if fired:
                    triggers += 1
                    ctrl.fire_trigger()

            acc_curve.append(evaluate_retention(model, la_te, device)[0])

        controller_results[pol] = {
            "final_acc": float(acc_curve[-1]),
            "rar": float(acc_curve[-1] / max(init_acc_a, 1e-6)),
            "replay_tokens": int(replay_tokens),
            "triggers": int(triggers),
            "acc_curve": acc_curve,
        }

    out = {
        "acc_init": float(init_acc_a),
        "matrix_depth": matrix_depth.tolist(),
        "k_drift_variance": k_drift_variance,
        "manifold_mei_sensitivity": mei_sens,
        "controller_results": controller_results,
    }
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=4)
    plot_exp_5_1(out, paths["figures"])
    del model
    clean_gpu()

# =============================================================================
# 10. EXPERIMENTS 5.2 & 5.3: ACTUATION DYNAMICS & INTERVENTIONAL CAUSALITY
# =============================================================================

def run_layer18_closed_loop(
    model, tokenizer, data: Dict[str, Any], base_sd: Dict[str, torch.Tensor],
    b_stream: List[Dict[str, Any]], r_items: List[Dict[str, Any]],
    loader_a_test: DataLoader, loader_b_test: DataLoader, init_acc_a: float,
    w_replay: int, c_cool: int, trigger_mode: str, threshold_val: float,
    args, device: torch.device, mix_alpha: Optional[float] = None,
) -> Dict[str, Any]:
    set_seed(args.seed)
    set_peft_model_state_dict(model, base_sd)
    pad_id = tokenizer.pad_token_id
    probe = make_canonical_scalar_probe(model, tokenizer, data, device)
    total_steps = args.num_chunks * args.chunk_size
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

    ctrl = ReplayController(w_replay=w_replay, c_cool=c_cool)
    acc_a_hist = [init_acc_a]
    acc_b_hist = [evaluate_retention(model, loader_b_test, device)[0]]
    drift_hist, trigger_chunks = [0.0], []
    skill_b_tokens, replay_tokens, skill_b_prompts, skill_a_prompts = 0, 0, 0, 0
    triggers, chattering, last_trig_ch, prev_d = 0, 0, None, 0.0
    b_idx, r_idx = 0, 0

    for ch in range(1, args.num_chunks + 1):
        active_replay = ctrl.step_chunk_start()
        model.train()
        for _ in range(args.chunk_size):
            b_items = b_stream[b_idx]["batch_items"]; b_idx += 1
            if active_replay and mix_alpha is not None:
                n_half = args.batch_size // 2
                sel_b = left_pad_collate_fn(b_items[:n_half], pad_id)
                sel_a = left_pad_collate_fn([r_items[(r_idx + k) % len(r_items)] for k in range(n_half)], pad_id)
                r_idx += n_half
                bt, at = execute_training_step(model, opt, sched, sel_b, sel_a, device, mix_alpha, 1.0 - mix_alpha)
                skill_b_prompts += n_half if mix_alpha < 1.0 else 0
                skill_a_prompts += n_half if mix_alpha > 0.0 else 0
            else:
                n_a = (args.batch_size // 2) if active_replay else 0
                sel_b = b_items[: args.batch_size - n_a]
                sel_a = [r_items[(r_idx + k) % len(r_items)] for k in range(n_a)]
                r_idx += n_a
                bt, at, nb, na = execute_slot_budgeted_step(model, opt, sched, sel_b, sel_a, pad_id, device)
                skill_b_prompts += nb
                skill_a_prompts += na
            skill_b_tokens += bt
            replay_tokens += at

        d_val = probe.compute_drift()["pristine_mean"]
        drift_hist.append(d_val)

        if ctrl.can_evaluate_trigger():
            if trigger_mode == "static":
                fired = d_val >= threshold_val
            elif trigger_mode == "velocity":
                vel = max(0.0, d_val - prev_d) if prev_d > 0.0 else 0.0
                fired = vel >= threshold_val
            elif trigger_mode == "adaptive":
                progress = (ch - 1) / max(args.num_chunks - 1, 1)
                fired = d_val >= (threshold_val * max(0.20, 0.5 * (1.0 + float(np.cos(np.pi * progress)))))
            else:
                raise ValueError(trigger_mode)
            if fired:
                triggers += 1
                trigger_chunks.append(ch)
                if last_trig_ch is not None and (ch - last_trig_ch) <= 2:
                    chattering += 1
                last_trig_ch = ch
                ctrl.fire_trigger()

        prev_d = d_val
        acc_a_hist.append(evaluate_retention(model, loader_a_test, device)[0])
        acc_b_hist.append(evaluate_retention(model, loader_b_test, device)[0])

    return {
        "final_acc_a": float(acc_a_hist[-1]), "final_acc_b": float(acc_b_hist[-1]),
        "rar_a": float(acc_a_hist[-1] / max(init_acc_a, 1e-6)),
        "stream_auc_a": float(np.mean(acc_a_hist)),
        "skill_b_prompts": int(skill_b_prompts), "skill_a_prompts": int(skill_a_prompts),
        "skill_b_tokens": int(skill_b_tokens), "replay_tokens": int(replay_tokens),
        "triggers": int(triggers), "trigger_chunks": trigger_chunks, "chattering_events": int(chattering),
        "acc_a_curve": acc_a_hist, "acc_b_curve": acc_b_hist, "drift_curve": drift_hist,
    }


def plot_exp_5_2(results: Dict[str, Any], fig_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    if "mix_results" in results:
        ax = axes[0]
        ks = sorted(results["mix_results"].keys(), key=float)
        ax.plot([float(k) for k in ks], [results["mix_results"][k]["final_acc_a"] * 100 for k in ks], "o-", label="Skill A Retention")
        ax.plot([float(k) for k in ks], [results["mix_results"][k]["final_acc_b"] * 100 for k in ks], "s--", label="Skill B Plasticity")
        ax.set_xlabel("Mixing Ratio $\\alpha$"); ax.set_ylabel("Accuracy (%)"); ax.set_title("(a) Mixing Ratio Sweep", weight="bold"); ax.legend(); ax.grid(True, ls="--", alpha=0.5)
    if "window_results" in results:
        ax = axes[1]
        ks = sorted(results["window_results"].keys(), key=int)
        ax.bar([f"W={k}" for k in ks], [results["window_results"][k]["final_acc_a"] * 100 for k in ks], color="#1f77b4", alpha=0.85)
        ax.set_ylabel("Final Skill A (%)"); ax.set_title("(b) Replay Window Size", weight="bold"); ax.grid(True, axis="y", ls="--", alpha=0.5)
    if "cooldown_results" in results:
        ax = axes[2]
        ks = sorted(results["cooldown_results"].keys(), key=int)
        ax.plot([int(k) for k in ks], [results["cooldown_results"][k]["final_acc_a"] * 100 for k in ks], "o-", color="#2ca02c", label="Skill A (%)")
        ax.set_xlabel("Cooldown Chunks C"); ax.set_ylabel("Final Skill A (%)"); ax.set_title("(c) Refractory Cooldown Sweep", weight="bold"); ax.grid(True, ls="--", alpha=0.5)
    fig.tight_layout()
    plt.savefig(os.path.join(fig_dir, "exp5_2_actuation_dynamics.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "exp5_2_actuation_dynamics.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_exp_5_3(results: Dict[str, Any], fig_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    if "delay_results" in results:
        ax = axes[0]
        ds = sorted(results["delay_results"].keys(), key=int)
        ax.plot([int(d) for d in ds], [results["delay_results"][d]["post_replay_acc"] * 100 for d in ds], "o-", lw=2, label="Post-Replay Skill A (%)")
        ax.plot([int(d) for d in ds], [results["delay_results"][d]["final_acc"] * 100 for d in ds], "s--", lw=2, label="Final Skill A (%)")
        ax.set_xlabel("Actuation Delay $\\delta$ (Chunks)"); ax.set_ylabel("Skill A Accuracy (%)")
        ax.set_title("(a) Interventional Actuation Delay Sweep", weight="bold"); ax.legend(); ax.grid(True, ls="--", alpha=0.5)
        ax.set_yticks(np.arange(40, 81, 10))
    if "tau_results" in results:
        ax = axes[1]
        ts = sorted(results["tau_results"].keys(), key=float)
        ax.plot([results["tau_results"][t]["replay_tokens"] / 1000.0 for t in ts], [results["tau_results"][t]["final_acc_a"] * 100 for t in ts], "o-", lw=2, color="#9467bd")
        for t in ts:
            ax.annotate(f"τ={t}", (results["tau_results"][t]["replay_tokens"] / 1000.0, results["tau_results"][t]["final_acc_a"] * 100), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Replay Tokens (k)"); ax.set_ylabel("Final Skill A (%)")
        ax.set_title("(b) Static Threshold Frontier", weight="bold"); ax.grid(True, ls="--", alpha=0.5)
    fig.tight_layout()
    plt.savefig(os.path.join(fig_dir, "exp5_3_interventional_causality.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "exp5_3_interventional_causality.pdf"), bbox_inches="tight")
    plt.close(fig)


def run_exp_5_2(args, paths: Dict[str, str], thresholds: Dict[str, Any]):
    metrics_path = os.path.join(paths["results"], "exp5_2_actuation_metrics.json")
    if args.plot_only:
        with open(metrics_path, "r") as f:
            plot_exp_5_2(json.load(f), paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id
    eval_bs = max(64, args.eval_batch_size)
    data = load_canonical_banking_clinc_data(tokenizer, args.train_samples, args.eval_samples, args.manifold_classes, 16, args.samples_per_class, args.seed)
    la_tr = make_loader(data["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(data["ds_a_test"], eval_bs, pad_id, shuffle=False)
    lb_te = make_loader(data["ds_b_test"], eval_bs, pad_id, shuffle=False)
    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(data["ds_b_train"], args.batch_size, pad_id, total_steps, args.seed)
    r_stream = build_fixed_batch_stream(data["ds_rehearsal"], args.batch_size, pad_id, total_steps, args.seed + 77)
    r_items = [it for b in r_stream for it in b["batch_items"]]

    base_sd, init_acc_a, _ = get_or_train_skill_a(model, la_tr, la_te, args, device, paths["skill_a_ckpt"])
    tau_base = thresholds["tau_scalar"]
    results = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    results["acc_init_a"] = float(init_acc_a)
    sweeps = {"mix", "window", "cooldown"} if "all" in args.sweep else set(args.sweep)

    if "mix" in sweeps:
        results.setdefault("mix_results", {})
        for a in [0.0, 0.5, 0.8, 1.0]:
            k = str(a)
            if k not in results["mix_results"]:
                results["mix_results"][k] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, 2, "static", tau_base, args, device, mix_alpha=a)
                with open(metrics_path, "w") as f:
                    json.dump(results, f, indent=4)

    if "window" in sweeps:
        results.setdefault("window_results", {})
        for w in [1, 2, 3]:
            k = str(w)
            if k not in results["window_results"]:
                results["window_results"][k] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, w, 2, "static", tau_base, args, device)
                with open(metrics_path, "w") as f:
                    json.dump(results, f, indent=4)

    if "cooldown" in sweeps:
        results.setdefault("cooldown_results", {})
        for c in [0, 1, 2, 3]:
            k = str(c)
            if k not in results["cooldown_results"]:
                results["cooldown_results"][k] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, c, "static", tau_base, args, device)
                with open(metrics_path, "w") as f:
                    json.dump(results, f, indent=4)

    plot_exp_5_2(results, paths["figures"])
    del model
    clean_gpu()


def run_exp_5_3(args, paths: Dict[str, str], thresholds: Dict[str, Any]):
    metrics_path = os.path.join(paths["results"], "exp5_3_interventional_metrics.json")
    if args.plot_only:
        with open(metrics_path, "r") as f:
            plot_exp_5_3(json.load(f), paths["figures"])
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = build_tokenizer_and_peft_model(args.model_id, device)
    pad_id = tokenizer.pad_token_id
    eval_bs = max(64, args.eval_batch_size)
    data = load_canonical_banking_clinc_data(tokenizer, args.train_samples, args.eval_samples, args.manifold_classes, 16, args.samples_per_class, args.seed)
    la_tr = make_loader(data["ds_a_train"], args.batch_size, pad_id, shuffle=True)
    la_te = make_loader(data["ds_a_test"], eval_bs, pad_id, shuffle=False)
    lb_te = make_loader(data["ds_b_test"], eval_bs, pad_id, shuffle=False)
    total_steps = args.num_chunks * args.chunk_size
    b_stream = build_fixed_batch_stream(data["ds_b_train"], args.batch_size, pad_id, total_steps, args.seed)
    r_stream = build_fixed_batch_stream(data["ds_rehearsal"], args.batch_size, pad_id, total_steps, args.seed + 77)
    r_items = [it for b in r_stream for it in b["batch_items"]]

    base_sd, init_acc_a, _ = get_or_train_skill_a(model, la_tr, la_te, args, device, paths["skill_a_ckpt"])
    tau_base = thresholds["tau_scalar"]
    results = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    results["acc_init"] = float(init_acc_a)
    sweeps = {"baseline", "delay", "tau", "velocity", "adaptive"} if "all" in args.sweep else set(args.sweep)

    if "baseline" in sweeps and "unmit_accs" not in results:
        res_nr = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, 2, "static", 999.0, args, device)
        results["unmit_accs"] = res_nr["acc_a_curve"]
        results["unmit_acc_b"] = res_nr["final_acc_b"]
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=4)

    if "delay" in sweeps:
        results.setdefault("delay_results", {})
        enc_32 = tokenizer([x["prompt"] for x in data["sentinel_77"][:32]], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        for delta in [0, 1, 2, 3]:
            dk = str(delta)
            if dk in results["delay_results"]:
                continue
            set_seed(args.seed)
            set_peft_model_state_dict(model, base_sd)
            h0 = extract_hidden_states(model, enc_32, [18])[18]
            _, _, Vh0 = torch.linalg.svd(h0 - h0.mean(dim=0, keepdim=True), full_matrices=False)
            V0_r = Vh0[:16, :].T
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr_skill_b, weight_decay=0.01)
            sched = get_cosine_schedule_with_warmup(opt, 10, total_steps)

            acc_hist, sub_hist, curr_d, curr_s = [init_acc_a], [1.0], 0.0, 1.0
            trig_ch, rep_exec, tot_toks, pre_s, post_acc, post_s = None, 0, 0, 1.0, None, None
            b_idx, r_idx = 0, 0

            for ch in range(1, args.num_chunks + 1):
                if trig_ch is None and curr_d >= tau_base:
                    trig_ch = ch - 1
                actuate = trig_ch is not None and ch >= (trig_ch + 1 + delta) and rep_exec < 2
                if actuate and rep_exec == 0:
                    pre_s = curr_s

                model.train()
                for _ in range(args.chunk_size):
                    b_items = b_stream[b_idx]["batch_items"]; b_idx += 1
                    n_a = (args.batch_size // 2) if actuate else 0
                    sel_b = b_items[: args.batch_size - n_a]
                    sel_a = [r_items[(r_idx + k) % len(r_items)] for k in range(n_a)]
                    r_idx += n_a
                    _, a_toks, _, _ = execute_slot_budgeted_step(model, opt, sched, sel_b, sel_a, pad_id, device)
                    tot_toks += a_toks

                ht = extract_hidden_states(model, enc_32, [18])[18]
                cos = (ht * h0).sum(-1) / (ht.norm(dim=-1) * h0.norm(dim=-1) + 1e-8)
                curr_d = float((1.0 - cos).mean().item())
                _, _, Vht = torch.linalg.svd(ht - ht.mean(dim=0, keepdim=True), full_matrices=False)
                curr_s = float(torch.mean(torch.linalg.svdvals(torch.mm(V0_r.T, Vht[:16, :].T)) ** 2).item())
                curr_acc = evaluate_retention(model, la_te, device)[0]
                sub_hist.append(curr_s); acc_hist.append(curr_acc)
                if actuate:
                    rep_exec += 1
                    if rep_exec == 2:
                        post_acc, post_s = curr_acc, curr_s

            results["delay_results"][dk] = {
                "post_replay_acc": float(post_acc if post_acc is not None else acc_hist[-1]),
                "final_acc": float(acc_hist[-1]), "mean_stream_acc": float(np.mean(acc_hist)),
                "pre_replay_subspace": float(pre_s),
                "post_replay_subspace": float(post_s if post_s is not None else sub_hist[-1]),
                "replay_tokens": int(tot_toks), "trigger_chunk": int(trig_ch if trig_ch is not None else -1),
                "acc_history": acc_hist, "subspace_history": sub_hist,
            }
            with open(metrics_path, "w") as f:
                json.dump(results, f, indent=4)

    if "tau" in sweeps:
        results.setdefault("tau_results", {})
        for t in [0.015, 0.025, 0.035, 0.045, 0.060, 0.070]:
            tk = f"{t:.3f}"
            if tk not in results["tau_results"]:
                results["tau_results"][tk] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, 2, "static", t, args, device)
                with open(metrics_path, "w") as f:
                    json.dump(results, f, indent=4)

    if "velocity" in sweeps and "velocity_result" not in results:
        results["velocity_result"] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, 2, "velocity", thresholds["vel_scalar"], args, device)
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=4)

    if "adaptive" in sweeps and "adaptive_result" not in results:
        results["adaptive_result"] = run_layer18_closed_loop(model, tokenizer, data, base_sd, b_stream, r_items, la_te, lb_te, init_acc_a, 2, 2, "adaptive", tau_base, args, device)
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=4)

    plot_exp_5_3(results, paths["figures"])
    del model
    clean_gpu()


# =============================================================================
# 11. CLI ENTRYPOINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Publication-Grade Unified Sentinel Probing Pipeline")
    parser.add_argument("--exp", type=str, required=True, choices=["all", "calibrate", "4.1", "4.2", "4.3", "4.4", "5.1", "5.2", "5.3"])
    parser.add_argument("--run_dir", type=str, default=None, help="Existing run dir to resume/plot; defaults to fresh runs/final_<timestamp>")
    parser.add_argument("--thresholds_file", type=str, default=None, help="Optional pre-frozen thresholds JSON")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--force_retrain_a", action="store_true")

    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr_skill_a", type=float, default=3e-4)
    parser.add_argument("--lr_skill_b", type=float, default=1.2e-4)
    parser.add_argument("--steps_skill_a", type=int, default=500)
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--num_chunks", type=int, default=30)
    parser.add_argument("--train_samples", type=int, default=3000)
    parser.add_argument("--eval_samples", type=int, default=500)
    parser.add_argument("--samples_per_class", type=int, default=4)
    parser.add_argument("--manifold_classes", type=int, default=8)
    parser.add_argument("--replay_weight", type=float, default=0.5, help="Additive Skill-A replay loss weight under fixed Skill-B exposure")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--policy", type=str, default="all")
    parser.add_argument("--regime", type=str, default="all", choices=["all", "1", "2"])
    parser.add_argument("--sweep", nargs="+", default=["all"])
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    paths = init_run_directory(args)

    if args.exp == "calibrate":
        run_calibration_phase(args, paths, device)
        return

    thresholds = run_calibration_phase(args, paths, device) if not args.plot_only else (
        json.load(open(paths["thresholds"])) if os.path.exists(paths["thresholds"]) else DEFAULT_THRESHOLDS
    )

    exps = ["4.1", "4.2", "4.3", "4.4", "5.1", "5.2", "5.3"] if args.exp == "all" else [args.exp]
    for e in exps:
        logger.info(f"\n{'#'*75}\nRUNNING EXPERIMENT {e} | Run Dir: {paths['root']}\n{'#'*75}")
        if e == "4.1":
            run_exp_4_1(args, paths, thresholds)
        elif e == "4.2":
            run_exp_4_2_or_4_4(args, paths, thresholds, include_manifold=False)
        elif e == "4.3":
            run_exp_4_3(args, paths, thresholds)
        elif e == "4.4":
            run_exp_4_2_or_4_4(args, paths, thresholds, include_manifold=True)
        elif e == "5.1":
            run_exp_5_1(args, paths, thresholds)
        elif e == "5.2":
            run_exp_5_2(args, paths, thresholds)
        elif e == "5.3":
            run_exp_5_3(args, paths, thresholds)


if __name__ == "__main__":
    main()
