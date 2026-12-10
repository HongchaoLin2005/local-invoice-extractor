"""
v5 正式版端到端 LoRA 微调与 INT4 导出脚本
从原始底座 Qwen2.5-0.5B-Instruct 出发，在 100% DeepSeek 高多样性防幻觉数据集上单阶段训练，
自动记录 train_loss、eval_loss 及完整训练元信息至 /root/autodl-tmp/v5/logs/train_metrics.json。
"""
import os, json, time, torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    TrainingArguments, Trainer, TrainerCallback
)
from peft import LoraConfig, get_peft_model

V5_DIR = "/root/autodl-tmp/v5"
BASE_MODEL = "/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct"
TRAIN_PATH = f"{V5_DIR}/data/v5_train.json"
VAL_PATH = f"{V5_DIR}/data/v5_val.json"
CKPT_DIR = f"{V5_DIR}/ckpt"
LOG_DIR = f"{V5_DIR}/logs"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

SYS_PROMPT = (
    "你是中国财务报销票据结构化提取引擎，支持增值税发票、出租车票、火车票、飞机行程单、网约车行程单5类票据。"
    "根据输入的OCR文本，严格提取12个字段并仅输出合法JSON："
    "ticket_type, invoice_code, invoice_number, date, buyer_name, buyer_tax_id, seller_name, origin, destination, amount, tax, total。"
    "规则：日期统一YYYY-MM-DD；金额保留两位小数字符串；保留号码前导0；10/12位为invoice_code，8/20位或票号为invoice_number；"
    "图中不存在或不适用的字段必须严格填null，禁止编造。"
)

class SFTDataset(Dataset):
    def __init__(self, items, tokenizer, max_len=1536):
        self.samples = []
        self.skipped = 0
        for item in items:
            msgs = [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": item["ocr_text"]},
            ]
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            answer = json.dumps(item["json"], ensure_ascii=False) + tokenizer.eos_token
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            ids = p_ids + a_ids
            if len(ids) > max_len:
                self.skipped += 1
                continue
            labels = [-100] * len(p_ids) + a_ids
            self.samples.append((ids, labels))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        ids, labels = self.samples[idx]
        return {"input_ids": ids, "labels": labels}

def collate_fn(batch, pad_id):
    max_l = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn = [], [], []
    for x in batch:
        l = len(x["input_ids"])
        pad = max_l - l
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attn.append([1] * l + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }

class MetricsRecorder(TrainerCallback):
    def __init__(self):
        self.train_history = []
        self.eval_history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs: return
        rec = {"step": state.global_step, "epoch": round(float(state.epoch or 0.0), 4)}
        if "loss" in logs:
            rec["train_loss"] = round(float(logs["loss"]), 6)
            if "learning_rate" in logs: rec["lr"] = float(logs["learning_rate"])
            if "grad_norm" in logs: rec["grad_norm"] = round(float(logs["grad_norm"]), 4)
            self.train_history.append(rec)
        if "eval_loss" in logs:
            rec["eval_loss"] = round(float(logs["eval_loss"]), 6)
            self.eval_history.append(rec)

def main():
    assert torch.cuda.is_available(), "CUDA GPU is required for train_v5.py!"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    train_raw = json.load(open(TRAIN_PATH, "r", encoding="utf-8"))
    val_raw = json.load(open(VAL_PATH, "r", encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    train_ds = SFTDataset(train_raw, tok, max_len=1536)
    val_ds = SFTDataset(val_raw, tok, max_len=1536)
    print(f"Loaded train={len(train_ds)} (skip={train_ds.skipped}) | val={len(val_ds)} (skip={val_ds.skipped})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, use_kernels=False, local_files_only=True
    )
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    model.print_trainable_parameters()

    recorder = MetricsRecorder()
    args = TrainingArguments(
        output_dir=f"{CKPT_DIR}/runs",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,
        bf16=True,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda b: collate_fn(b, tok.pad_token_id),
        callbacks=[recorder],
    )
    train_res = trainer.train()
    final_eval = trainer.evaluate()
    train_sec = round(time.time() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    # Save LoRA adapter & merged fp16
    lora_dir = f"{CKPT_DIR}/lora_v5"
    model.save_pretrained(lora_dir)
    tok.save_pretrained(lora_dir)

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir = f"{CKPT_DIR}/merged_v5_fp16"
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)

    del model, merged, trainer
    torch.cuda.empty_cache()

    # Export pre-quantized NF4 INT4 release
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    q_model = AutoModelForCausalLM.from_pretrained(
        merged_dir, quantization_config=bnb, device_map="cuda:0",
        use_kernels=False, local_files_only=True,
    )
    q_model.config.use_cache = True
    int4_dir = f"{CKPT_DIR}/v5_int4_release"
    q_model.save_pretrained(int4_dir)
    tok.save_pretrained(int4_dir)
    del q_model
    torch.cuda.empty_cache()

    int4_mb = round(sum(
        os.path.getsize(os.path.join(int4_dir, f)) for f in os.listdir(int4_dir) if os.path.isfile(os.path.join(int4_dir, f))
    ) / (1024 ** 2), 2)

    metrics_log = {
        "version": "v5_final",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "lora_config": {
            "r": 32, "lora_alpha": 64, "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "trainable_params": trainable_p,
            "total_params": total_p,
            "trainable_pct": round(trainable_p / total_p * 100, 4),
        },
        "hyperparameters": {
            "epochs": 3, "effective_batch_size": 16, "learning_rate": 2e-4,
            "lr_scheduler": "cosine", "warmup_steps": 50, "weight_decay": 0.01,
            "precision": "bf16", "max_seq_len": 1536, "prompt_loss_masked": True,
        },
        "dataset": {
            "train_samples": len(train_ds), "val_samples": len(val_ds),
            "train_skipped": train_ds.skipped, "val_skipped": val_ds.skipped,
        },
        "runtime": {
            "gpu": torch.cuda.get_device_name(0),
            "peak_vram_gb": peak_vram_gb,
            "train_time_sec": train_sec,
            "final_train_loss": round(float(train_res.training_loss), 6),
            "final_eval_loss": round(float(final_eval["eval_loss"]), 6),
            "best_eval_loss": min([x["eval_loss"] for x in recorder.eval_history] + [round(float(final_eval["eval_loss"]), 6)]),
            "int4_release_size_mb": int4_mb,
        },
        "train_loss_curve": recorder.train_history,
        "eval_loss_curve": recorder.eval_history,
    }
    log_p = f"{LOG_DIR}/train_metrics.json"
    json.dump(metrics_log, open(log_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n=== V5 TRAINING & INT4 EXPORT COMPLETE ===", flush=True)
    print(f"Final train_loss={metrics_log['runtime']['final_train_loss']} | eval_loss={metrics_log['runtime']['final_eval_loss']} | INT4={int4_mb} MB | log -> {log_p}", flush=True)

if __name__ == "__main__":
    main()
