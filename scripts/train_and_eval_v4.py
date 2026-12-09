import os, re, json, math, time, random, cv2, torch
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
import sys
sys.path.insert(0, "/root/autodl-tmp/vat_exp_v3_boost/eval")
from eval_v3_all import FIELDS_12, SYS_PROMPT, compute_metrics, norm_val, postprocess_with_rules
sys.path.insert(0, "/root/autodl-tmp/vat_project/exp4_qwen05b_balanced")
from train_and_eval_v2 import format_boxes_compact

SEED = 202604
random.seed(SEED)
torch.manual_seed(SEED)

BASE_V35 = "/root/autodl-tmp/vat_exp_v3_boost/ckpt/merged_v35_fp16"
OUT_LORA = "/root/autodl-tmp/vat_exp_v4/ckpt/lora_v4"
MERGED_V4 = "/root/autodl-tmp/vat_exp_v4/ckpt/merged_v4_fp16"
OUT_EVAL = "/root/autodl-tmp/vat_exp_v4/eval"
os.makedirs(OUT_LORA, exist_ok=True)
os.makedirs(MERGED_V4, exist_ok=True)
os.makedirs(OUT_EVAL, exist_ok=True)

def pad12(d):
    return {k: norm_val(d.get(k) if d else None) for k in FIELDS_12}

def parse_json_v4(txt, raw_ocr_text="", enable_rules=True):
    # Improved robust JSON extraction + trailing brace repair + domain/URL filter
    m = re.search(r"\{.*\}", txt, re.S)
    if not m and "{" in txt:
        # Attempt simple repair if truncated near end
        cand = txt[txt.find("{"):].rstrip().rstrip(",") + "}"
        try:
            d = json.loads(cand)
        except Exception:
            return {k: None for k in FIELDS_12}
    elif m:
        try:
            d = json.loads(m.group(0))
        except Exception:
            return {k: None for k in FIELDS_12}
    else:
        return {k: None for k in FIELDS_12}

    out = postprocess_with_rules(d, raw_ocr_text, enable_rules=enable_rules)
    if enable_rules:
        # Extra v4 rule: reject URLs/domains like 12306.cn as invoice_number
        inv_n = out.get("invoice_number")
        if inv_n and (".cn" in inv_n.lower() or ".com" in inv_n.lower() or "http" in inv_n.lower()):
            out["invoice_number"] = None
    return out

class SFTDataset(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        B = len(batch)
        ids = torch.full((B, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((B, max_l), dtype=torch.long)
        lbs = torch.full((B, max_l), -100, dtype=torch.long)
        for i, (a, b) in enumerate(batch):
            l = len(a)
            ids[i, :l] = a; mask[i, :l] = 1; lbs[i, :l] = b
        return ids, mask, lbs
    return collate

def main():
    raw_tr = json.load(open("/root/autodl-tmp/vat_exp_v4/data/v4_train.json"))
    tok = AutoTokenizer.from_pretrained(BASE_V35, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    encoded = []
    for s in raw_tr:
        target_str = json.dumps(pad12(s["json"]), ensure_ascii=False)
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": s["ocr_text"]}]
        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        f_str = p_str + target_str + tok.eos_token
        p_ids = tok.encode(p_str, add_special_tokens=False)
        f_ids = tok.encode(f_str, add_special_tokens=False)
        if len(f_ids) > 1024: continue
        lbs = [-100] * len(p_ids) + f_ids[len(p_ids):]
        encoded.append((torch.tensor(f_ids, dtype=torch.long), torch.tensor(lbs, dtype=torch.long)))

    print(f"[v4] Training samples={len(encoded)} (from v3.5 base)", flush=True)
    loader = DataLoader(SFTDataset(encoded), batch_size=8, shuffle=True, collate_fn=make_collate(tok.pad_token_id), num_workers=2, pin_memory=True)

    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(BASE_V35, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False, local_files_only=True)
    model.config.use_cache = False
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_cfg)

    epochs = 2
    grad_accum = 2
    total_steps = math.ceil(len(loader) * epochs / grad_accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(12, int(total_steps * 0.08)), total_steps)

    t0 = time.time()
    model.train()
    os_step = 0
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        rl = 0.0; cnt = 0
        for step, (ids, mask, lbs) in enumerate(loader, 1):
            loss = model(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), labels=lbs.to("cuda:0")).loss / grad_accum
            loss.backward()
            rl += loss.item() * grad_accum; cnt += 1
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                os_step += 1
                if os_step % 60 == 0 or os_step == total_steps:
                    print(f"[v4] Ep {ep}/{epochs} | step {os_step}/{total_steps} | loss={rl/max(1,cnt):.4f} | t={time.time()-t0:.1f}s", flush=True)
                    rl = 0.0; cnt = 0

    train_t = time.time() - t0
    model.save_pretrained(OUT_LORA)
    merged = model.merge_and_unload()
    merged.save_pretrained(MERGED_V4)
    tok.save_pretrained(MERGED_V4)
    del model, merged
    torch.cuda.empty_cache()
    print(f"[v4] Merged in {train_t:.1f}s -> {MERGED_V4}", flush=True)

    # Evaluate v4 in INT4
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    torch.cuda.reset_peak_memory_stats()
    em = AutoModelForCausalLM.from_pretrained(MERGED_V4, quantization_config=bnb, device_map="cuda:0", use_kernels=False, local_files_only=True).eval()
    weight_mb = sum(p.numel() * p.element_size() for p in em.parameters()) / (1024 * 1024)

    def eval_set(pairs, name):
        preds, gts = [], []
        ts = time.time()
        for txt, gt in pairs:
            msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": txt}]
            inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                gen = em.generate(**inp, max_new_tokens=260, do_sample=False)
            preds.append(parse_json_v4(tok.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True), txt, True))
            gts.append(gt)
        m = compute_metrics(preds, gts)
        m["llm_avg_s"] = round((time.time() - ts) / max(1, len(pairs)), 3)
        print(f"[v4 INT4 | {name}] n={m['n']} | type={m['type_acc']*100:.1f}% | nn_acc={m['non_null_acc']*100:.1f}% | P={m['non_null_precision']*100:.1f}% R={m['non_null_recall']*100:.1f}% F1={m['non_null_f1']*100:.1f}% | null_rej={m['null_reject']*100:.1f}%", flush=True)
        return m, preds, gts

    # 1. User's real 2026 passenger-transport digital VAT invoice!
    import onnxruntime as ort
    _orig = ort.InferenceSession.__init__
    def _p(self, pb, sess_options=None, *a, **kw):
        if sess_options is None: sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4; sess_options.inter_op_num_threads = 1
        return _orig(self, pb, sess_options=sess_options, *a, **kw)
    ort.InferenceSession.__init__ = _p
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()

    u_img = cv2.imread("/root/autodl-tmp/vat_exp_v3_boost/eval/user_test_invoice.jpg")
    ih, iw = u_img.shape[:2]
    t_o = time.time()
    out_ocr, _ = ocr(u_img)
    t_ocr = time.time() - t_o
    u_boxes = [{"text": t.strip(), "bbox": [min(p[0] for p in poly)/iw, min(p[1] for p in poly)/ih, max(p[0] for p in poly)/iw, max(p[1] for p in poly)/ih]} for poly, t, _ in (out_ocr or [])]
    u_txt = format_boxes_compact(u_boxes)
    msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": u_txt}]
    inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda:0")
    t_l = time.time()
    with torch.no_grad():
        gen = em.generate(**inp, max_new_tokens=260, do_sample=False)
    t_llm = time.time() - t_l
    user_pred = parse_json_v4(tok.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True), u_txt, True)
    print(f"\n=== [v4 LIVE USER 2026 INVOICE] (OCR={t_ocr:.2f}s + LLM={t_llm:.2f}s) ===", flush=True)
    print(json.dumps(user_pred, ensure_ascii=False, indent=2), flush=True)

    # 2. v4 Hard Targeted Test 90 (30 passenger-transport e-VAT + 30 12306 App + 30 Ride-hailing App)
    v4_te = json.load(open("/root/autodl-tmp/vat_exp_v4/data/v4_hard_targeted_test_90.json"))
    m_hard, h_preds, h_gts = eval_set([(s["ocr_text"], pad12(s["json"])) for s in v4_te], "v4_Hard_Targeted_90")
    by_t = defaultdict(lambda: ([], []))
    for p, g in zip(h_preds, h_gts):
        by_t[g["ticket_type"]][0].append(p); by_t[g["ticket_type"]][1].append(g)
    hard_per_type = {}
    for t, (ps, gs) in by_t.items():
        mt = compute_metrics(ps, gs)
        hard_per_type[t] = mt
        print(f"  -> [v4 Hard {t}] n={mt['n']} | type={mt['type_acc']*100:.1f}% | nn_acc={mt['non_null_acc']*100:.1f}% | F1={mt['non_null_f1']*100:.1f}% | null_rej={mt['null_reject']*100:.1f}%", flush=True)

    # 3. Real VAT 50 & Real Taxi 50 (regression check)
    ocr_vat = json.load(open("/root/autodl-tmp/vat_project/route3/ocr_real_test.json"))
    gt_vat = json.load(open("/root/autodl-tmp/vat_project/data/ds_labels_vat_test.json"))
    m_vat, _, _ = eval_set([(format_boxes_compact(ocr_vat[k]["boxes"]), pad12(gt_vat[k])) for k in sorted(gt_vat) if gt_vat[k]], "real_vat_test_50")

    ocr_tx = json.load(open("/root/autodl-tmp/vat_project/route3/ocr_taxi_test.json"))
    gt_tx = json.load(open("/root/autodl-tmp/vat_project/data/ds_labels_taxi_test.json"))
    m_tx, _, _ = eval_set([(format_boxes_compact(ocr_tx[k]["boxes"]), pad12(gt_tx[k])) for k in sorted(gt_tx) if gt_tx[k]], "real_taxi_test_50")

    summary = {
        "model": "Balanced_v4_ProductReady_PPOCRv4_Qwen0.5B_INT4",
        "weight_mb": round(weight_mb, 1),
        "total_size_mb": round(15.44 + weight_mb, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "train_s": round(train_t, 1),
        "user_2026_invoice_pred": user_pred,
        "v4_hard_targeted_90": m_hard,
        "v4_hard_targeted_per_type": hard_per_type,
        "real_vat_test_50": m_vat,
        "real_taxi_test_50": m_tx,
    }
    with open(os.path.join(OUT_EVAL, "v4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== SAVED v4_summary.json ===", flush=True)

if __name__ == "__main__":
    main()
