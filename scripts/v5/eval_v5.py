"""
v5 正式版全量评测脚本
在 100 份清晰去重零泄露真实测试集 (real_test_100.json) 与 500 条验证集 (v5_val.json) 上，
同时评测：12 字段总精确率/召回率/F1/空字段拒答率 + 金额 3 字段专项精确率/召回率/F1 + 抗幻觉规则消融对比。
"""
import os, sys, re, json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/autodl-tmp/v5")
from predict import FIELDS_12, SYS_PROMPT, postprocess_and_ground, norm_val

V5_DIR = "/root/autodl-tmp/v5"
MODEL_DIR = f"{V5_DIR}/ckpt/v5_int4_release"
AMT_FIELDS = ("amount", "tax", "total")

def parse_raw_only(raw_out):
    m = re.search(r"\{.*\}", raw_out, re.S)
    if not m: return {k: None for k in FIELDS_12}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {k: None for k in FIELDS_12}
    out = {k: norm_val(d.get(k)) for k in FIELDS_12}
    for k in AMT_FIELDS:
        if out[k]:
            mm = re.search(r"-?\d+(?:\.\d+)?", out[k].replace(",", ""))
            out[k] = f"{float(mm.group(0)):.2f}" if mm else None
    return out

def compute_metrics(preds, gts, fields=FIELDS_12):
    tp = pred_nn = gt_nn = gt_null = tn = 0
    for p, g in zip(preds, gts):
        for k in fields:
            pv, gv = norm_val(p.get(k)), norm_val(g.get(k))
            if gv is None:
                gt_null += 1
                if pv is None: tn += 1
                else: pred_nn += 1
            else:
                gt_nn += 1
                if pv is not None:
                    pred_nn += 1
                    if pv == gv: tp += 1
    P = tp / pred_nn if pred_nn else 0.0
    R = tp / gt_nn if gt_nn else 0.0
    F1 = 2 * P * R / (P + R) if (P + R) else 0.0
    NR = tn / gt_null if gt_null else 1.0
    return {
        "precision": round(P * 100, 2), "recall": round(R * 100, 2),
        "f1": round(F1 * 100, 2), "null_reject": round(NR * 100, 2),
        "tp": tp, "pred_nn": pred_nn, "gt_nn": gt_nn, "tn": tn, "gt_null": gt_null,
    }

def infer_dataset(tok, model, items, bs=16):
    raw_outs = []
    t0 = time.time()
    for i in range(0, len(items), bs):
        chunk = items[i:i+bs]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": x["ocr_text"]}],
                tokenize=False, add_generation_prompt=True
            )
            for x in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=240, do_sample=False, pad_token_id=tok.pad_token_id)
        for j in range(len(chunk)):
            raw_outs.append(tok.decode(gen[j, in_len:], skip_special_tokens=True))
    dt = round(time.time() - t0, 2)
    preds_raw = [parse_raw_only(r) for r in raw_outs]
    preds_gnd = [postprocess_and_ground(r, x["ocr_text"]) for r, x in zip(raw_outs, items)]
    return preds_raw, preds_gnd, dt

def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, device_map="cuda:0", use_kernels=False, local_files_only=True
    ).eval()

    report = {"model_dir": MODEL_DIR, "benchmarks": {}}
    for bname, path in [
        ("real_test_100", f"{V5_DIR}/data/real_test_100.json"),
        ("v5_val_500", f"{V5_DIR}/data/v5_val.json"),
    ]:
        items = json.load(open(path, "r", encoding="utf-8"))
        gts = [{k: norm_val(x["json"].get(k)) for k in FIELDS_12} for x in items]
        p_raw, p_gnd, dt = infer_dataset(tok, model, items, bs=16)

        m_raw_all = compute_metrics(p_raw, gts, FIELDS_12)
        m_gnd_all = compute_metrics(p_gnd, gts, FIELDS_12)
        m_raw_amt = compute_metrics(p_raw, gts, AMT_FIELDS)
        m_gnd_amt = compute_metrics(p_gnd, gts, AMT_FIELDS)

        by_type = {}
        for tt in sorted({g["ticket_type"] for g in gts}):
            idxs = [i for i, g in enumerate(gts) if g["ticket_type"] == tt]
            by_type[tt] = {
                "count": len(idxs),
                "all_12": compute_metrics([p_gnd[i] for i in idxs], [gts[i] for i in idxs], FIELDS_12),
                "amount_3": compute_metrics([p_gnd[i] for i in idxs], [gts[i] for i in idxs], AMT_FIELDS),
            }

        report["benchmarks"][bname] = {
            "count": len(items),
            "infer_sec": dt,
            "raw_no_rules": {"all_12": m_raw_all, "amount_3": m_raw_amt},
            "with_anti_halluc_rules": {"all_12": m_gnd_all, "amount_3": m_gnd_amt},
            "by_ticket_type": by_type,
        }
        print(f"\n=== {bname} ({len(items)} samples, {dt}s) ===", flush=True)
        print(f"  [Raw LLM ] ALL: P={m_raw_all['precision']}% R={m_raw_all['recall']}% F1={m_raw_all['f1']}% Null={m_raw_all['null_reject']}% | AMT: P={m_raw_amt['precision']}% R={m_raw_amt['recall']}% F1={m_raw_amt['f1']}%", flush=True)
        print(f"  [+Rules  ] ALL: P={m_gnd_all['precision']}% R={m_gnd_all['recall']}% F1={m_gnd_all['f1']}% Null={m_gnd_all['null_reject']}% | AMT: P={m_gnd_amt['precision']}% R={m_gnd_amt['recall']}% F1={m_gnd_amt['f1']}%", flush=True)
        for tt, info in by_type.items():
            a, am = info["all_12"], info["amount_3"]
            print(f"    - {tt:6s} (n={info['count']:3d}): ALL F1={a['f1']:5.2f}% Null={a['null_reject']:5.2f}% | AMT P={am['precision']:5.2f}% R={am['recall']:5.2f}% F1={am['f1']:5.2f}%", flush=True)

        if bname == "real_test_100":
            # Save per-sample predictions for error inspection
            details = [{"id": x["id"], "src": x["src"], "gt": g, "pred_gnd": pg} for x, g, pg in zip(items, gts, p_gnd)]
            json.dump(details, open(f"{V5_DIR}/eval/real_test_100_preds.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    out_p = f"{V5_DIR}/eval/test_metrics.json"
    json.dump(report, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved full v5 evaluation -> {out_p}", flush=True)

if __name__ == "__main__":
    main()
