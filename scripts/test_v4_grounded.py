import os, re, json, time, cv2, torch
from difflib import SequenceMatcher
import onnxruntime as ort
_orig = ort.InferenceSession.__init__
def _p(self, pb, sess_options=None, *a, **kw):
    if sess_options is None: sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4; sess_options.inter_op_num_threads = 1
    return _orig(self, pb, sess_options=sess_options, *a, **kw)
ort.InferenceSession.__init__ = _p

from rapidocr_onnxruntime import RapidOCR
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import sys
sys.path.insert(0, "/root/autodl-tmp/vat_exp_v4")
from train_and_eval_v4 import parse_json_v4, pad12
sys.path.insert(0, "/root/autodl-tmp/vat_exp_v3_boost/eval")
from eval_v3_all import FIELDS_12, SYS_PROMPT, compute_metrics, norm_val
sys.path.insert(0, "/root/autodl-tmp/vat_project/exp4_qwen05b_balanced")
from train_and_eval_v2 import format_boxes_compact

MERGED_V4 = "/root/autodl-tmp/vat_exp_v4/ckpt/merged_v4_fp16"

LABEL_PREFIX_RE = re.compile(
    r"^(?:\(\d{2},\d{2}\))?\s*(?:购买方名称|销售方名称|名\s*称|旅客姓名|乘车人|出行人|出发地|到达地|上车点|下车点|起点|终点|填开单位|承运人)\s*[：:]?\s*"
)

def extract_ocr_candidates(ocr_txt):
    """Extract clean single lines and spatially close merged line pairs (same column) from OCR text."""
    parsed = []
    for line in ocr_txt.split("\n"):
        line = line.strip()
        if not line: continue
        m = re.match(r"^\((\d{2}),(\d{2})\)(.*)$", line)
        if m:
            cx, cy, txt = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        else:
            cx, cy, txt = -1, -1, line
        clean = LABEL_PREFIX_RE.sub("", txt).strip()
        if clean:
            parsed.append((cx, cy, clean))

    singles = [t for _, _, t in parsed]
    merged = []
    for i in range(len(parsed)):
        x1, y1, t1 = parsed[i]
        for j in range(i + 1, min(len(parsed), i + 8)):
            x2, y2, t2 = parsed[j]
            # Merge if no coords (adjacent) OR horizontally aligned (|dx|<=5) & vertically close (0<dy<=8)
            if (x1 == -1 and j == i + 1) or (x1 != -1 and abs(x1 - x2) <= 5 and 0 < (y2 - y1) <= 8):
                merged.append(t1 + t2)
    return singles, merged

def ground_entity_to_ocr(val, singles, merged):
    """Generic OCR grounding: fixes hallucinated suffix continuation AND missing wrapped characters."""
    if not val or len(val) < 2:
        return val
    # 1. Exact substring match in single lines or merged wrapped lines -> already grounded!
    if any(val in s for s in singles) or any(val in m for m in merged):
        return val

    # 2. Hallucinated suffix truncation (e.g. '中国人民大学-Fuzhou站' or '中国人民大学国际商学院' -> '中国人民大学')
    prefix_hits = [s for s in singles if len(s) >= 2 and val.startswith(s)]
    if prefix_hits:
        best_prefix = max(prefix_hits, key=len)
        # Ensure it's not trivially matching a 1-2 char header word unless ratio is reasonable
        if len(best_prefix) >= 3 or len(best_prefix) / len(val) >= 0.5:
            return best_prefix

    # 3. Wrapped-line restoration (e.g. '金山|福州首开中庚聚龙酒店' -> '金山|福州首开中庚聚龙精选酒店')
    best_cand, best_score = None, 0.0
    for cand in merged + singles:
        if len(cand) < len(val):
            continue
        ratio = SequenceMatcher(None, val, cand).ratio()
        # Check prefix overlap + high similarity
        if ratio > best_score and ratio >= 0.82 and cand[:3] == val[:3]:
            best_score = ratio
            best_cand = cand
    if best_cand:
        return best_cand

    return val

def parse_json_v4_grounded(raw_out, ocr_txt):
    pred = parse_json_v4(raw_out, ocr_txt, enable_rules=True)
    singles, merged = extract_ocr_candidates(ocr_txt)
    for field in ("buyer_name", "seller_name", "origin", "destination"):
        if pred.get(field):
            # Do not alter formatted '中国铁路(G1234)'
            if field == "seller_name" and pred[field].startswith("中国铁路("):
                continue
            pred[field] = ground_entity_to_ocr(pred[field], singles, merged)
    return pred

def main():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(MERGED_V4, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MERGED_V4, quantization_config=bnb, device_map="cuda:0", use_kernels=False, local_files_only=True).eval()
    ocr = RapidOCR()

    # 1. Test both user 2026 real invoices BEFORE vs AFTER OCR grounding!
    for title, path in [
        ("用户2026真图1: 旅客运输数电发票", "/root/autodl-tmp/vat_exp_v3_boost/eval/user_test_invoice.jpg"),
        ("用户2026真图2: 铁路电子客票", "/root/autodl-tmp/vat_exp_v4/eval/user_test_railway.jpg"),
    ]:
        img = cv2.imread(path)
        ih, iw = img.shape[:2]
        out, _ = ocr(img)
        boxes = [{"text": t.strip(), "bbox": [min(p[0] for p in poly)/iw, min(p[1] for p in poly)/ih, max(p[0] for p in poly)/iw, max(p[1] for p in poly)/ih]} for poly, t, _ in (out or [])]
        ocr_txt = format_boxes_compact(boxes)
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": ocr_txt}]
        inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=260, do_sample=False)
        raw_out = tok.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        p_raw = parse_json_v4(raw_out, ocr_txt, enable_rules=True)
        p_gnd = parse_json_v4_grounded(raw_out, ocr_txt)
        print(f"\n================ {title} ================")
        print("[BEFORE grounding]:", json.dumps(p_raw, ensure_ascii=False))
        print("[AFTER  grounding]:", json.dumps(p_gnd, ensure_ascii=False))

    # 2. Regression check on real_vat_test_50 to verify grounding improves or preserves accuracy!
    ocr_vat = json.load(open("/root/autodl-tmp/vat_project/route3/ocr_real_test.json"))
    gt_vat = json.load(open("/root/autodl-tmp/vat_project/data/ds_labels_vat_test.json"))
    p_before, p_after, gts = [], [], []
    for k in sorted(gt_vat):
        if not gt_vat[k]: continue
        txt = format_boxes_compact(ocr_vat[k]["boxes"])
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": txt}]
        inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=260, do_sample=False)
        raw_out = tok.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        p_before.append(parse_json_v4(raw_out, txt, True))
        p_after.append(parse_json_v4_grounded(raw_out, txt))
        gts.append(pad12(gt_vat[k]))
    m_b = compute_metrics(p_before, gts)
    m_a = compute_metrics(p_after, gts)
    print(f"\n[real_vat_test_50 BEFORE grounding] nn_acc={m_b['non_null_acc']*100:.1f}% | F1={m_b['non_null_f1']*100:.1f}% | null_rej={m_b['null_reject']*100:.1f}%")
    print(f"[real_vat_test_50 AFTER  grounding] nn_acc={m_a['non_null_acc']*100:.1f}% | F1={m_a['non_null_f1']*100:.1f}% | null_rej={m_a['null_reject']*100:.1f}%")

if __name__ == "__main__":
    main()
