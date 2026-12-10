"""
本地轻量化财务票据结构化抽取工具（v4 正式版）
架构：PP-OCRv4 mobile (15.4MB) + Qwen2.5-0.5B-LoRA-v4 (INT4 ~430MB) + 确定性规则与 OCR 原文忠实度校验
支持：增值税发票（含数电票/旅客运输附表）、出租车票、火车票、飞机行程单、网约车行程单

用法：
  # 识别单张图片
  python predict.py --input path/to/invoice.jpg

  # 批量识别整个文件夹（支持 jpg/png/pdf）并导出 JSON + Excel 报销表
  python predict.py --input path/to/folder --out_json output/result.json --out_excel output/reimbursement.xlsx
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import re
import glob
import json
import time
import argparse
from difflib import SequenceMatcher
import cv2
import torch
import onnxruntime as ort

# Patch ONNX Runtime thread count to avoid CPU oversubscription in containers/laptops
_orig_ort_init = ort.InferenceSession.__init__
def _patched_ort_init(self, pb, sess_options=None, *args, **kwargs):
    if sess_options is None:
        sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 1
    return _orig_ort_init(self, pb, sess_options=sess_options, *args, **kwargs)
ort.InferenceSession.__init__ = _patched_ort_init

from rapidocr_onnxruntime import RapidOCR
from transformers import AutoModelForCausalLM, AutoTokenizer

FIELDS_12 = [
    "ticket_type", "invoice_code", "invoice_number", "date",
    "buyer_name", "buyer_tax_id", "seller_name",
    "origin", "destination", "amount", "tax", "total",
]

CN_COLUMNS = {
    "file": "文件名",
    "ticket_type": "票据类型",
    "invoice_code": "发票代码",
    "invoice_number": "发票/客票号码",
    "date": "日期",
    "buyer_name": "购买方/乘客",
    "buyer_tax_id": "购买方税号",
    "seller_name": "销售方/承运人",
    "origin": "出发地",
    "destination": "目的地",
    "amount": "不含税金额",
    "tax": "税额",
    "total": "价税合计/实付金额",
}

SYS_PROMPT = (
    "你是中国财务报销票据结构化提取引擎，支持增值税发票、出租车票、火车票、飞机行程单、网约车行程单5类票据。"
    "根据输入的OCR文本，严格提取12个字段并仅输出合法JSON："
    "ticket_type, invoice_code, invoice_number, date, buyer_name, buyer_tax_id, seller_name, origin, destination, amount, tax, total。"
    "规则：日期统一YYYY-MM-DD；金额保留两位小数字符串；保留号码前导0；10/12位为invoice_code，8/20位或票号为invoice_number；"
    "图中不存在或不适用的字段必须严格填null，禁止编造。"
)

LABEL_PREFIX_RE = re.compile(
    r"^(?:\(\d{2},\d{2}\))?\s*(?:购买方名称|销售方名称|名\s*称|旅客姓名|乘车人|出行人|出发地|到达地|上车点|下车点|起点|终点|填开单位|承运人)\s*[：:]?\s*"
)


def is_password_line(txt):
    return sum(c in "<>+-*/" for c in txt) >= 4 and len(txt) >= 12


def format_boxes_compact(boxes):
    sb = sorted(boxes, key=lambda b: (round(b["bbox"][1] * 25), b["bbox"][0]))
    lines = []
    for b in sb:
        t = b["text"].strip()
        if not t or is_password_line(t):
            continue
        cx = int(round(0.5 * (b["bbox"][0] + b["bbox"][2]) * 99))
        cy = int(round(0.5 * (b["bbox"][1] + b["bbox"][3]) * 99))
        lines.append(f"({cx:02d},{cy:02d}){t}")
    return "\n".join(lines)


def norm_val(v):
    if v is None:
        return None
    s = str(v).strip()
    return None if (s == "" or s.lower() in ("null", "none")) else s


def extract_ocr_candidates(ocr_txt):
    parsed = []
    for line in ocr_txt.split("\n"):
        line = line.strip()
        if not line:
            continue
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
            if (x1 == -1 and j == i + 1) or (x1 != -1 and abs(x1 - x2) <= 5 and 0 < (y2 - y1) <= 8):
                merged.append(t1 + t2)
    return singles, merged


def _effective_chars(s):
    return [ch for ch in s if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum()]


def _extract_ocr_numbers(ocr_txt):
    no_coords = re.sub(r"\(\d{2},\d{2}\)", " ", ocr_txt).replace(",", "")
    nums = set()
    for m in re.findall(r"\d+(?:\.\d+)?", no_coords):
        try:
            nums.add(round(float(m), 2))
        except Exception:
            pass
    return nums


def ground_entity_to_ocr(val, singles, merged, reject_ungrounded=True):
    if not val or len(val) < 2:
        return val
    if any(val in s for s in singles) or any(val in m for m in merged):
        return val
    # Strip hallucinated '站' suffix even when OCR merges station + train number on one line
    if val.endswith("站") and len(val) >= 3:
        stem = val[:-1]
        if any(stem in s for s in singles) or any(stem in m for m in merged):
            return stem
    prefix_hits = [s for s in singles if len(s) >= 2 and val.startswith(s)]
    if prefix_hits:
        best_prefix = max(prefix_hits, key=len)
        if len(best_prefix) >= 3 or len(best_prefix) / len(val) >= 0.5:
            return best_prefix
    best_cand, best_score = None, 0.0
    for cand in merged + singles:
        if len(cand) < len(val):
            continue
        ratio = SequenceMatcher(None, val, cand).ratio()
        if ratio > best_score and ratio >= 0.82 and cand[:3] == val[:3]:
            best_score = ratio
            best_cand = cand
    if best_cand:
        return best_cand
    if reject_ungrounded:
        all_ocr = "".join(singles)
        eff = _effective_chars(val)
        if eff:
            overlap = sum(1 for ch in eff if ch in all_ocr)
            if overlap < min(2, len(eff)) or (overlap / len(eff)) < 0.5:
                return None
    return val


def postprocess_and_ground(raw_out, ocr_txt):
    m = re.search(r"\{.*\}", raw_out, re.S)
    if not m and "{" in raw_out:
        cand = raw_out[raw_out.find("{"):].rstrip().rstrip(",") + "}"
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

    out = {k: norm_val(d.get(k)) for k in FIELDS_12}
    # Normalize platform-name ticket_type slips and enforce non-VAT amount/tax schema
    if out["ticket_type"] and out["ticket_type"] not in ("增值税发票", "出租车票", "火车票", "飞机行程单", "网约车行程单"):
        if any(w in out["ticket_type"] for w in ("打车", "出行", "网约车", "滴滴", "高德", "曹操", "T3")):
            out["ticket_type"] = "网约车行程单"
        elif any(w in out["ticket_type"] for w in ("出租", "TAXI", "taxi")):
            out["ticket_type"] = "出租车票"
        elif any(w in out["ticket_type"] for w in ("铁路", "火车", "动车", "高铁")):
            out["ticket_type"] = "火车票"
        elif any(w in out["ticket_type"] for w in ("航空", "机票", "飞机")):
            out["ticket_type"] = "飞机行程单"
        elif any(w in out["ticket_type"] for w in ("增值", "电子发票", "发票")):
            out["ticket_type"] = "增值税发票"
    if out["ticket_type"] in ("出租车票", "火车票", "网约车行程单"):
        out["amount"] = None
        out["tax"] = None
    if out["ticket_type"] == "出租车票":
        out["buyer_name"] = None
        out["buyer_tax_id"] = None
        out["seller_name"] = None
        out["origin"] = None
        out["destination"] = None

    for k in ("amount", "tax", "total"):
        if out[k]:
            mm = re.search(r"-?\d+(?:\.\d+)?", out[k].replace(",", ""))
            out[k] = f"{float(mm.group(0)):.2f}" if mm else None
    if out["date"]:
        mm = re.search(r"(20\d{2})\D+(\d{1,2})\D+(\d{1,2})", out["date"])
        if mm and 1 <= int(mm.group(2)) <= 12 and 1 <= int(mm.group(3)) <= 31:
            out["date"] = f"{mm.group(1)}-{int(mm.group(2)):02d}-{int(mm.group(3)):02d}"
        else:
            out["date"] = None

    # Filter placeholders & URLs
    if out["buyer_tax_id"]:
        tid = out["buyer_tax_id"]
        if any(c in tid for c in "<>+-*/") or "00000000" in tid or len(tid) < 15:
            out["buyer_tax_id"] = None
    for k in ("invoice_code", "invoice_number"):
        val = out[k]
        if val and (val in ("1234567890", "00000000", "12345678") or ".cn" in val.lower() or ".com" in val.lower()):
            out[k] = None

    # Swap code/number if reversed
    c, n = out["invoice_code"], out["invoice_number"]
    if c and n and c.isdigit() and n.isdigit() and len(c) == 8 and len(n) in (10, 12):
        out["invoice_code"], out["invoice_number"] = n, c

    # Leading-zero restoration from OCR
    for k in ("invoice_code", "invoice_number"):
        val = out[k]
        if val and val.isdigit() and val not in re.findall(r"\b\d+\b", ocr_txt):
            m0 = re.search(r"(?<!\d)(0+" + re.escape(val) + r")(?!\d)", ocr_txt)
            if m0:
                out[k] = m0.group(1)

    # Amount triplet math consistency + OCR grounding (prevents fabricated amounts & fixes 2-of-3 math)
    ocr_nums = _extract_ocr_numbers(ocr_txt)
    vals = {}
    in_ocr = {}
    for k in ("amount", "tax", "total"):
        if out[k]:
            try:
                v = round(float(out[k]), 2)
                vals[k] = v
                in_ocr[k] = v in ocr_nums
            except Exception:
                pass

    derived_ok = set()
    if out["ticket_type"] == "增值税发票":
        if len(vals) == 3:
            nums = sorted(vals.values())
            ocr_cnt = sum(1 for k in ("amount", "tax", "total") if in_ocr.get(k))
            if abs((nums[0] + nums[1]) - nums[2]) <= 0.02 and ocr_cnt >= 2:
                out["tax"], out["amount"], out["total"] = f"{nums[0]:.2f}", f"{nums[1]:.2f}", f"{nums[2]:.2f}"
                derived_ok.update(("amount", "tax", "total"))
            else:
                # Recompute the 1 ungrounded/duplicated field from the 2 OCR-grounded fields
                if in_ocr.get("amount") and in_ocr.get("total") and (not in_ocr.get("tax") or vals["tax"] == vals["total"]) and vals["total"] > vals["amount"]:
                    out["tax"] = f"{vals['total'] - vals['amount']:.2f}"
                    derived_ok.add("tax")
                elif in_ocr.get("amount") and in_ocr.get("tax") and (not in_ocr.get("total") or vals["total"] == vals["amount"]) and vals["tax"] > 0:
                    out["total"] = f"{vals['amount'] + vals['tax']:.2f}"
                    derived_ok.add("total")
                elif in_ocr.get("total") and in_ocr.get("tax") and (not in_ocr.get("amount") or vals["amount"] == vals["total"]) and vals["total"] > vals["tax"]:
                    out["amount"] = f"{vals['total'] - vals['tax']:.2f}"
                    derived_ok.add("amount")
        elif len(vals) == 2:
            if in_ocr.get("total") and in_ocr.get("amount") and "tax" not in vals and vals["total"] > vals["amount"]:
                out["tax"] = f"{vals['total'] - vals['amount']:.2f}"
                derived_ok.add("tax")
            elif in_ocr.get("amount") and in_ocr.get("tax") and "total" not in vals:
                out["total"] = f"{vals['amount'] + vals['tax']:.2f}"
                derived_ok.add("total")
            elif in_ocr.get("total") and in_ocr.get("tax") and "amount" not in vals and vals["total"] >= vals["tax"]:
                out["amount"] = f"{vals['total'] - vals['tax']:.2f}"
                derived_ok.add("amount")
    elif out["ticket_type"] == "飞机行程单":
        if len(vals) == 3:
            nums = sorted(vals.values())
            ocr_cnt = sum(1 for k in ("amount", "tax", "total") if in_ocr.get(k))
            if abs((nums[0] + nums[1]) - nums[2]) <= 0.02 and ocr_cnt >= 2:
                out["tax"], out["amount"], out["total"] = f"{nums[0]:.2f}", f"{nums[1]:.2f}", f"{nums[2]:.2f}"
                derived_ok.update(("amount", "tax", "total"))

    # Reject any amount/tax/total that is neither in OCR nor mathematically derived from 2 OCR-grounded fields
    for k in ("amount", "tax", "total"):
        if out[k] and (not in_ocr.get(k)) and (k not in derived_ok):
            out[k] = None

    # Taxi OCR missing-decimal-point guard (e.g. '57.00' misread as '5700' while '56.70' exists on receipt)
    if out["ticket_type"] == "出租车票" and out["total"]:
        try:
            tot_v = float(out["total"])
            if tot_v >= 1000.0 and abs(tot_v - round(tot_v)) < 1e-6 and int(round(tot_v)) % 100 == 0:
                no_coords = re.sub(r"\(\d{2},\d{2}\)", " ", ocr_txt).replace(",", "")
                dec_cands = [float(x) for x in re.findall(r"\b(\d+\.\d{2})\b", no_coords) if 5.0 < float(x) < 500.0]
                if dec_cands:
                    # Prefer decimal candidate closest to tot_v / 100, else largest valid decimal fare on receipt
                    target = tot_v / 100.0
                    best = min(dec_cands, key=lambda x: abs(x - target))
                    out["total"] = f"{best:.2f}"
        except Exception:
            pass

    # Date year grounding: reject fabricated years absent from OCR text
    if out["date"]:
        ocr_compact = re.sub(r"\s+", "", ocr_txt)
        if out["date"][:4] not in ocr_compact:
            out["date"] = None

    # Normalize train ticket seller_name, e.g. '中国铁路(Nanjing D3052)' -> '中国铁路(D3052)'
    if out["ticket_type"] == "火车票" and out["seller_name"] and out["seller_name"].startswith("中国铁路("):
        tm = re.search(r"\b([GDCZKTYS]\d{1,4}|\d{4})\b", out["seller_name"], re.I)
        if not tm:
            tm = re.search(r"([GDCZKTYS]\d{1,4})", out["seller_name"], re.I)
        if tm:
            out["seller_name"] = f"中国铁路({tm.group(1).upper()})"
        else:
            out["seller_name"] = "中国铁路"

    # Generic OCR grounding verifier (eliminates suffix & ungrounded hallucinations)
    singles, merged = extract_ocr_candidates(ocr_txt)
    for field in ("buyer_name", "seller_name", "origin", "destination"):
        if out.get(field) and not (field == "seller_name" and out[field].startswith("中国铁路")):
            out[field] = ground_entity_to_ocr(out[field], singles, merged, reject_ungrounded=True)
    return out


class InvoiceExtractorV4:
    def __init__(self, model_dir="./models/v4_int4_release", device="auto", use_int4=True):
        self.ocr = RapidOCR()
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        cfg_path = os.path.join(model_dir, "config.json")
        is_prequant = False
        if os.path.exists(cfg_path):
            is_prequant = "quantization_config" in json.load(open(cfg_path, "r", encoding="utf-8"))

        if is_prequant and self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, device_map="cuda:0", use_kernels=False, local_files_only=True
            ).eval()
        elif self.device == "cuda" and use_int4:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, quantization_config=bnb, device_map="cuda:0",
                use_kernels=False, local_files_only=True,
            ).eval()
        else:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, dtype=dtype, use_kernels=False, local_files_only=True
            ).to(self.device).eval()

    def _load_images(self, path):
        if path.lower().endswith(".pdf"):
            import fitz  # PyMuPDF
            doc = fitz.open(path)
            imgs = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                import numpy as np
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                imgs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR))
            return imgs
        img = cv2.imread(path)
        return [img] if img is not None else []

    def predict_image(self, img):
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            s = 1280.0 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]
        t0 = time.time()
        out, _ = self.ocr(img)
        t_ocr = time.time() - t0
        boxes = [
            {
                "text": t.strip(),
                "bbox": [
                    min(p[0] for p in poly) / iw, min(p[1] for p in poly) / ih,
                    max(p[0] for p in poly) / iw, max(p[1] for p in poly) / ih,
                ],
            }
            for poly, t, _ in (out or [])
        ]
        ocr_txt = format_boxes_compact(boxes)
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": ocr_txt}]
        inp = self.tokenizer(
            self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
            return_tensors="pt",
        ).to(self.device)
        t1 = time.time()
        with torch.no_grad():
            gen = self.model.generate(**inp, max_new_tokens=260, do_sample=False)
        t_llm = time.time() - t1
        raw_out = self.tokenizer.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        result = postprocess_and_ground(raw_out, ocr_txt)
        return result, {"ocr_s": round(t_ocr, 2), "llm_s": round(t_llm, 2)}

    def predict_path(self, path):
        imgs = self._load_images(path)
        rows = []
        for idx, img in enumerate(imgs):
            res, timing = self.predict_image(img)
            fname = os.path.basename(path) if len(imgs) == 1 else f"{os.path.basename(path)}#p{idx+1}"
            rows.append({"file": fname, **res, "_timing": timing})
        return rows


def main():
    parser = argparse.ArgumentParser(description="本地轻量化财务票据抽取工具 v4")
    parser.add_argument("--input", required=True, help="单张图片/PDF 路径，或包含多张票据的文件夹路径")
    parser.add_argument("--model_dir", default="./models/v4_int4_release", help="v4 预量化 INT4 权重目录")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no_int4", action="store_true", help="禁用 GPU INT4 量化")
    parser.add_argument("--out_json", default="", help="保存 JSON 路径（可选）")
    parser.add_argument("--out_excel", default="", help="导出 Excel 报销汇总表路径（可选）")
    args = parser.parse_args()

    extractor = InvoiceExtractorV4(args.model_dir, device=args.device, use_int4=not args.no_int4)
    if os.path.isdir(args.input):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.pdf")
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(args.input, e)))
        files = sorted(files)
    else:
        files = [args.input]

    all_rows = []
    for f in files:
        for row in extractor.predict_path(f):
            all_rows.append(row)
            t = row["_timing"]
            clean_row = {k: v for k, v in row.items() if k != "_timing"}
            print(f"\n[{row['file']}] (OCR={t['ocr_s']}s + LLM={t['llm_s']}s)")
            print(json.dumps(clean_row, ensure_ascii=False, indent=2))

    clean_all = [{k: v for k, v in r.items() if k != "_timing"} for r in all_rows]
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(clean_all, f, ensure_ascii=False, indent=2)
        print(f"\n已保存 JSON -> {args.out_json}")

    if args.out_excel:
        import pandas as pd
        os.makedirs(os.path.dirname(args.out_excel) or ".", exist_ok=True)
        df = pd.DataFrame(clean_all)[list(CN_COLUMNS.keys())].rename(columns=CN_COLUMNS)
        df.to_excel(args.out_excel, index=False)
        print(f"已导出 Excel 报销表 -> {args.out_excel}")


if __name__ == "__main__":
    main()
