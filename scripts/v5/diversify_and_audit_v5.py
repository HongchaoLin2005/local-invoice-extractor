import os, re, json, time, random, hashlib, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

random.seed(20260510)
API_KEY = os.environ["DEEPSEEK_API_KEY"]
OUT_DIR = "/root/autodl-tmp/v5/data"
RAW_PATH = f"{OUT_DIR}/raw_deepseek_v5.jsonl"

FIELDS_12 = [
    "ticket_type", "invoice_code", "invoice_number", "date",
    "buyer_name", "buyer_tax_id", "seller_name",
    "origin", "destination", "amount", "tax", "total"
]
VALID_TYPES = {"增值税发票", "出租车票", "火车票", "飞机行程单", "网约车行程单"}
BANNED_NAMES = {"张三", "李四", "王五", "赵六", "测试", "某某"}

# 1. Generate 1,200 EXTRA ultra-diverse samples with EXPLICIT anti-mode-collapse prompt + random anchors
PROVINCES = [
    "黑龙江", "吉林", "辽宁", "内蒙古", "河北", "山西", "陕西", "甘肃", "青海", "宁夏", "新疆",
    "山东", "河南", "江苏", "安徽", "浙江", "福建", "江西", "湖北", "湖南", "广东", "广西",
    "海南", "四川", "贵州", "云南", "西藏", "重庆", "天津"
]
INDUSTRIES = [
    "农业科技", "生物医药", "精密模具", "纺织印染", "冷链物流", "建筑装饰", "环保设备",
    "新材料", "仪器仪表", "食品加工", "汽车配件", "文化传媒", "物业服务", "酒店管理",
    "口腔诊所", "体育用品", "水利工程", "能源电力", "软件评测", "海洋渔业"
]

SYS_STRICT = """你是中国财务报销票据OCR训练数据专家。请严格生成高度多样化、绝不重复套路的票据OCR文本（每行带两位坐标如 (23,41)文本）与12字段标准JSON。
严格输出合法JSON对象：{"samples": [{"ocr_text": "...", "json": {"ticket_type":..., "invoice_code":..., "invoice_number":..., "date":..., "buyer_name":..., "buyer_tax_id":..., "seller_name":..., "origin":..., "destination":..., "amount":..., "tax":..., "total":...}}]}

【极其重要的多样性硬性要求，违反即作废】：
1. 严禁顺子号与常见假号：绝对禁止出现 00123456、01234567、00098765、00345678、05678901、12345678 等顺子或规律数字，所有发票代码、发票号码、客票号必须像真随机数一样杂乱无规律！
2. 严禁整百整千凑数金额：绝对禁止反复出现 100.00、500.00、1000.00、10600.00、5300.00、1130.00 等整百整千金额，每条样本金额必须带有自然的随机角分零头（例如 37.85、418.63、2749.18、163.40），且增值税严格满足 amount + tax == total！
3. 严禁扎堆常见城市与套话企业名：绝对禁止使用“武汉光谷信息技术有限公司”“杭州云栖科技有限公司”“北京科技有限公司”“张三/李四/王五”，必须严格采用本批次指定的省份、冷门二三四线城市、冷门行业企业名、生僻或多样姓氏人名！
4. 日期必须在 2015~2026 年之间充分分散到不同年份、不同月份和不同日期，严禁扎堆 2023-08-15 或 2024-11-05！
5. 防幻觉要求：原文缺失、遮挡或本票种不适用的字段必须严格填 null；火车票 seller_name 为 "中国铁路(纯车次)"；网约车多笔PDF的 total 取表头合计金额。"""

TICKET_TASKS = [
    ("vat_ultra_div", "生成10条传统纸质/数电增值税发票（含多商品行、左边缘印刷厂、旅客运输附表、免税票等）。"),
    ("taxi_ultra_div", "生成10条不同中小城市出租车机打发票（含单价/里程/等候费/附加费干扰、前导0号码）。"),
    ("train_ultra_div", "生成10条火车票（纸质无实名票、磁介质粘连车次票、12306截图与电子客票混合）。"),
    ("flight_ultra_div", "生成10条飞机电子客票行程单与航旅截图（含不同中小机场、中英混排、不同代理商与部分遮挡）。"),
    ("ride_ultra_div", "生成10条网约车行程单（一半为多笔汇总PDF取表头合计，一半为单笔App截图取实付金额）。"),
    ("occluded_ultra_div", "生成10条5票种混合高难遮挡抗幻觉样本（每条随机遮挡1~2个字段并严格标null）。"),
]

def norm_val(v):
    if v is None: return None
    s = str(v).strip()
    return None if (s == "" or s.lower() in ("null", "none")) else s

def validate_sample(s, cat):
    if not isinstance(s, dict): return None
    txt = s.get("ocr_text", "")
    js = s.get("json", {})
    if not isinstance(txt, str) or len(txt.strip()) < 20 or not isinstance(js, dict): return None
    tt = norm_val(js.get("ticket_type"))
    if tt not in VALID_TYPES: return None
    out = {k: norm_val(js.get(k)) for k in FIELDS_12}
    if out["buyer_name"] in BANNED_NAMES or out["seller_name"] in BANNED_NAMES: return None
    if out["date"]:
        m = re.match(r"^(20\d{2})-(\d{1,2})-(\d{1,2})$", out["date"])
        if not m: return None
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31): return None
        out["date"] = f"{y}-{mo:02d}-{d:02d}"
    for k in ("amount", "tax", "total"):
        if out[k]:
            try:
                v = float(out[k].replace(",", "").replace("￥", "").replace("¥", ""))
                if v < 0: return None
                out[k] = f"{v:.2f}"
            except Exception:
                return None
    if tt == "增值税发票" and out["amount"] and out["tax"] and out["total"]:
        if abs((float(out["amount"]) + float(out["tax"])) - float(out["total"])) > 0.03:
            return None
    return {"ocr_text": txt.strip(), "json": out, "category": cat}

jobs = []
for cat, base_p in TICKET_TASKS:
    for b in range(20):  # 6 * 20 * 10 = 1,200 extra ultra-diverse samples
        prov = ", ".join(random.sample(PROVINCES, 3))
        ind = ", ".join(random.sample(INDUSTRIES, 3))
        yr = random.randint(2015, 2026)
        a_lo = round(random.uniform(11.35, 189.73), 2)
        a_hi = round(random.uniform(327.41, 18943.87), 2)
        anchor = f"【本批强制锚点】省份限定：{prov}；行业限定：{ind}；主年份：{yr}年（穿插前后1年）；金额范围：{a_lo}~{a_hi}（必须带不规则角分小数）；随机编号种子：{random.randint(100000,999999)}。"
        jobs.append((cat, anchor + base_p))

def call_ds(job):
    cat, prompt = job
    body = json.dumps({
        "model": "deepseek-flash",
        "messages": [{"role": "system", "content": SYS_STRICT}, {"role": "user", "content": prompt}],
        "temperature": 0.95, "response_format": {"type": "json_object"},
    }).encode("utf-8")
    for att in range(3):
        try:
            req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode("utf-8"))
            raw = json.loads(resp["choices"][0]["message"]["content"]).get("samples", [])
            return [v for v in (validate_sample(s, cat) for s in raw) if v]
        except Exception:
            time.sleep(2 + att * 2)
    return []

print("=== Step 1: Generating 1,200 extra anchored ultra-diverse DeepSeek samples ===", flush=True)
t0 = time.time()
extra = []
with ThreadPoolExecutor(max_workers=20) as ex:
    for res in ex.map(call_ds, jobs):
        extra.extend(res)
print(f"Generated {len(extra)} extra ultra-diverse samples in {time.time()-t0:.1f}s", flush=True)

# 2. Load all raw DeepSeek samples + extra, apply synchronized anti-mode-collapse randomization!
all_rows = [json.loads(l) for l in open(RAW_PATH, "r", encoding="utf-8") if l.strip()] + extra
print(f"Total pool before diversification: {len(all_rows)}", flush=True)

def is_sequential_num(s):
    if not s or len(s) < 6: return False
    seqs = ("01234", "12345", "23456", "34567", "45678", "56789", "98765", "87654", "76543", "00000", "11111")
    return any(q in s for q in seqs)

def rand_digits_like(s):
    # Preserve prefix letters (e.g. 'P063148' or '28B063924') and exact digit length; keep ~25% leading zero
    m = re.match(r"^([A-Za-z0-9]{0,3}[A-Za-z])(\d+)$", s)
    if m:
        pref, digs = m.group(1), m.group(2)
        return pref + "".join(random.choices("0123456789", k=len(digs)))
    if s.isdigit():
        if s.startswith("0") or random.random() < 0.20:
            n0 = random.choice([1, 2]) if len(s) >= 8 else 1
            return "0" * n0 + "".join(random.choices("0123456789", k=len(s) - n0))
        return random.choice("123456789") + "".join(random.choices("0123456789", k=len(s) - 1))
    return s

seen_codes = Counter()
seen_nums = Counter()
seen_dates = Counter()
seen_totals = Counter()
seen_buyers = Counter()
seen_hash = set()

PUBLIC_HIGH_FREQ = {"个人", "中国铁路", "滴滴出行", "高德打车", "曹操出行", "T3出行", "中国国际航空股份有限公司", "中国东方航空股份有限公司", "中国南方航空股份有限公司"}

diversified = []
random.shuffle(all_rows)
for item in all_rows:
    txt = item["ocr_text"]
    js = dict(item["json"])

    # Cap over-repeated fictional buyer companies to max 6 occurrences
    bn = js.get("buyer_name")
    if bn and bn not in PUBLIC_HIGH_FREQ and seen_buyers[bn] >= 6:
        continue

    # A. Randomize sequential or repeated invoice_code / invoice_number in BOTH ocr_text and json
    for k, counter in (("invoice_code", seen_codes), ("invoice_number", seen_nums)):
        val = js.get(k)
        if val and (is_sequential_num(val) or counter[val] >= 1):
            if val in txt:
                for _ in range(10):
                    new_v = rand_digits_like(val)
                    if not is_sequential_num(new_v) and counter[new_v] == 0:
                        txt = txt.replace(val, new_v)
                        js[k] = new_v
                        val = new_v
                        break
        if val:
            counter[val] += 1

    # B. Diversify repeated dates (> 3 occurrences) across 2015-2026 in BOTH ocr_text and json
    dt = js.get("date")
    if dt and seen_dates[dt] >= 3:
        y, mo, d = dt.split("-")
        cands_in_ocr = [f"{y}年{mo}月{d}日", f"{y}-{mo}-{d}", f"{y}/{mo}/{d}", f"{y}.{mo}.{d}"]
        matched_fmt = [c for c in cands_in_ocr if c in txt]
        if matched_fmt:
            ny = random.randint(2015, 2026)
            nm = random.randint(1, 12)
            nd = random.randint(1, 28)
            new_dt = f"{ny}-{nm:02d}-{nd:02d}"
            for old_s in matched_fmt:
                if "年" in old_s:
                    new_s = f"{ny}年{nm:02d}月{nd:02d}日"
                elif "/" in old_s:
                    new_s = f"{ny}/{nm:02d}/{nd:02d}"
                elif "." in old_s:
                    new_s = f"{ny}.{nm:02d}.{nd:02d}"
                else:
                    new_s = new_dt
                txt = txt.replace(old_s, new_s)
            js["date"] = new_dt
            dt = new_dt
    if dt:
        seen_dates[dt] += 1

    # C. Diversify repeated round totals (> 2 occurrences) with non-round exact decimals!
    tot = js.get("total")
    if tot and seen_totals[tot] >= 2:
        tt = js["ticket_type"]
        if tt == "增值税发票" and js["amount"] and js["tax"] and js["total"]:
            a_s, t_s, tot_s = js["amount"], js["tax"], js["total"]
            # Only safely co-replace if all 3 exact strings appear in txt and are distinct
            if len({a_s, t_s, tot_s}) == 3 and all(x in txt for x in (a_s, t_s, tot_s)):
                a_f, t_f = float(a_s), float(t_s)
                rate = round(t_f / a_f, 2) if a_f > 0 else 0.0
                if rate in (0.01, 0.03, 0.06, 0.09, 0.13, 0.17):
                    na = round(random.uniform(18.37, 14892.64), 2)
                    nt = round(na * rate, 2)
                    ntot = round(na + nt, 2)
                    na_s, nt_s, ntot_s = f"{na:.2f}", f"{nt:.2f}", f"{ntot:.2f}"
                    if len({na_s, nt_s, ntot_s}) == 3:
                        txt = txt.replace(tot_s, ntot_s).replace(a_s, na_s).replace(t_s, nt_s)
                        js["amount"], js["tax"], js["total"] = na_s, nt_s, ntot_s
                        tot = ntot_s
        elif tt in ("出租车票", "火车票", "网约车行程单") and tot in txt and not js["amount"] and not js["tax"]:
            if tt == "出租车票":
                ntot = round(random.uniform(13.40, 286.80), 2)
            elif tt == "火车票":
                ntot = round(random.uniform(23.50, 948.50), 2)
            else:
                ntot = round(random.uniform(14.23, 684.79), 2)
            ntot_s = f"{ntot:.2f}"
            txt = txt.replace(tot, ntot_s)
            js["total"] = ntot_s
            tot = ntot_s
    if tot:
        seen_totals[tot] += 1
    if bn:
        seen_buyers[bn] += 1

    h = hashlib.md5(re.sub(r"\s+", "", txt).encode("utf-8")).hexdigest()
    if h in seen_hash:
        continue
    seen_hash.add(h)
    diversified.append({"ocr_text": txt, "json": js, "category": item["category"]})

# Cap to 5,500 stratified (5,000 train + 500 val) with zero invoice_number overlap
random.shuffle(diversified)
target_total = min(5500, len(diversified))
selected = diversified[:target_total]

by_cat = {}
for x in selected:
    by_cat.setdefault(x["category"], []).append(x)

train_set, val_set = [], []
val_invs = set()
for cat, items in sorted(by_cat.items()):
    n_val = max(15, int(round(len(items) * (500.0 / target_total))))
    for x in items[:n_val]:
        val_set.append(x)
        if x["json"]["invoice_number"]:
            val_invs.add(x["json"]["invoice_number"])
    for x in items[n_val:]:
        if x["json"]["invoice_number"] and x["json"]["invoice_number"] in val_invs:
            continue
        train_set.append(x)

random.shuffle(train_set)
random.shuffle(val_set)
json.dump(train_set, open(f"{OUT_DIR}/v5_train.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(val_set, open(f"{OUT_DIR}/v5_val.json", "w", encoding="utf-8"), ensure_ascii=False)

# Full Diversity Audit Report
print("\n=== FINAL V5 DIVERSITY AUDIT ===", flush=True)
print(f"Train={len(train_set)} | Val={len(val_set)} | Total={len(train_set)+len(val_set)}", flush=True)
audit = {"train_count": len(train_set), "val_count": len(val_set), "fields": {}, "by_ticket_type": {}}
all_final = train_set + val_set
for x in all_final:
    t = x["json"]["ticket_type"]
    audit["by_ticket_type"][t] = audit["by_ticket_type"].get(t, 0) + 1
for field in ["invoice_code", "invoice_number", "date", "total", "buyer_name", "seller_name", "origin", "destination"]:
    vals = [r["json"][field] for r in all_final if r["json"][field]]
    c = Counter(vals)
    uniq = len(c)
    ratio = round(uniq / len(vals) * 100, 1) if vals else 0.0
    audit["fields"][field] = {"non_null": len(vals), "unique": uniq, "unique_pct": ratio, "top5": c.most_common(5)}
    print(f"  {field:15s} | non-null={len(vals):4d} | unique={uniq:4d} ({ratio:5.1f}%) | top3={c.most_common(3)}", flush=True)
json.dump(audit, open(f"{OUT_DIR}/v5_diversity_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
