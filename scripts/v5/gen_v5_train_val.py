import os, re, json, time, random, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

random.seed(202605)
API_KEY = os.environ["DEEPSEEK_API_KEY"]
OUT_DIR = "/root/autodl-tmp/v5/data"
PARTIAL_PATH = f"{OUT_DIR}/raw_deepseek_v5.jsonl"

FIELDS_12 = [
    "ticket_type", "invoice_code", "invoice_number", "date",
    "buyer_name", "buyer_tax_id", "seller_name",
    "origin", "destination", "amount", "tax", "total"
]
VALID_TYPES = {"增值税发票", "出租车票", "火车票", "飞机行程单", "网约车行程单"}
BANNED_NAMES = {"张三", "李四", "王五", "赵六", "测试", "某某"}

SYS_PROMPT = """你是中国财务报销票据OCR训练数据构造专家。请严格生成高度多样化、贴近真实拍照/扫描/PDF/App截图的OCR识别文本（每行带两位紧凑网格坐标如 (23,41)文本）及其100%忠实于OCR原文的12字段标准JSON。
严格输出合法JSON对象：{"samples": [{"ocr_text": "...", "json": {"ticket_type":..., "invoice_code":..., "invoice_number":..., "date":..., "buyer_name":..., "buyer_tax_id":..., "seller_name":..., "origin":..., "destination":..., "amount":..., "tax":..., "total":...}}]}

必须严格遵守的硬性规范：
1. ticket_type 必须精确为以下5类之一："增值税发票" | "出租车票" | "火车票" | "飞机行程单" | "网约车行程单"。
2. 真实多样性：每条样本都必须使用完全不同的真实风格企业名、人名、城市、车站、路段、日期、税号、发票号和金额，包含真实票面上的无关干扰信息（开户行账号、地址电话、收款人、商品规格单价数量、座次检票口、上车下车时间、里程、等候费、手机状态栏等），并模拟真实的错行、换行和轻微OCR噪声。
3. 严禁模板套话和假占位符：禁止出现“张三/李四/王五”、禁止出现“12345678/00000000”。
4. 绝对防幻觉：只要OCR原文中某个字段被遮挡、打码、无实名、乱码或本票种不适用，JSON对应字段必须严格填 null，绝不允许脑补。
5. 格式规范：date 为 "YYYY-MM-DD" 或 null；amount/tax/total 为保留两位小数的字符串如 "128.50" 或 null；号码保留前导0；10/12位为 invoice_code，8/20位或票号为 invoice_number。
6. 增值税发票：amount + tax 必须严格等于 total（误差<=0.02）；不要把左边缘竖排印刷厂名当销售方。
7. 火车票：seller_name 统一为 "中国铁路(纯车次)" 如 "中国铁路(G1001)"，不含英文站名；origin/destination 忠实原文站名（原文没“站”字不擅自加“站”）。
8. 网约车多笔行程汇总PDF：total 必须取表头“共N笔行程，合计XXX.XX元”总计金额，不要取单行金额，绝不把周几当终点。"""

# 9 diverse categories x batches x 10 samples = 5,800 raw target -> ~5,500 clean deduplicated!
CATEGORIES = [
    ("vat_paper_special", 78,
     "生成10条高度多样化的中国传统纸质增值税普通/专用发票OCR文本：涵盖不同省份、多商品明细行、不同税率(1%/3%/6%/9%/13%)、左边缘竖排印刷厂名称干扰、收款人复核开票人、部分购买方为“个人”且无税号(buyer_tax_id=null)，部分含前导0发票号码。"),
    ("vat_shudian_2026", 78,
     "生成10条2024-2026新版20位号码数电发票OCR文本：一半为旅客运输服务数电票（带出行人、身份证号、出行日期、出发地、到达地附表且长地名跨两行换行），一半为电商/餐饮/办公/住宿/高速通行/免税0税额数电普票，invoice_code严格为null。"),
    ("taxi_multicity", 72,
     "生成10条不同城市(北京/上海/广州/深圳/杭州/南京/成都/重庆/西安/武汉/厦门/天津/青岛/苏州/长沙/哈尔滨)出租车机打发票OCR文本：含车号、证号、上下车时间、单价、里程、等候费、燃油附加费/电调费干扰、前导0发票号码、部分同时印“金额”与“实收金额”(total取实收金额)。"),
    ("train_paper_magnetic", 62,
     "生成10条早期红色纸质和蓝色磁介质中国火车票OCR文本：约一半无乘车人姓名(buyer_name必须为null)，混合站名与车次粘连如(51,39)南京D3052次汉口、英文拼音行、售票站名干扰、检票口/座次信息，origin/destination严格忠实原文是否带“站”字。"),
    ("train_12306_eticket", 58,
     "生成10条12306 App订单截图、支付宝/微信铁路购票截图及2025-2026新版铁路电子客票OCR文本：含手机顶部时间电量信号、发车到达时间、席别、电子客票号、改签/退票标识、购买方/乘客姓名，seller_name格式为中国铁路(车次)。"),
    ("flight_itinerary", 68,
     "生成10条中国航空运输电子客票行程单及航旅纵横/携程机票订单截图OCR文本：中英混杂表头、按列错行展开、含票价(amount)、民航发展基金/燃油费(tax)、合计(total)、部分含额外其他税项、代理商/填开单位名称、13位电子客票号。"),
    ("ride_hailing_mixed", 72,
     "生成10条网约车行程单OCR文本（涵盖滴滴/高德/曹操/T3/享道/首汽/美团/如祺）：一半为带表头“共N笔行程，合计XXX.XX元”的多行行程报销单PDF（含周几、城市、起终点、里程、单笔金额，total严格取表头合计，origin/destination填null），一半为单笔行程App详情截图（含优惠立减、实付金额、长地址换行）。"),
    ("anti_hallucination_occluded", 62,
     "生成10条高难抗幻觉遮挡样本（均匀覆盖5类票据各2条）：故意模拟红章盖住金额或税额、马赛克打码乘客姓名、点阵日期认成无法辨认的乱码、拍照裁切掉部分区域，凡是OCR原文无法直接确认的字段JSON必须严格填null，绝不猜值。"),
    ("hard_noise_edge_cases", 30,
     "生成10条极端版面与OCR轻微噪声样本（均匀覆盖5类票据）：包含严重乱序换行、列错位、表头标签缺失、中英日符号混杂、长公司名跨行折断、小数点前后空格等真实OCR常见瑕疵，但核心字段仍可从原文准确推断。"),
]

def norm_val(v):
    if v is None: return None
    s = str(v).strip()
    return None if (s == "" or s.lower() in ("null", "none")) else s

def validate_sample(s, cat):
    if not isinstance(s, dict): return None
    txt = s.get("ocr_text", "")
    js = s.get("json", {})
    if not isinstance(txt, str) or len(txt.strip()) < 20 or not isinstance(js, dict):
        return None
    tt = norm_val(js.get("ticket_type"))
    if tt not in VALID_TYPES:
        return None
    out = {}
    for k in FIELDS_12:
        out[k] = norm_val(js.get(k))
    # Reject placeholder names / numbers
    if out["buyer_name"] in BANNED_NAMES or out["seller_name"] in BANNED_NAMES:
        return None
    for k in ("invoice_code", "invoice_number"):
        if out[k] and out[k] in ("12345678", "1234567890", "00000000"):
            return None
    # Validate & normalize date
    if out["date"]:
        m = re.match(r"^(20\d{2})-(\d{1,2})-(\d{1,2})$", out["date"])
        if not m: return None
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31): return None
        out["date"] = f"{y}-{mo:02d}-{d:02d}"
    # Validate & normalize amounts
    for k in ("amount", "tax", "total"):
        if out[k]:
            try:
                v = float(out[k].replace(",", "").replace("￥", "").replace("¥", ""))
                if v < 0: return None
                out[k] = f"{v:.2f}"
            except Exception:
                return None
    # Strict VAT math check
    if tt == "增值税发票" and out["amount"] and out["tax"] and out["total"]:
        a, t, tot = float(out["amount"]), float(out["tax"]), float(out["total"])
        if abs((a + t) - tot) > 0.03:
            return None
    return {"ocr_text": txt.strip(), "json": out, "category": cat}

jobs = []
for cat, n_batches, prompt in CATEGORIES:
    for b in range(1, n_batches + 1):
        seed_hint = f"批次#{b}/{n_batches}（随机种子={random.randint(10000,99999)}，请确保所有企业名、人名、地名、发票号、日期、金额全新不重复）："
        jobs.append((cat, b, seed_hint + prompt))

def call_ds(job):
    cat, bid, prompt = job
    body = json.dumps({
        "model": "deepseek-chat",
        "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": prompt}],
        "temperature": 0.95,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    for att in range(3):
        try:
            req = urllib.request.Request(
                "https://api.deepseek.com/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode("utf-8"))
            raw = json.loads(resp["choices"][0]["message"]["content"]).get("samples", [])
            valid = []
            for s in raw:
                v = validate_sample(s, cat)
                if v: valid.append(v)
            return cat, bid, valid
        except Exception:
            time.sleep(2 + att * 2)
    return cat, bid, []

t0 = time.time()
seen_hash = set()
seen_inv = set()
all_clean = []

# Resume support if partial file already exists
if os.path.exists(PARTIAL_PATH):
    with open(PARTIAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            h = hashlib.md5(re.sub(r"\s+", "", item["ocr_text"]).encode("utf-8")).hexdigest()
            seen_hash.add(h)
            all_clean.append(item)
    print(f"Resumed {len(all_clean)} existing samples", flush=True)

done_jobs = 0
with open(PARTIAL_PATH, "a", encoding="utf-8") as fout:
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(call_ds, job) for job in jobs]
        for fut in as_completed(futs):
            cat, bid, valid = fut.result()
            done_jobs += 1
            for item in valid:
                h = hashlib.md5(re.sub(r"\s+", "", item["ocr_text"]).encode("utf-8")).hexdigest()
                inv_key = (item["json"]["invoice_number"], item["json"]["total"], item["json"]["date"])
                if h in seen_hash:
                    continue
                if item["json"]["invoice_number"] and inv_key in seen_inv:
                    continue
                seen_hash.add(h)
                if item["json"]["invoice_number"]:
                    seen_inv.add(inv_key)
                all_clean.append(item)
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            if done_jobs % 30 == 0 or done_jobs == len(jobs):
                fout.flush()
                print(f"[{time.time()-t0:6.1f}s] jobs {done_jobs}/{len(jobs)} | unique_clean={len(all_clean)}", flush=True)

# Stratified 90/10 Train/Val split with zero invoice_number overlap
by_cat = {}
for item in all_clean:
    by_cat.setdefault(item["category"], []).append(item)

train_set, val_set = [], []
val_invs = set()
for cat, items in sorted(by_cat.items()):
    random.shuffle(items)
    n_val = max(20, int(round(len(items) * 0.09)))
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

# Summary stats
stats = {
    "total_unique_clean": len(all_clean),
    "train_count": len(train_set),
    "val_count": len(val_set),
    "elapsed_sec": round(time.time() - t0, 1),
    "by_category": {k: len(v) for k, v in sorted(by_cat.items())},
    "train_by_ticket_type": {},
    "val_by_ticket_type": {},
}
for x in train_set:
    t = x["json"]["ticket_type"]
    stats["train_by_ticket_type"][t] = stats["train_by_ticket_type"].get(t, 0) + 1
for x in val_set:
    t = x["json"]["ticket_type"]
    stats["val_by_ticket_type"][t] = stats["val_by_ticket_type"].get(t, 0) + 1

json.dump(stats, open(f"{OUT_DIR}/v5_data_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n=== V5 DATASET BUILD COMPLETE ===", flush=True)
print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
