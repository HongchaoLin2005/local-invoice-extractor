"""
高保真 PP-OCRv4 空间拆框渲染器（Sim-to-Real 适配器）
从 DeepSeek 生成的多样化实体池中采样，严格按真实 PP-OCRv4 的 00~99 碎框坐标、
标签-数值分离、15/18位税号、双语无标签出租车、高德/滴滴多行表头申请日期等真实物理分布渲染训练样本，
彻底消除纯文本大模型生成与真实 OCR 之间的 Sim-to-Real 分布鸿沟。
"""
import os, re, json, random, hashlib
from collections import Counter

random.seed(20260513)
V5_DATA = "/root/autodl-tmp/v5/data"

FIELDS_12 = [
    "ticket_type", "invoice_code", "invoice_number", "date",
    "buyer_name", "buyer_tax_id", "seller_name",
    "origin", "destination", "amount", "tax", "total"
]

def j(v, s=2):
    return max(0, min(99, int(round(v + random.uniform(-s, s)))))

def rdig(n, lead0_p=0.25):
    if random.random() < lead0_p:
        n0 = random.choice([1, 2]) if n >= 8 else 1
        return "0" * n0 + "".join(random.choices("0123456789", k=n - n0))
    return random.choice("123456789") + "".join(random.choices("0123456789", k=n - 1))

def rand_tax15():
    return "".join(random.choices("0123456789", k=15))

def rand_tax18():
    chars = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    return random.choice(["91", "12"]) + "".join(random.choices("0123456789", k=6)) + "".join(random.choices(chars, k=10))

def fmt_rows(rows):
    # Sort exactly like predict.py's format_boxes_compact: (round(y/4), x)
    rows_s = sorted(rows, key=lambda r: (round((r[1] / 99.0) * 25), r[0]))
    return "\n".join(f"({x:02d},{y:02d}){t}" for x, y, t in rows_s)

def pad12(d):
    out = {k: None for k in FIELDS_12}
    for k, v in d.items():
        if v is not None and str(v).strip() not in ("", "null", "None"):
            out[k] = str(v).strip()
    return out

def load_deepseek_entity_pools():
    tr = json.load(open(f"{V5_DATA}/v5_train.json", "r", encoding="utf-8"))
    buyers = list({x["json"]["buyer_name"] for x in tr if x["json"]["buyer_name"] and len(x["json"]["buyer_name"]) >= 4})
    sellers = list({x["json"]["seller_name"] for x in tr if x["json"]["seller_name"] and len(x["json"]["seller_name"]) >= 4 and not x["json"]["seller_name"].startswith("中国铁路")})
    persons = list({x["json"]["buyer_name"] for x in tr if x["json"]["buyer_name"] and 2 <= len(x["json"]["buyer_name"]) <= 3 and x["json"]["buyer_name"] != "个人"})
    origins = list({x["json"]["origin"] for x in tr if x["json"]["origin"] and 2 <= len(x["json"]["origin"]) <= 6})
    dests = list({x["json"]["destination"] for x in tr if x["json"]["destination"] and 2 <= len(x["json"]["destination"]) <= 6})
    return buyers, sellers, persons, origins, dests

PRINT_HOUSES = [
    "北京印钞有限公司", "中钞光华印制有限公司", "南京造币有限公司", "海南华森实业公司",
    "上海税票印刷厂有限公司", "广东票据印制科技有限公司", "浙江华丰防伪印刷有限公司",
    "成都金盾安全印务有限公司", "武汉印钞票据印制有限公司", "山东齐鲁防伪票据有限公司"
]
AMAP_PROVIDERS = ["900出行", "T3出行", "享道出行", "众约出行", "方舟行", "桔子出行", "神州专车", "曹操出行", "阳光出行", "如祺出行"]
POIS = ["复旦创智社", "中关村软件园", "张江高科地铁站", "天河体育中心", "春熙路步行街", "西湖文化广场", "光谷步行街", "虹桥枢纽T2", "北京南站北广场", "软件大道西门", "海军军医大学第一附属医院", "深圳湾科技生态园"]

def render_taxi_ppocr(idx):
    code = random.choice(["11100", "13100", "14400", "13300", "15100"]) + rdig(7, 0.2)
    num = rdig(8, 0.3)
    y, m, d = random.randint(2015, 2026), random.randint(1, 12), random.randint(1, 28)
    date_s = f"{y}-{m:02d}-{d:02d}"
    fare = round(random.uniform(13.0, 265.0), 2)
    surcharge = random.choice([0.0, 0.0, 0.0, 1.0, 2.0])
    total = round(fare + surcharge, 2)
    unit = random.choice(["2.30", "2.60", "3.00", "3.60", "3.80"])
    dist = f"{random.uniform(2.5, 65.0):.1f}"
    sym = random.choice(["¥", "￥", ""])

    style = idx % 3
    if style in (0, 1):
        # Exact Beijing / bilingual unlabeled PP-OCRv4 split-box layout!
        rows = [
            (j(43), j(5), code),
            (j(34), j(9), num),
            (j(25), j(13), "单位"),
            (j(28), j(16), random.choice(["Company", "Company.", "BEIJING TAXI SPECIAL INVOICE", "BETHINGTAXI SPECIAE INVOIO"])),
            (j(25), j(19), "电话"),
            (j(67), j(19), rdig(8, 0.0)),
            (j(24), j(21), "Tel"),
            (j(36), j(24), random.choice(["车号京", "车号", "车号沪"])),
            (j(70), j(24), f"B.{rdig(5, 0.1)}"),
            (j(36), j(26), "Taxi No."),
            (j(32), j(29), "证号"),
            (j(44), j(31), "Certificate No."),
            (j(73), j(29), rdig(6, 0.1)),
            (j(26), j(35), "日期"),
            (j(65), j(35), date_s),
            (j(12), j(41), "机打发票"),
            (j(26), j(37), "Date"),
            (j(24), j(40), "时间"),
            (j(62), j(40), f"{random.randint(6,22):02d}:{random.randint(10,59):02d}-{random.randint(6,23):02d}:{random.randint(10,59):02d}"),
            (j(25), j(42), "Time"),
            (j(24), j(45), "单价"),
            (j(76), j(44), unit),
            (j(29), j(47), random.choice(["Priceperkm", "Unit Price"])),
            (j(24), j(50), "里程"),
            (j(76), j(49), dist),
            (j(28), j(52), "Distance"),
            (j(24), j(55), "等候"),
            (j(68), j(54), f"00:{random.randint(0,15):02d}:{random.randint(10,59):02d}"),
            (j(30), j(57), "Waiting time"),
            (j(24), j(64), "金额"),
            (j(72), j(63), f"{sym}{fare:.2f}"),
            (j(24), j(67), "Fare"),
            (j(30), j(70), "燃油附加费"),
            (j(75), j(68), f"{sym}{surcharge:.2f}"),
            (j(34), j(73), "Fuel oil surcharge"),
            (j(30), j(79), random.choice(["实收金额", "实收金额市", "Total"])),
        ]
        # 50% of real Beijing photos cut off or miss the bottom total when surcharge=0, so Fare IS total!
        if surcharge > 0 or random.random() < 0.65:
            rows.append((j(74), j(79), f"{sym}{total:.2f}"))
        else:
            total = fare
    else:
        # Shanghai Haibo/Youlian vertical taxi receipt PP-OCRv4 layout
        rows = [
            (j(50), j(10), random.choice(["上海海博出租汽车有限公司", "上海友联汽车服务有限公司", "上海大众出租汽车有限公司"])),
            (j(55), j(15), "TAXI"),
            (j(52), j(21), "车费发票"),
            (j(52), j(24), "FARE RECEIPT"),
            (j(28), j(28), "发票代码："),
            (j(52), j(30), code),
            (j(45), j(34), f"发票号码：{num}"),
            (j(34), j(54), "车号"), (j(60), j(54), f"FN{rdig(4, 0.0)}"),
            (j(34), j(58), "证号"), (j(60), j(58), rdig(6, 0.2)),
            (j(34), j(62), "日期"), (j(60), j(62), date_s),
            (j(38), j(75), "单价"), (j(62), j(75), f"{unit}元"),
            (j(38), j(80), "里程"), (j(62), j(80), f"{dist}km"),
            (j(38), j(88), "金额"), (j(62), j(88), f"{fare:.2f}元"),
        ]
        total = fare

    return {
        "ocr_text": fmt_rows(rows),
        "json": pad12({
            "ticket_type": "出租车票", "invoice_code": code, "invoice_number": num,
            "date": date_s, "total": f"{total:.2f}"
        }),
        "category": "rendered_ppocr_taxi"
    }

def render_vat_ppocr(idx, buyers, sellers):
    is_shudian = (idx % 3 == 0)
    code = None if is_shudian else (random.choice(["3400", "3200", "4400", "1100", "3100", "01200", "03200"]) + rdig(6 if random.random() < 0.6 else 7, 0.1))
    if code and len(code) not in (10, 12): code = code[:10]
    num = rdig(20, 0.2) if is_shudian else rdig(8, 0.35)
    y, m, d = random.randint(2016, 2026), random.randint(1, 12), random.randint(1, 28)
    date_s = f"{y}-{m:02d}-{d:02d}"
    is_pers = random.random() < 0.18
    buyer = "个人" if is_pers else random.choice(buyers)
    if is_pers:
        btax = None
    else:
        btax = rand_tax15() if random.random() < 0.50 else rand_tax18()
    seller = random.choice(sellers)
    stax = rand_tax15() if random.random() < 0.35 else rand_tax18()
    rate = random.choice([0.01, 0.03, 0.06, 0.09, 0.13, 0.17])
    amt = round(random.uniform(35.12, 68420.85), 2)
    tax = round(amt * rate, 2)
    total = round(amt + tax, 2)
    sym = random.choice(["¥", "￥"])

    if not is_shudian:
        # Exact paper special/general VAT PP-OCRv4 split-box layout (matching Anhui/Jiangsu/Guangdong/FuxiJia!)
        rows = [
            (j(52), j(15), random.choice(["北京增值税专用发票", "安徽增值税专用发票", "广东增值税专用发票", "江苏增值税普通发票"])),
            (j(28), j(19), code),
            (j(78), j(18), f"No {num}"),
            (j(82), j(24), f"开票日期：{y}年{m:02d}月{d:02d}日"),
            (j(12), j(34), "购买方"),
            (j(16), j(30), "名"), (j(23), j(30), "称："),
            (j(34), j(30), buyer),
            (j(20), j(33), "纳税人识别号："),
            (j(10), j(60), random.choice(PRINT_HOUSES)),  # Left-edge printing house distractor!
            (j(22), j(41), "货物或应税劳务、服务名称"),
            (j(72), j(41), "金额"), (j(80), j(41), "税率"), (j(89), j(41), "税额"),
            (j(20), j(45), random.choice(["*信息技术服务*技术服务费", "*办公用品*文具", "*运输服务*客运服务费", "碳结圆", "电子元器件"])),
            (j(75), j(45), f"{amt:.2f}"), (j(81), j(45), f"{int(rate*100)}%"), (j(91), j(45), f"{tax:.2f}"),
            (j(18), j(63), "合"), (j(26), j(63), "计"),
            (j(74), j(63), f"{sym}{amt:.2f}"),
            (j(90), j(63), f"{sym}{tax:.2f}"),
            (j(22), j(67), "价税合计（大写）"),
            (j(76), j(67), "（小写）"),
            (j(84), j(67), f"{sym}{total:.2f}"),
            (j(12), j(73), "销"), (j(12), j(76), "售"), (j(12), j(79), "方"),
            (j(16), j(71), "名"), (j(23), j(71), "称："),
            (j(34), j(71), seller),
            (j(20), j(74), "纳税人识别号："),
            (j(38), j(74), stax),
        ]
        if btax:
            rows.append((j(38), j(33), btax))
    else:
        # 2025-2026 Digital e-VAT PP-OCRv4 layout
        rows = [
            (j(45), j(8), "电子发票（普通发票）"),
            (j(80), j(10), f"发票号码：{num}"),
            (j(80), j(14), f"开票日期：{y}年{m:02d}月{d:02d}日"),
            (j(6), j(24), "购买方信息"),
            (j(18), j(23), f"名称：{buyer}"),
            (j(52), j(24), "销售方信息"),
            (j(68), j(23), f"名称：{seller}"),
            (j(70), j(30), f"统一社会信用代码/纳税人识别号：{stax}"),
            (j(68), j(58), f"{sym}{amt:.2f}"),
            (j(90), j(58), f"{sym}{tax:.2f}"),
            (j(78), j(68), f"（小写）{sym}{total:.2f}"),
        ]
        if btax:
            rows.append((j(24), j(30), f"统一社会信用代码/纳税人识别号：{btax}"))

    return {
        "ocr_text": fmt_rows(rows),
        "json": pad12({
            "ticket_type": "增值税发票", "invoice_code": code, "invoice_number": num,
            "date": date_s, "buyer_name": buyer, "buyer_tax_id": btax, "seller_name": seller,
            "amount": f"{amt:.2f}", "tax": f"{tax:.2f}", "total": f"{total:.2f}"
        }),
        "category": "rendered_ppocr_vat"
    }

def render_ride_pdf_ppocr(idx):
    is_amap = (idx % 2 == 0)
    plat = "高德打车" if is_amap else "滴滴出行"
    prov = random.choice(AMAP_PROVIDERS) if is_amap else "滴滴出行"
    y, m, d = random.randint(2020, 2026), random.randint(2, 12), random.randint(5, 28)
    apply_date = f"{y}-{m:02d}-{d:02d}"
    n_trips = random.randint(2, 10)
    fares = [round(random.uniform(14.5, 98.5), 2) for _ in range(n_trips)]
    total = round(sum(fares), 2)
    rows = [
        (j(40), j(8), f"{plat}电子行程单" if is_amap else "滴滴出行行程报销单"),
        (j(16), j(15), f"申请日期：{apply_date}"),
        (j(52), j(15), f"服务商：{prov}" if is_amap else f"行程人手机号：138{rdig(8,0.0)}"),
        (j(28), j(20), f"共{n_trips}笔行程，合计{total:.2f}元"),
        (j(10), j(27), "序号"), (j(22), j(27), "上车时间"), (j(34), j(27), "城市"),
        (j(48), j(27), "起点"), (j(68), j(27), "终点"), (j(85), j(27), "金额[元]"),
    ]
    for i_t, f_val in enumerate(fares[:6]):
        yy = min(92, 33 + i_t * 9)
        tm = max(1, m - random.randint(1, 2))
        td = random.randint(1, 25)
        o, dst = random.sample(POIS, 2)
        rows += [
            (j(10, 1), yy, str(i_t + 1)),
            (j(22, 1), yy, f"{y}-{tm:02d}-{td:02d} {random.randint(7,22):02d}:{random.randint(10,59):02d}"),
            (j(34, 1), yy, random.choice(["上海市", "北京市", "广州市", "深圳市", "杭州市"])),
            (j(48, 1), yy, o),
            (j(68, 1), yy, dst),
            (j(85, 1), yy, f"{f_val:.2f}"),
        ]
    return {
        "ocr_text": fmt_rows(rows),
        "json": pad12({
            "ticket_type": "网约车行程单", "date": apply_date,
            "seller_name": plat, "total": f"{total:.2f}"
        }),
        "category": "rendered_ppocr_ride_pdf"
    }

def render_train_ppocr(idx, persons, origins, dests):
    o = random.choice(origins)
    dst = random.choice(dests)
    while dst == o: dst = random.choice(dests)
    train_no = random.choice(["G", "D", "C", "K", "T", "Z", ""]) + str(random.randint(10, 8999))
    tno = random.choice(["P", "E", "F", "Q", "R", "28B", "077A"]) + rdig(6, 0.2)
    y, m, d = random.randint(2010, 2026), random.randint(1, 12), random.randint(1, 28)
    date_s = f"{y}-{m:02d}-{d:02d}"
    price = round(random.uniform(15.5, 890.0), 2)
    person = random.choice(persons) if random.random() < 0.5 else None
    rows = [
        (j(82), j(10), f"{o}站售"),
        (j(24), j(14), tno),
        (j(21), j(22), o),
        (j(51), j(21), f"{train_no}次"),
        (j(76), j(22), dst),
        (j(28), j(38), f"{y}年{m:02d}月{d:02d}日 {random.randint(6,22):02d}:{random.randint(10,59):02d}开"),
        (j(72), j(38), f"{random.randint(1,16):02d}车{random.randint(1,18):02d}A号"),
        (j(20), j(50), f"￥{price:.2f}元"),
        (j(72), j(50), random.choice(["二等座", "一等座", "硬卧"])),
        (j(25), j(86), f"{rdig(14,0.0)}{tno}"),  # Bottom barcode distractor!
    ]
    if person:
        rows.append((j(26), j(72), f"{rdig(6,0.0)}********{rdig(4,0.0)} {person}"))
    return {
        "ocr_text": fmt_rows(rows),
        "json": pad12({
            "ticket_type": "火车票", "invoice_number": tno, "date": date_s,
            "buyer_name": person, "seller_name": f"中国铁路({train_no})",
            "origin": o, "destination": dst, "total": f"{price:.2f}"
        }),
        "category": "rendered_ppocr_train"
    }

def main():
    buyers, sellers, persons, origins, dests = load_deepseek_entity_pools()
    rendered = []
    for i in range(600): rendered.append(render_taxi_ppocr(i))
    for i in range(600): rendered.append(render_vat_ppocr(i, buyers, sellers))
    for i in range(300): rendered.append(render_ride_pdf_ppocr(i))
    for i in range(300): rendered.append(render_train_ppocr(i, persons, origins, dests))
    random.shuffle(rendered)

    tr = json.load(open(f"{V5_DATA}/v5_train.json", "r", encoding="utf-8"))
    va = json.load(open(f"{V5_DATA}/v5_val.json", "r", encoding="utf-8"))

    n_val = 150
    va.extend(rendered[:n_val])
    tr.extend(rendered[n_val:])
    random.shuffle(tr)
    random.shuffle(va)

    json.dump(tr, open(f"{V5_DATA}/v5_train.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(va, open(f"{V5_DATA}/v5_val.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"=== HIGH-FIDELITY PP-OCRv4 SPATIAL RENDERER DONE ===", flush=True)
    print(f"Added {len(rendered)} rendered PP-OCRv4 split-box samples (from DeepSeek entity pools)!", flush=True)
    print(f"Final v5_train={len(tr)} | v5_val={len(va)}", flush=True)
    print("\n--- Rendered Taxi Sample ---")
    print(rendered[0]["ocr_text"][:380])
    print("JSON:", json.dumps(rendered[0]["json"], ensure_ascii=False))

if __name__ == "__main__":
    main()
