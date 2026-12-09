import os, json, random
random.seed(202604)

OUT_DIR = "/root/autodl-tmp/vat_exp_v4/data"
os.makedirs(OUT_DIR, exist_ok=True)

FIELDS_12 = [
    "ticket_type", "invoice_code", "invoice_number", "date",
    "buyer_name", "buyer_tax_id", "seller_name",
    "origin", "destination", "amount", "tax", "total"
]

v3_lex = json.load(open("/root/autodl-tmp/vat_exp_v3_boost/data/v3_lexicon.json"))
old_lex = json.load(open("/root/autodl-tmp/vat_project/data/deepseek_lexicon.json"))

TR_BUYERS = list(set(v3_lex.get("train_buyers", []) + old_lex.get("buyers", [])))
TR_SELLERS = list(set(v3_lex.get("train_sellers", []) + old_lex.get("sellers", [])))
TE_BUYERS = [x for x in v3_lex.get("test_buyers", []) if x not in TR_BUYERS]
TE_SELLERS = [x for x in v3_lex.get("test_sellers", []) if x not in TR_SELLERS]

# Disjoint street/district places for passenger-transport e-invoices & ride-hailing (never contains user's test invoice places!)
TR_DISTRICTS = ["海淀区", "朝阳区", "天河区", "南山区", "浦东新区", "西湖区", "玄武区", "武侯区", "雁塔区", "江汉区", "思明区", "渝中区"]
TR_POIS = [
    "中关村软件园-东门", "望京SOHO中心-T2", "天河体育中心-南门", "深圳湾科技生态园-B座",
    "张江高科技园区-地铁口", "西湖文化广场-北入口", "新街口国际金融中心", "春熙路步行街-西口",
    "光谷步行街-A区", "高新区软件新城-一期", "陆家嘴环球金融中心", "广州南站-东出发平台",
    "虹桥枢纽-T2航站楼", "北京南站-北广场", "科韵路信息港-南门", "大学城中环西路-宿舍区"
]
TE_DISTRICTS = ["鼓楼区", "历下区", "岳麓区", "姑苏区", "鄞州区", "滨湖区", "蜀山区", "青秀区"]
TE_POIS = [
    "软件大道创新基地-西门", "五一广场商业中心-东口", "独墅湖科教创新区-南门", "南部商务区大厦-A座",
    "千佛山风景区-正门", "三坊七巷历史街区-北口", "滨湖国际会展中心", "东盟商务区金融广场"
]

TR_RIDE_SELLERS = [
    "北京滴滴出行科技有限公司", "广州滴滴畅行科技有限公司", "上海滴滴出行信息有限公司",
    "杭州高德打车科技有限公司", "深圳曹操出行服务有限公司", "南京T3出行科技有限公司",
    "成都首汽约车服务有限公司", "武汉享道出行科技有限公司"
]
TE_RIDE_SELLERS = [
    "厦门如祺出行科技有限公司", "苏州美团打车服务有限公司", "长沙阳光出行科技有限公司", "西安滴答出行科技有限公司"
]

TR_STATIONS = ["北京南站", "北京西站", "上海虹桥站", "广州南站", "深圳北站", "杭州东站", "南京南站", "武汉站", "成都东站", "西安北站", "天津站", "长沙南站", "郑州东站", "济南西站"]
TE_STATIONS = ["珠海站", "佛山西站", "无锡东站", "宁波站", "温州南站", "南昌西站", "贵阳北站", "昆明南站", "青岛北站", "太原南站"]

SURNAMES_TR = list("张王李赵刘陈杨黄周吴徐孙马朱胡郭何高林罗")
SURNAMES_TE = list("郑梁谢宋唐许邓冯韩曹彭曾萧田董潘袁蔡蒋余")
GIVEN_TR = list("伟芳娜敏静丽强磊洋艳勇军杰娟涛明超秀兰霞平刚")
GIVEN_TE = list("宇轩浩然子涵梓萱思源嘉豪欣怡博文晨曦奕辰")

def rand_person(is_test=False):
    sn = SURNAMES_TE if is_test else SURNAMES_TR
    gn = GIVEN_TE if is_test else GIVEN_TR
    return random.choice(sn) + "".join(random.choices(gn, k=random.choice([1, 2])))

def rand_digits(n, lead0=False):
    return ("0" + "".join(random.choices("0123456789", k=n-1))) if lead0 else "".join(random.choices("0123456789", k=n))

def rand_tax_id():
    chars = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    prefix = random.choice(["91", "12"])
    return prefix + "".join(random.choices("0123456789", k=6)) + "".join(random.choices(chars, k=10))

def j(v, s=2): return max(0, min(99, int(round(v + random.uniform(-s, s)))))

def pad12(d):
    out = {k: None for k in FIELDS_12}
    for k in FIELDS_12:
        v = d.get(k)
        if v is not None and str(v).strip() not in ("", "null", "None"):
            out[k] = str(v).strip()
    return out

def make_passenger_shudian_vat(idx, is_test=False):
    """2025-2026 New Digital Passenger-Transport VAT Invoice with embedded origin/destination table & line wraps!"""
    b_pool = TE_BUYERS if is_test else TR_BUYERS
    s_pool = TE_RIDE_SELLERS if is_test else TR_RIDE_SELLERS
    d_pool = TE_DISTRICTS if is_test else TR_DISTRICTS
    p_pool = TE_POIS if is_test else TR_POIS

    num = rand_digits(20, lead0=(random.random() < 0.2))
    y, m, d = random.randint(2024, 2026), random.randint(1, 12), random.randint(1, 25)
    issue_date = f"{y}-{m:02d}-{d:02d}"
    trip_d = max(1, d - random.randint(0, 5))
    trip_date = f"{y}-{m:02d}-{trip_d:02d}"

    buyer = random.choice(b_pool)
    btax = rand_tax_id() if random.random() < 0.85 else None
    seller = random.choice(s_pool)
    stax = rand_tax_id()
    passenger = rand_person(is_test)
    id_mask = f"{random.randint(110101,650102)}********{random.randint(1000,9999)}"

    d1, d2 = random.sample(d_pool, 2)
    p1, p2 = random.sample(p_pool, 2)
    sep = random.choice(["|", "｜", ""])
    orig_full = f"{d1}{sep}{p1}"
    dest_full = f"{d2}{sep}{p2}"

    rate = random.choice([0.03, 0.06, 0.09])
    total = round(random.uniform(14.0, 280.0), 2)
    amt = round(total / (1.0 + rate), 2)
    tax = round(total - amt, 2)
    vehicle = random.choice(["出租车", "网约车", "客车", "快车"])

    # Simulate exact side-by-side digital VAT invoice layout with wrapped origin/destination!
    rows = [
        (j(42), j(8), "电子发票（普通发票）"),
        (j(20), j(10), "旅客运输服务"),
        (j(82), j(9), f"发票号码：{num}"),
        (j(81), j(13), f"开票日期：{y}年{m:02d}月{d:02d}日"),
        (j(4), j(24), "购买方信息"),
        (j(15), j(23), f"名称：{buyer}"),
        (j(50), j(24), "销售方信息"),
        (j(65), j(23), f"名称：{seller}"),
    ]
    if btax:
        rows.append((j(24), j(31), f"统一社会信用代码/纳税人识别号：{btax}"))
    else:
        rows.append((j(24), j(31), "统一社会信用代码/纳税人识别号："))
    rows.append((j(72), j(31), f"统一社会信用代码/纳税人识别号：{stax}"))

    rows += [
        (j(16), j(37), "项目名称"), (j(36), j(37), "单价"), (j(51), j(37), "数量"),
        (j(66), j(37), "金额"), (j(78), j(37), "税率/征收率"), (j(93), j(37), "税额"),
        (j(12), j(40), "*交通运输服务*客运服务费"),
        (j(36), j(40), f"{amt:.2f}"), (j(51), j(40), "1"), (j(66), j(40), f"{amt:.2f}"),
        (j(78), j(40), f"{int(rate*100)}%"), (j(94), j(40), f"{tax:.2f}"),
        (j(14), j(53), "合计"), (j(68), j(53), f"￥{amt:.2f}"), (j(93), j(53), f"￥{tax:.2f}"),
        (j(7), j(56), "出行人"), (j(7), j(59), passenger),
        (j(21), j(56), "有效身份证件号"), (j(21), j(59), id_mask),
        (j(35), j(56), "出行日期"), (j(35), j(59), trip_date),
        (j(50), j(55), "出发地"),
        (j(67), j(56), "到达地"),
        (j(90), j(56), "交通工具类型"), (j(90), j(59), vehicle),
    ]
    # Split origin and destination across 2 lines (like real RapidOCR on narrow table cells!)
    if "-" in orig_full and random.random() < 0.75:
        a, b = orig_full.split("-", 1)
        rows.append((j(50), j(58), a))
        rows.append((j(50), j(62), "-" + b))
    elif len(orig_full) > 8 and random.random() < 0.6:
        mid = len(orig_full) - 3
        rows.append((j(50), j(58), orig_full[:mid]))
        rows.append((j(50), j(62), orig_full[mid:]))
    else:
        rows.append((j(50), j(59), orig_full))

    if "-" in dest_full and random.random() < 0.75:
        a, b = dest_full.split("-", 1)
        rows.append((j(67), j(59), a))
        rows.append((j(68), j(62), "-" + b))
    elif len(dest_full) > 8 and random.random() < 0.6:
        mid = len(dest_full) - 4
        rows.append((j(67), j(59), dest_full[:mid]))
        rows.append((j(68), j(62), dest_full[mid:]))
    else:
        rows.append((j(67), j(59), dest_full))

    rows += [
        (j(12), j(72), "价税合计（大写）"),
        (j(71), j(72), f"（小写）￥{total:.2f}"),
        (j(15), j(94), f"开票人：{rand_person(is_test)}"),
    ]

    rows.sort(key=lambda r: (r[1] // 4, r[0]))
    use_coord = (idx % 3 != 0)
    txt = "\n".join(f"({x:02d},{y_:02d}){t}" for x, y_, t in rows) if use_coord else "\n".join(t for _, _, t in rows)
    gt = pad12({
        "ticket_type": "增值税发票",
        "invoice_code": None,
        "invoice_number": num,
        "date": issue_date,
        "buyer_name": buyer,
        "buyer_tax_id": btax,
        "seller_name": seller,
        "origin": orig_full,
        "destination": dest_full,
        "amount": f"{amt:.2f}",
        "tax": f"{tax:.2f}",
        "total": f"{total:.2f}",
    })
    return {"ocr_text": txt, "json": gt}

def make_12306_app_train(idx, is_test=False):
    """12306 App screenshot / electronic ticket / refund voucher with STRICT unified 12-field schema."""
    st_pool = TE_STATIONS if is_test else TR_STATIONS
    orig, dest = random.sample(st_pool, 2)
    train_no = random.choice(["G", "D", "C", "Z", "K"]) + str(random.randint(1, 9999))
    order_no = "E" + rand_digits(9, lead0=(random.random() < 0.25))
    y, m, d = random.randint(2022, 2026), random.randint(1, 12), random.randint(1, 28)
    date_std = f"{y}-{m:02d}-{d:02d}"
    price = round(random.uniform(22.0, 1280.0), 1)
    passenger = rand_person(is_test)
    if random.random() < 0.4:
        passenger_disp = passenger[0] + "**"
    else:
        passenger_disp = passenger
    seat = random.choice(["二等座", "一等座", "商务座", "硬卧"])
    style = random.choice(["app_order", "eticket", "refund"])

    if style == "app_order":
        lines = [
            f"{random.randint(8,22):02d}:{random.randint(10,59):02d} 5G {random.randint(30,99)}%",
            "← 订单详情",
            f"订单号：{order_no}",
            "状态：已支付",
            f"车次：{train_no}次 {seat}",
            f"{orig} {random.randint(6,20):02d}:15 → {dest} {random.randint(8,23):02d}:40",
            f"乘车日期：{date_std}",
            f"票价：￥{price:.2f}",
            f"乘车人：{passenger_disp}",
            f"身份证：{random.randint(110101,650102)}********{random.randint(1000,9999)}",
            "请携带有效身份证件乘车 12306.cn",
        ]
        gt = pad12({
            "ticket_type": "火车票",
            "invoice_number": order_no,
            "date": date_std,
            "buyer_name": passenger_disp,
            "seller_name": f"中国铁路({train_no})",
            "origin": orig,
            "destination": dest,
            "total": f"{price:.2f}",
        })
    elif style == "eticket":
        lines = [
            "中国铁路 电子客票",
            f"{train_no} 次 {seat}",
            f"{orig} → {dest}",
            f"{y}年{m}月{d}日 {random.randint(6,22):02d}:30开 {random.randint(1,16):02d}车{random.randint(1,18):02d}A号",
            f"￥{price:.2f} 乘车人 {passenger_disp}",
            f"12306 App 订单号 {order_no}",
            "报销凭证 仅限报销使用",
        ]
        gt = pad12({
            "ticket_type": "火车票",
            "invoice_number": order_no,
            "date": date_std,
            "buyer_name": passenger_disp,
            "seller_name": f"中国铁路({train_no})",
            "origin": orig,
            "destination": dest,
            "total": f"{price:.2f}",
        })
    else:
        refund_fee = round(price * 0.1, 2)
        lines = [
            "中国铁路退票费报销凭证",
            f"原车票 {orig} → {dest} {train_no} {y}年{m}月{d}日 09:20开",
            f"原票价￥{price:.2f} 退票费￥{refund_fee:.2f}",
            f"乘车人 {passenger_disp}",
            f"退票日期 {date_std}",
            "12306.cn 仅供报销使用",
        ]
        gt = pad12({
            "ticket_type": "火车票",
            "invoice_number": None,
            "date": date_std,
            "buyer_name": passenger_disp,
            "seller_name": f"中国铁路({train_no})",
            "origin": orig,
            "destination": dest,
            "total": f"{refund_fee:.2f}",
        })
    txt = "\n".join(lines)
    return {"ocr_text": txt, "json": gt}

def make_ride_app_screenshot(idx, is_test=False):
    d_pool = TE_DISTRICTS if is_test else TR_DISTRICTS
    p_pool = TE_POIS if is_test else TR_POIS
    plat = random.choice(["享道出行", "如祺出行", "首汽约车"] if is_test else ["滴滴出行", "高德打车", "曹操出行", "T3出行"])
    d1, d2 = random.sample(d_pool, 2)
    p1, p2 = random.sample(p_pool, 2)
    orig, dest = f"{d1}{p1}", f"{d2}{p2}"
    y, m, d = random.randint(2023, 2026), random.randint(1, 12), random.randint(1, 28)
    date_std = f"{y}-{m:02d}-{d:02d}"
    orig_price = round(random.uniform(20.0, 160.0), 2)
    disc = round(random.choice([0.0, 3.0, 5.0, 8.0, 10.0]), 2)
    paid = round(max(10.0, orig_price - disc), 2)

    lines = [
        f"{random.randint(8,22):02d}:{random.randint(10,59):02d} 5G {random.randint(25,98)}% {plat}",
        "← 行程详情",
        f"{date_std} {random.randint(7,22):02d}:{random.randint(10,59):02d} 快车",
        f"上车点：{orig}",
        f"下车点：{dest}",
        f"原价：{orig_price:.2f}元",
        f"优惠：-{disc:.2f}元",
        f"实付：{paid:.2f}元",
        "行程结束，感谢使用",
    ]
    gt = pad12({
        "ticket_type": "网约车行程单",
        "date": date_std,
        "seller_name": plat,
        "origin": orig,
        "destination": dest,
        "total": f"{paid:.2f}",
    })
    return {"ocr_text": "\n".join(lines), "json": gt}

# Build v4 training set (~2500 targeted + replay samples)
v4_tr = []
for i in range(700):
    v4_tr.append(make_passenger_shudian_vat(i, is_test=False))
for i in range(500):
    v4_tr.append(make_12306_app_train(i, is_test=False))
for i in range(400):
    v4_tr.append(make_ride_app_screenshot(i, is_test=False))

# Replay 900 samples from v3_5type_train to prevent any catastrophic forgetting!
v3_tr = json.load(open("/root/autodl-tmp/vat_exp_v3_boost/data/v3_5type_train.json"))
v4_tr.extend(random.sample(v3_tr, 900))
random.shuffle(v4_tr)

# Build v4 Hard Targeted Test Set (90 samples, 100% disjoint entities, unified schema!)
v4_te = []
for i in range(30):
    v4_te.append(make_passenger_shudian_vat(50000 + i, is_test=True))
for i in range(30):
    v4_te.append(make_12306_app_train(50000 + i, is_test=True))
for i in range(30):
    v4_te.append(make_ride_app_screenshot(50000 + i, is_test=True))

with open(os.path.join(OUT_DIR, "v4_train.json"), "w", encoding="utf-8") as f:
    json.dump(v4_tr, f, ensure_ascii=False)
with open(os.path.join(OUT_DIR, "v4_hard_targeted_test_90.json"), "w", encoding="utf-8") as f:
    json.dump(v4_te, f, ensure_ascii=False, indent=2)

print(f"Built v4_train={len(v4_tr)} | v4_hard_targeted_test={len(v4_te)}", flush=True)
