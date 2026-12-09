# 本地轻量化财务票据结构化抽取系统（v4 正式版）

一套面向高校学生报销场景、全程本地离线运行（零数据上传云端、保护报销隐私）、总大小仅 **445.8 MB**（INT4 量化）的深度学习票据信息抽取工具。

## 核心架构与亮点

- **前端轻量抓字**：`PP-OCRv4 mobile`（ONNX，仅 15.44 MB），纯 CPU 0.6~1.0 秒提取票面文字与紧凑二维网格坐标 `(cx, cy)`，自动过滤增值税密码区干扰行。
- **后端微调小语言模型**：基于 `Qwen2.5-0.5B-Instruct` 经多轮多票种防幻觉 LoRA 微调并做 INT4 量化（仅 430.4 MB、GPU 峰值显存 0.43~0.60 GB），统一输出 12 字段标准 JSON。
- **确定性规则与 OCR 原文忠实度校验**：0 MB 额外体积，自动完成代码/号码位数纠偏、前导 0 恢复、`tax + amount == total` 金额归位，以及防止小模型惯性续写的原文子串对齐校验。
- **覆盖 5 大常见报销票种**：增值税发票（含 2026 新版 20 位号码数电票及旅客运输附表）、出租车票、火车票（含 12306 App 截图与铁路电子客票）、飞机行程单、网约车行程单（滴滴/高德/曹操等）。

## 主要实测指标（v4 INT4，总计 445.8 MB）

| 评测基准 | 非空字段准确率 | F1 | 空字段拒答率 |
|---|---:|---:|---:|
| 5 票种严格实体互斥未见集（200 条，v3） | 97.4% | 97.4% | 100.0% |
| 高难专项未见集（90 条：旅客数电附表 + 12306 截图 + 网约车 App，v4） | 93.5% | 94.2% | 100.0% |
| 真实手机拍增值税发票盲测集 `vat_test`（50 张） | 92.4% | 93.0% | 95.5% |
| 真实手机拍出租车票盲测集 `taxi_test`（50 张） | 96.6% | 95.0% | 98.4% |

对比 7 GB 的 `Qwen2.5-VL-3B` 零样本基线（`vat_test` 非空 72.6%、空字段拒答 0.0%；`taxi_test` 非空 60.8%、空字段拒答 45.3%），本方案体积缩小 16 倍且各项指标全面反超。

## 队友快速上手

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/HongchaoLin2005/local-invoice-extractor.git
cd local-invoice-extractor
pip install -r requirements.txt
```

> 若在无图形界面的 Linux 服务器或容器中运行，由于 `rapidocr-onnxruntime` 会默认拉取桌面版 `opencv-python` 并触发 `libGL.so.1` 缺失报错，安装完依赖后请补执行一次无界面版覆盖：
> ```bash
> pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless
> ```

### 2. 下载 v4 正式版预量化 INT4 权重（仅 375.6 MB 压缩包 / 解压 448 MB）

从本仓库的 [v4.0 Release](https://github.com/HongchaoLin2005/local-invoice-extractor/releases/tag/v4.0) 下载 `v4_int4_release.tar.gz`，解压至项目根目录下的 `models/v4_int4_release/`（确保里面包含 `model.safetensors` 和 `config.json`）。

### 3. 一键测试自己的发票图片并导出 Excel 报销表

```bash
# 识别单张图片或 PDF
python predict.py --input path/to/your_invoice.jpg

# 批量识别整个文件夹（支持 jpg / png / pdf）并自动汇总成 Excel 表格
python predict.py --input path/to/invoices_folder --out_json output/result.json --out_excel output/报销汇总表.xlsx

# 如果队友电脑没有 NVIDIA 显卡，可强制纯 CPU 运行
python predict.py --input path/to/your_invoice.jpg --device cpu
```

## 目录说明

- `predict.py`：开箱即用的一键推理、校验与 Excel 导出主程序。
- `scripts/`：v4 合成数据生成脚本、LoRA 训练脚本与原文忠实度校验评测脚本。
- `data/`：完全脱敏的合成训练数据（`v4_train.json`）与实体互斥高难测试集（`v4_hard_targeted_test_90.json`）。
- `results/`：全部 5 套技术路线（基线、路线二、路线三、均衡档 v1~v4、高抗干扰档）的原始评测 JSON。
- `实验总对比报告.md`、`v3_5票种产品级升级报告.md`：完整实验数据与分析报告。
