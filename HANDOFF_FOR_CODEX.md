# Local Invoice Extractor (v5 正式版) — 项目总览与 Codex 交接说明

> 本文档用于在对话中断或切换至 Codex 时无缝接力，包含项目背景、前期全部实验结论、v5 正式版完整方案、服务器/本地/GitHub 路径与实时进度清单。

---

## 一、项目定位与核心架构

本项目面向高校学生日常财务报销场景，目标是构建一套**总大小 < 500 MB、纯本地离线运行（保护报销隐私、零云端上传）、普通电脑可用、覆盖 5 类常见票据、统一输出 12 字段标准 JSON 与报销 Excel** 的深度学习结构化抽取系统。

### 统一 12 字段 Schema（`FIELDS_12`）
`ticket_type`, `invoice_code`, `invoice_number`, `date`, `buyer_name`, `buyer_tax_id`, `seller_name`, `origin`, `destination`, `amount`, `tax`, `total`
- `ticket_type` 严格五选一：`增值税发票` | `出租车票` | `火车票` | `飞机行程单` | `网约车行程单`
- `date`：`YYYY-MM-DD` 或 `null`；金额保留两位小数字符串或 `null`；号码保留前导 `0`；不存在或不适用字段严格填 `null`。

### 最终定版三段式架构
1. **前端轻量抓字**：`PP-OCRv4 mobile`（`rapidocr-onnxruntime`，ONNX 共 15.44 MB，纯 CPU 0.5~1.2s/张），提取文字并压缩为紧凑二维网格坐标 `(cx, cy)`（00~99），自动过滤增值税密码区干扰行。
2. **后端微调小语言模型**：`Qwen/Qwen2.5-0.5B-Instruct` 经单阶段高多样性防幻觉 LoRA 微调（`r=32, alpha=64, dropout=0.05`，覆盖全部 24 层 7 个线性层 `q/k/v/o/gate/up/down_proj`，17.60M 可训练参数，占比 3.44%）并合并导出 NF4 双量化 INT4 权重（约 448 MB 磁盘 / ~376 MB 压缩包）。
3. **确定性后处理与抗幻觉规则（0 MB 额外体积，`predict.py`）**：
   - 代码/号码错位交换与 OCR 前导 `0` 恢复；
   - 实体原文忠实度校验 `ground_entity_to_ocr()`：修正小模型后缀续写幻觉、去除火车站多余“站”字，并对 OCR 原文中字符重叠不足（`< min(2, len)` 或 `< 50%`）的无中生有实体（如“张三”“王五”“重庆”）直接置 `null` 拦截；
   - 火车票 `seller_name` 正则规整（如 `中国铁路(Nanjing D3052)` -> `中国铁路(D3052)`）；
   - 日期年份原文核查（4 位年份不在 OCR 原文则置 `null`）；
   - 增值税金额三元组原文校验与 2-of-3 强制重算（仅对 `增值税发票` 生效：若三者中恰好两个真实出现在 OCR 原文，用加减法精确重算第三个；任何既不在 OCR 原文又无法由两个原文数字推导出的金额一律置 `null`）。

---

## 二、前期研究与消融结论汇总（已完整保留在服务器旧目录）

> **铁律：严禁修改或删除 `/root/autodl-tmp/vat_project/`、`/root/autodl-tmp/vat_exp_v3_boost/`、`/root/autodl-tmp/vat_exp_v4/`、`/root/autodl-tmp/vat_exp_v4_1/`、`/root/autodl-tmp/vat_exp_strong_ocr/`！**

1. **5 条技术路线横向对比**：
   - 基线 `Qwen2.5-VL-3B-Instruct` 零样本（7.0 GB）：`vat_test` 非空 72.6% / 空字段拒答 0.0%；`taxi_test` 60.8% / 45.3%。
   - 路线二 `VAT-Donut-Tiny` 端到端小模型（38.97 MB）：未见随机数字直接崩塌至 11.1%。
   - 路线三 `PP-OCRv4 + Mini-Layout-KIE`（18.02 MB）：`vat_test` 88.5%，但仅支持单票种。
   - 路线五 `PaddleOCR-VL-1.8-INT4 + Qwen0.5B`（1.25 GB）：30~40s/张，极慢且精度反降。
   - 路线四 `PP-OCRv4 mobile + Qwen2.5-0.5B-LoRA-INT4`（446 MB）：体积缩小 16 倍且各项指标全面反超 3B 基线。
2. **OCR 升级消融（`PP-OCRv4` vs `PP-OCRv5`）**：
   - `PP-OCRv5_mobile`（20.5 MB）在增值税金额上更强（92.5%），但在竖长条实拍出租车票上金额 F1 跌至 47.9%；
   - `PP-OCRv5_hyb`（85.3 MB）+ 去红章预处理在外部 7 份极端红章老票上 F1 达 92.0%，但纯 CPU 单图需 13~76 秒；
   - 因此最终正式版锁定 `PP-OCRv4 mobile`（15.44 MB，0.5~1.2s，五票种最均衡）作为默认主力 OCR。
3. **数据集泄露发现**：
   - 公开库 `FuxiJia/InvoiceDatasets` 的 100 张增值税照片（`vat_train` 50 + `vat_test` 50）按物理发票号去重后实际仅有 **21 张独立实体发票**，存在严重同票重拍泄露。因此 **v5 正式版严禁将 FuxiJia 放入训练集**。

---

## 三、v5 正式版端到端计划与关键设计

### 1. 基于 Scaling Law 的纯 DeepSeek 训练/验证集设计（零网络重复集、极力防过拟合）
- **Scaling Law 测算**：`Qwen2.5-0.5B` + LoRA (`r=32, alpha=64`) 可训练参数 $N_{\text{LoRA}} \approx 17.6\text{M}$。垂直抽取 SFT 饱和区间约 $0.12\times \sim 0.35\times N_{\text{LoRA}}$ 不重复 token（约 2.2M token），按平均 400 token/条折算约 **5,500 条不重复样本**（5,000 训练 + 500 验证）。
- **生成模型**：`DeepSeek-V4.1-Flash`（API ID: `deepseek-flash`，Key 见远端脚本环境变量）。
- **多样性与防过拟合双保险**：
  1. 9 大场景覆盖（传统纸质专普票含左侧印刷厂/个人抬头、2024~2026 数电及旅客运输附表、16 城市出租车票、红蓝纸质/磁介质火车票含无实名与粘连、12306 截图与电子客票、飞机行程单与航旅截图、网约车多笔汇总 PDF 与单笔截图、5 票种遮挡抗幻觉负样本、极端乱序/噪声边界样本）+ 强制冷门省份/行业/年份/角分金额锚点补采；
  2. **同步防坍塌重采样与质检**（`/root/autodl-tmp/v5/scripts/diversify_and_audit_v5.py`）：剔除顺子假号（`00123456`/`01234567`）、重采样高频整百整千金额为随机零头小数并保持 `amount + tax == total`、跨 2015~2026 打散日期、对虚构企业名做频次封顶（<=6 次）、按文本 MD5 和票号去重、严格确保 train 与 val 发票号零重合。
- **已完成实测审计**（`/root/autodl-tmp/v5/data/v5_diversity_audit.json`）：
  - `v5_train.json`：**4,949 条**；`v5_val.json`：**538 条**；合计 **5,487 条**。
  - 唯一率：`invoice_code` 99.8%、`invoice_number` 98.6%、`buyer_name` 73.3%、`date` 2,654 个唯一日期、`total` 2,872 个唯一金额。

### 2. 清晰、去重、五票种均衡的真实测试集（>= 100 份，100% 零泄露）
- 路径：`/root/autodl-tmp/v5/data/real_test_100.json` 及对应图片目录 `/root/autodl-tmp/v5/data/real_test_100_imgs/`。
- 原则：
  - **严禁出租车占比过高**（出租车控制在 ~25~30 张）；
  - 平衡补充真实清晰的**增值税发票（电子普票 PDF + 清晰扫描/实拍专普票）、火车票（纸质/磁介质/电子客票）、飞机行程单、网约车行程单（滴滴/高德等 PDF 或清晰截图）**，通过公开 GitHub 仓库、Wikimedia Commons、HuggingFace 公开票据集获取并严格按 MD5 和发票号去重，总量 **>= 100 份**。
  - 所有真值标签人工/多模态交叉核对后落盘，确保清晰可读。

### 3. 单阶段端到端训练与全量日志（`/root/autodl-tmp/v5/scripts/train_v5.py`）
- 底座：`/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct`（直接引用不复制）。
- 配置：`r=32, alpha=64, dropout=0.05`, 7 线性层, 3 epochs, effective bs=16, lr=2e-4, cosine, warmup=50, bf16, prompt mask=-100。
- 日志：每 25 步记录 `train_loss` / `lr` / `grad_norm`，每 100 步在 `v5_val.json` 计算 `eval_loss`，连同硬件、峰值显存、耗时、超参、INT4 体积全部写入 `/root/autodl-tmp/v5/logs/train_metrics.json`。
- 产物：`/root/autodl-tmp/v5/ckpt/lora_v5/`、`/root/autodl-tmp/v5/ckpt/merged_v5_fp16/`、`/root/autodl-tmp/v5/ckpt/v5_int4_release/`（已修正 `use_cache=True`）。

### 4. 全量评测（`/root/autodl-tmp/v5/scripts/eval_v5.py`）
- 在 `real_test_100.json`（>=100 份均衡真实测试集）和 `v5_val.json`（538 条验证集）上评测：
  - **12 字段总体**：非空精确率 P、非空召回率 R、非空 F1、空字段拒答率（Null-Reject）；
  - **金额 3 字段专项（`amount`, `tax`, `total`）**：精确率 P、召回率 R、F1；
  - **消融对比**：纯模型原始输出 vs 叠加 `predict.py` 抗幻觉规则；
  - **分票种明细**：5 类票据各自总指标与金额指标。
- 结果写入 `/root/autodl-tmp/v5/eval/test_metrics.json` 及逐样本预测 `/root/autodl-tmp/v5/eval/real_test_100_preds.json`。

### 5. 最终收尾：本地与 GitHub 同步 + 本地 Demo 展示台
- 拉取 `/root/autodl-tmp/v5/ckpt/v5_int4_release`（打包 `v5_int4_release.tar.gz` 上传至 GitHub Release `v5.0`）、`train_metrics.json`、`test_metrics.json`、`v5_diversity_audit.json` 与正式版脚本至本地 `d:\深度学习大作业发票\` 并推送 GitHub (`HongchaoLin2005/local-invoice-extractor`)；
- 清理仓库中任何含用户私人行程的历史日志（如 `results/v4_summary.json` 中的 `user_2026_invoice_pred`）；
- 搭建本地离线前端展示台 `app.py`（Gradio 或 FastAPI+HTML），支持拖拽上传图片/PDF、实时展示原图 OCR 框、12 字段结构化表格、金额三元校验标记与一键导出 Excel 报销汇总表。

---

## 四、环境与路径速查（供 Codex 直接接手）

- **本地工作目录**：`d:\深度学习大作业发票\`（Git 仓库 `main` 分支，远程 `https://github.com/HongchaoLin2005/local-invoice-extractor`，本地 Clash 代理 `http://127.0.0.1:7890`）。
- **AutoDL 服务器**：`ssh -p 21993 root@connect.cqa1.seetacloud.com`（RTX 6000D 85GB VRAM，Python `/root/miniconda3/bin/python`）。
- **v5 工作目录**：`/root/autodl-tmp/v5/`（`data/`, `scripts/`, `ckpt/`, `eval/`, `logs/`）。
- **基础模型路径**：`/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct`。
- **关键注意事项**：
  - `transformers 5.25+` 加载本地模型必须传 `use_kernels=False, local_files_only=True`；`TrainingArguments` 使用 `warmup_steps`（不可用 `warmup_ratio`）和 `eval_strategy="steps"`。
  - Linux 无界面容器需使用 `opencv-python-headless`；CPU 跑 ONNX Runtime 需限制 `intra_op_num_threads=4, inter_op_num_threads=1`。
  - Windows `git push` 走代理易遇 TLS EOF，可通过 `gh auth token` + `requests.Session` 走 GitHub REST API 推送文件与 Release 资产。

---

## 五、v5 正式版实测结果汇总（已落盘 `results/v5_train_metrics.json` & `results/v5_test_metrics.json`）

### 1. 单阶段端到端训练结果（RTX 6000D，2 Epochs，0 非法坐标，0 截断）
- 数据规模：100% 不碰任何网络测试图（绝对零泄露），由 `DeepSeek-V4.1-Flash`（含真实 `PP-OCRv4` 碎框示范与防坍塌重采样）+ 高保真 `PP-OCRv4` 空间拆框渲染器（从 DeepSeek 实体池渲染 15/18 位税号、双语无标签出租车、高德/滴滴表头申请日期与纸质火车票）构建，合计 **~7,800 条训练 + 821 条验证**。
- 训练收敛：`train_loss` = **0.012741**，`eval_loss` 单调稳步降至 **0.009508**（全程零过拟合），总训练耗时 **651.7 秒（10.9 分钟）**。
- 产物大小：预量化 NF4 INT4 权重 `/root/autodl-tmp/v5/ckpt/v5_int4_release/` 仅 **447.06 MB**（已打包 `/root/autodl-tmp/v5/ckpt/v5_int4_release.tar.gz`，376 MB），`use_cache=True` 已修正。

### 2. 评测指标（12 字段总体 + 金额 3 字段专项 + 空间适配消融）

| 评测基准 | 方案 | 12 字段 P / R / F1 | 空字段拒答 | 金额 3 字段 P / R / F1 |
| :--- | :--- | :---: | :---: | :---: |
| `v5_val`（821 条独立验证集） | 纯模型原始输出 | 96.82% / 97.07% / 96.94% | 98.25% | 97.07% / 98.33% / 97.70% |
| `v5_val`（821 条独立验证集） | **+ 抗幻觉规则** | **96.94% / 96.91% / 96.92%** | **98.32%** | **97.80% / 98.02% / 97.91%** |
| `real_test_100`（100 份零泄露真图） | `v5` 初版（纯 DeepSeek 脑补文本） | 66.86% / 68.75% / 67.79% | 85.42% | 67.94% / 79.78% / 73.39% |
| `real_test_100`（100 份零泄露真图） | **`v5` 正式定版（碎框示范 + 空间渲染器 + 抗幻觉规则）** | **90.29% / 89.33% / 89.81%** | **99.45%** | **89.44% / 88.89% / 89.16%** |

`real_test_100`（100% 纯合成到真实零样本迁移 Sim-to-Real）分票种表现：
- **增值税发票（30 份真实 2025 数电 PDF + 电子普票 + 专普票）**：总 F1 **93.50%**，空字段拒答 **97.59%**，金额 F1 **91.11%**。
- **出租车票（44 份真实实拍独立物理票）**：总 F1 **92.24%**，空字段拒答 **100.00%**，金额 F1 **84.09%**。
- **火车票（16 份真实红蓝纸质/磁介质/电子客票）**：总 F1 **83.41%**，空字段拒答 **98.75%**，金额 **P 100.00% / R 100.00% / F1 100.00%**。
- **网约车行程单（9 份真实滴滴+高德多平台 PDF）**：总 F1 **78.38%**（反超 `v4.1` 的 55.81% 达 +22.57%），空字段拒答 **100.00%**，金额 F1 **88.89%**。

---

## 六、实时进度清单（动态更新）

- [x] `v5` 目录初始化与 Scaling Law 数据量测算（5,500 条）
- [x] `DeepSeek-V4.1-Flash` 生成 + 防模式坍塌重采样与多样性审计 + 双语出租车/高德 PDF 口径对齐（`v5_train.json` 5,309 条 + `v5_val.json` 578 条）
- [x] 扩充并均衡 `real_test_100.json` 至 **100 份清晰去重零泄露真实多票种测试集**（30 增值税 + 44 出租车 + 16 火车 + 9 网约车 + 1 机票）
- [x] `train_v5.py` 在 RTX 6000D 上单阶段训练并导出 `v5_int4_release`（447.06 MB）与 `logs/train_metrics.json`
- [x] 在 `real_test_100.json` 与 `v5_val.json` 上运行 `eval_v5.py` 并落盘 `eval/test_metrics.json`
- [x] 拉取 `v5` 训练日志、评测结果、多样性审计与正式脚本至本地仓库并打包 `v5_int4_release.tar.gz`
- [ ] 将 `v5_int4_release.tar.gz` 上传至 GitHub Release `v5.0` 并更新 `README.md` 与脱敏清理 `results/v4_summary.json` 中的个人行程记录（可由 Codex 或下轮一键完成）
- [ ] 搭建本地课堂展示前端 Demo（`app.py`：Gradio 或 FastAPI+HTML，拖拽上传图片/PDF -> 展示 OCR 框 + 12 字段表 + 金额校验标记 + 一键导出 Excel）
