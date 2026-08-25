# New_DETR：源检测 + visual prompt 检索

本地流水线：

1. **photutils** 在切图 JPG 上做源检测，生成 COCO 框作为伪标签
2. **DETR**（`facebook/detr-resnet-50`）在这些标签上微调
3. **DINOv2** 给每个源裁剪提特征；画框作为 visual prompt，跨天区检索相似源

切图本身不放在本目录：DESI 默认读 `Test_det/data/`；Euclid 读仓库里 `desi_euclid_overlap/data/`。

## 目录

```
New_DETR/
  configs/
    default.yaml            # DESI
    euclid.yaml             # Euclid Q1 彩色 cutout
  src/new_detr/
    labeling/               # photutils → COCO
    detr/                   # 数据集、训练、推理、PR 评估
    prompt/                 # DINOv2 特征、投影头、检索
  scripts/
    00_prepare.py … 07_*.py # 标注 / 训练 / 检索
    download/               # 拉切图、生成 Euclid catalog
  app/                      # 画框检索页面
  data/                     # 运行产物（git 忽略）：labels / coco / crops
  outputs/                  # 权重、索引、叠图（git 忽略）
```

## 配置

所有流水线脚本都接受 `--config`：

| 配置 | 数据 | 权重 / 索引 |
|------|------|-------------|
| `configs/default.yaml`（默认） | `../data` + `desi_fields.json` | `outputs/detr/`、`outputs/index/` |
| `configs/euclid.yaml` | `desi_euclid_overlap/data/euclid_cutouts` | `outputs/detr_euclid/`、`outputs/index_euclid/` |

JPG 没有 FITS 头时，WCS 用图心 RA/Dec + `pixscale`（DESI 0.13″，Euclid 0.1″）。

## 命令

在 `New_DETR` 下：

```bash
pip install -r requirements.txt

# --- Euclid 切图（可选，数据在 desi_euclid_overlap）---
python scripts/download/download_euclid_regions.py
python scripts/download/make_euclid_catalog.py

# --- 标注 + DINOv2 索引（不训练 DETR 也能检索）---
python scripts/00_prepare.py --config configs/euclid.yaml
# DESI：省略 --config，或显式 --config configs/default.yaml

# --- DETR ---
python scripts/02_train_detr.py --config configs/euclid.yaml
python scripts/03_infer_detr.py --config configs/euclid.yaml
python scripts/07_eval_detr_pr.py --config configs/euclid.yaml

# --- 投影头 + 检索 ---
python scripts/06_finetune_dinov2_proj.py --config configs/euclid.yaml
python scripts/05_visual_prompt_search.py --config configs/euclid.yaml \
  --field euclid_rand_0000 --box 200 200 260 260

# --- 页面，默认 http://127.0.0.1:7861 ---
python app/app.py --config configs/euclid.yaml
```

有投影头 checkpoint 时检索走投影特征，否则用原始 DINOv2 CLS。页面：选天区 → 拖样例框 → 跨天区搜索。也可叠加 photutils 标签，或在有 DETR 权重后跑检测。

## 配置要点

- `labeling.nsigma`：源检测阈值
- `labeling.class_mode`：`source` 单类，或 `star_galaxy`
- `detr.val_fields`：指定验证天区；Euclid 配置为空时按 `val_ratio` 随机划分
- `dinov2.sim_threshold`：检索相似度下限
