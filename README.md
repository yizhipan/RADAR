# RADAR: Retrieval-Augmented Domain Adaptive Report Generation

RADAR 是一个用于**纵向医学影像报告生成**的模型。给定同一病人在两个不同时间点拍摄的医学影像（previous / current），模型自动生成描述两次检查之间变化的报告。

本目录 `/data/PAN/R2GenGPT_change/RADAR_clean/` 是 RADAR 的干净开源版本，已移除所有硬编码绝对路径和实验特定参数，可直接用于复现或进一步研究。原项目中的其他文件未被修改或删除。

---

## 目录

1. [环境安装](#环境安装)
2. [数据准备](#数据准备)
3. [模型准备](#模型准备)
4. [训练](#训练)
5. [验证与测试](#验证与测试)
6. [可选：RAG 检索增强](#可选rag-检索增强)
7. [可选：Patch Correspondence 对齐损失](#可选patch-correspondence-对齐损失)
8. [项目结构](#项目结构)
9. [常见问题](#常见问题)
10. [引用](#引用)

---

## 环境安装

### 方式一：使用参考环境 `rrgg` 的精确版本（推荐复现）

我们已经从原始 `rrgg` conda 环境中导出了两份依赖文件：

- `environment.txt`：conda 格式完整环境
- `requirements-rrgg.txt`：pip 格式完整环境

#### 通过 conda 复现

```bash
cd /data/PAN/R2GenGPT_change/RADAR_clean
conda create --name radar --file environment.txt
conda activate radar
```

#### 通过 pip 复现

```bash
cd /data/PAN/R2GenGPT_change/RADAR_clean
python -m venv venv
source venv/bin/activate
pip install -r requirements-rrgg.txt
```

### 方式二：最小安装（适合自定义环境）

如果你的环境中已有 PyTorch 和 CUDA，可以直接安装最小依赖：

```bash
pip install -r requirements.txt
```

其中关键依赖为：

```text
torch>=2.0.0
transformers>=4.30.0
peft>=0.4.0
lightning==2.0.5
tensorboardX
Pillow
numpy
```

---

## 数据准备

RADAR 需要成对的纵向影像数据。请准备一个 JSON 标注文件，结构如下：

```json
{
  "train": [
    {
      "current_image_id": "img_001",
      "previous_image_id": "img_000",
      "current_image_path": "path/to/current.png",
      "previous_image_path": "path/to/previous.png",
      "reports": "Report text describing the current image."
    }
  ],
  "val": [
    {...}
  ],
  "test": [
    {...}
  ]
}
```

字段说明：

| 字段 | 说明 |
|------|------|
| `current_image_id` | 当前影像的唯一 ID |
| `previous_image_id` | 历史影像的唯一 ID |
| `current_image_path` | 当前影像的相对路径（相对于 `--base_dir`） |
| `previous_image_path` | 历史影像的相对路径（相对于 `--base_dir`） |
| `reports` | 当前影像对应的报告文本（训练目标） |

目录结构示例：

```
./data/
├── annotation.json
└── images/
    ├── patient_001/
    │   ├── current.png
    │   └── previous.png
    └── patient_002/
        ├── current.png
        └── previous.png
```

---

## 模型准备

RADAR 默认使用以下两个预训练模型：

- Vision Encoder：`microsoft/swin-base-patch4-window7-224`
- LLM：`TinyLlama/TinyLlama-1.1B-step-50K-105b`

首次运行时会自动从 HuggingFace 下载。如果你的网络无法直接访问 HuggingFace，可以：

1. 提前将模型下载到本地目录；
2. 在运行命令中将模型路径替换为本地路径，例如：

```bash
--vision_model /path/to/swin-base-patch4-window7-224 \
--llama_model /path/to/TinyLlama-1.1B-step-50K-105b
```

---

## 训练

### 最小配置（无 RAG，无 Patch Correspondence）

这是最简单的训练方式，只需要准备数据即可：

```bash
cd /data/PAN/R2GenGPT_change/RADAR_clean

python train.py \
  --vision_model microsoft/swin-base-patch4-window7-224 \
  --llama_model TinyLlama/TinyLlama-1.1B-step-50K-105b \
  --annotation ./data/annotation.json \
  --base_dir ./data/images \
  --savedmodel_path ./save/radar \
  --max_epochs 3 \
  --devices 1
```

### 启用 RAG 检索增强

如果需要使用 RAG，请先准备检索结果（见 [可选：RAG 检索增强](#可选rag-检索增强)），然后运行：

```bash
python train.py \
  --vision_model microsoft/swin-base-patch4-window7-224 \
  --llama_model TinyLlama/TinyLlama-1.1B-step-50K-105b \
  --annotation ./data/annotation.json \
  --base_dir ./data/images \
  --savedmodel_path ./save/radar_rag \
  --rag_root_dir ./data/rag_results \
  --top_k 3 \
  --rag_max_length 90 \
  --max_epochs 3 \
  --devices 1
```

### 启用 Patch Correspondence 对齐损失

如果需要使用 representation alignment loss，请先准备 patch correspondence map（见 [可选：Patch Correspondence 对齐损失](#可选patch-correspondence-对齐损失)），然后运行：

```bash
python train.py \
  --vision_model microsoft/swin-base-patch4-window7-224 \
  --llama_model TinyLlama/TinyLlama-1.1B-step-50K-105b \
  --annotation ./data/annotation.json \
  --base_dir ./data/images \
  --savedmodel_path ./save/radar_full \
  --rag_root_dir ./data/rag_results \
  --top_k 3 \
  --correspondence_map_path ./data/patch_correspondences.pt \
  --max_epochs 3 \
  --devices 1
```

### 多 GPU 训练

将 `--devices` 改为 GPU 数量即可：

```bash
python train.py \
  ... \
  --devices 4 \
  --strategy ddp
```

---

## 验证与测试

### 验证

```bash
python train.py \
  --validate \
  --ckpt_file ./save/radar/checkpoints/checkpoint_epochX_stepY_...pth \
  --annotation ./data/annotation.json \
  --base_dir ./data/images \
  --devices 1
```

### 测试

```bash
python train.py \
  --test \
  --ckpt_file ./save/radar/checkpoints/checkpoint_epochX_stepY_...pth \
  --annotation ./data/annotation.json \
  --base_dir ./data/images \
  --devices 1
```

测试结果会保存在 `./save/radar/result/test_result.json` 和 `test_refs.json` 中。

---

## 可选：RAG 检索增强

RAG 需要预先为每个样本检索相似的报告。RADAR 期望的检索结果格式如下：

目录结构：

```
./data/rag_results/
├── Train/
│   └── top3.json
├── Val/
│   └── top3.json
└── Test/
    └── top3.json
```

每个 `top{k}.json` 是一个字典，键为样本 ID（与 `annotation.json` 中的 `current_image_id+previous_image_id` 对应），值为检索到的报告字符串或报告列表：

```json
{
  "img_001+img_000": "Retrieved report text...",
  "img_002+img_001": ["Retrieved report text..."]
}
```

准备完成后，通过 `--rag_root_dir` 和 `--top_k` 启用。

---

## 可选：Patch Correspondence 对齐损失

Representation alignment loss 需要预先计算历史影像和当前影像之间的 patch 对应关系。请准备一个 `.pt` 文件，格式为：

```python
{
    "{current_image_id}+{previous_image_id}": torch.Tensor of shape [num_patches],
    ...
}
```

其中每个 tensor 表示从历史影像的每个 patch 到当前影像 patch 的一对一映射索引。

准备完成后，通过 `--correspondence_map_path` 启用。如果未提供该参数，representation alignment loss 会自动禁用，模型仍可正常训练。

---

## 项目结构

```
RADAR_clean/
├── README.md                    # 本文件
├── requirements.txt             # 最小依赖
├── requirements-rrgg.txt        # rrgg 精确 pip 环境
├── environment.txt              # rrgg 精确 conda 环境
├── .gitignore
├── train.py                     # 训练 / 验证 / 测试入口
├── configs/
│   └── config.py                # 所有超参数
├── models/
│   └── RADAR.py                 # 核心模型
├── dataset/
│   ├── data_module.py           # PyTorch Lightning DataModule
│   └── data_helper.py           # 数据集解析
├── lightning_tools/
│   ├── callbacks.py             # 训练回调
│   └── optim.py                 # 优化器工具
└── evalcap/                     # 评估指标
    ├── bleu/
    ├── rouge/
    ├── cider/
    ├── meteor/
    └── tokenizer/
```

---

## 常见问题

### 1. 运行时提示找不到 RAG 文件？

如果你不需要 RAG，请确保**没有**传入 `--rag_root_dir`。传入该参数后，RADAR 会强制要求存在 `{rag_root_dir}/{Train,Val,Test}/top{k}.json`。

### 2. 运行时提示缺少 `current_image_id` 或 `previous_image_id`？

这两个字段用于构建 correspondence map 的键。如果你不使用 correspondence map，可以不在 `annotation.json` 中提供它们；但如果你启用了 `--correspondence_map_path`，则必须提供。

### 3. `dataset/data_helper.py` 中的 `clean_report` 是否必须？

该函数针对 MIMIC-CXR 的报告格式进行了清洗。如果你使用其他数据集，可能需要修改或简化此函数。

### 4. 如何只使用 CPU？

```bash
python train.py ... --accelerator cpu --devices 1
```

---

## 引用

如果你使用了本代码，请引用原始 R2GenGPT 和 RADAR 相关工作。
