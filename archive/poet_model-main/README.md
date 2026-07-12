# 可控古诗生成模型

本仓库只保存模型负责人（B）的代码，不保存训练数据和训练权重。数据由
数据负责人（A）的仓库提供，训练负责人（C）下载两个仓库后，通过命令行
参数把数据路径传给模型。

## 已实现功能

- 字符级 Decoder-only 因果 Transformer；
- causal mask，训练时看不到未来字符；
- 五绝、七绝、五律、七律体裁控制；
- 关键词条件生成；
- JSONL 与原始一行一诗 TXT 输入；
- `[PLACEHOLDER]`/`□` 作为单个占位 token；
- PLACEHOLDER 可输入、目标损失忽略、生成禁止；
- `[UNK]` 作为单个 UNK token；
- Greedy、temperature、top-k、top-p；
- 开头续写和藏头诗强制解码；
- 强制句数、句长、标点和 EOP；
- best/latest 检查点、词表及配置保存。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
└── transformer_poetry/
    ├── config.py
    ├── data.py
    ├── model.py
    ├── trainer.py
    ├── generation.py
    ├── train.py
    ├── generate.py
    ├── smoke_test.py
    ├── README.md
    └── tests/sample.jsonl
```

`test_outputs/`、正式数据、训练日志和 `.pt` 权重均被 `.gitignore` 排除。

## 环境

建议 Python 3.10 或 3.11。

```bash
python -m venv .venv
```

Linux/macOS：

```bash
source .venv/bin/activate
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
```

安装依赖：

```bash
pip install -r requirements.txt
```

如果需要 GPU，请根据服务器 CUDA/驱动版本，从 PyTorch 官方渠道安装对应的
CUDA 版 PyTorch；不要直接复制本地 Windows 虚拟环境到 Linux/HPC。

## 先运行冒烟测试

在仓库根目录运行：

```bash
python -m transformer_poetry.smoke_test
```

冒烟测试会检查：

- 前向传播；
- 反向传播；
- causal mask；
- `[UNK]`/`[PLACEHOLDER]` 单 token 编码；
- 固定格式五绝生成。

## 组员C如何下载并接入数据

### 推荐目录布局

模型仓库和数据仓库放在同一个父目录下：

```text
workspace/
├── poetry-model/             # 本仓库
│   └── transformer_poetry/
└── poetry-data/              # 组员A的数据仓库
    └── data/processed/
        ├── train.jsonl
        ├── valid.jsonl
        ├── test.jsonl
        ├── data_stats.json
        └── dedup_report.json
```

下载示例：

```bash
mkdir workspace
cd workspace
git clone <模型仓库URL> poetry-model
git clone <数据仓库URL> poetry-data
cd poetry-model
```

不要求数据必须复制进模型仓库。训练入口接受任意文件路径。

### 数据字段

每行一条 JSON：

```json
{
  "id": "ccpc_train_000001",
  "source": "ccpc",
  "content": "诗句一|诗句二|诗句三|诗句四",
  "genre": "QIJUE",
  "keywords": ["明月", "故乡"],
  "split": "train",
  "quality_flag": "clean",
  "high_confidence": true
}
```

支持体裁：

```text
WUJUE、QIJUE、WULV、QILV、OTHER
```

处理后数据中的 `[UNK]` 和 `[PLACEHOLDER]` 会分别编码成一个特殊 token，
不会拆成方括号和英文字母。

## 正式训练

在 `poetry-model` 根目录运行：

```bash
python -m transformer_poetry.train \
  --train-data ../poetry-data/data/processed/train.jsonl \
  --valid-data ../poetry-data/data/processed/valid.jsonl \
  --output-dir transformer_poetry/outputs \
  --epochs 10 \
  --batch-size 64 \
  --d-model 256 \
  --nhead 8 \
  --num-layers 4 \
  --ffn-dim 1024 \
  --max-seq-len 128
```

默认训练范围：

```text
genre：WUJUE QIJUE WULV QILV
quality_flag：clean has_placeholder
high_confidence：true
```

如果先训练五绝和七绝：

```bash
python -m transformer_poetry.train \
  --train-data ../poetry-data/data/processed/train.jsonl \
  --valid-data ../poetry-data/data/processed/valid.jsonl \
  --output-dir transformer_poetry/outputs_jueju \
  --genres WUJUE QIJUE \
  --epochs 10 \
  --batch-size 64 \
  --d-model 256 \
  --nhead 8 \
  --num-layers 4 \
  --ffn-dim 1024
```

若数据仓库名称或目录不同，只需替换 `--train-data` 和 `--valid-data`。

## 训练输出

```text
transformer_poetry/outputs/
├── best.pt
├── latest.pt
├── vocab.json
├── model_config.json
├── train_config.json
└── metrics.json
```

这些文件不应提交到代码仓库。训练负责人应单独保存，并将最终权重放到实验
产物目录、网盘或 GitHub Release（注意文件大小限制）。

## 生成

```bash
python -m transformer_poetry.generate \
  --checkpoint transformer_poetry/outputs/best.pt \
  --vocab transformer_poetry/outputs/vocab.json \
  --genre QIJUE \
  --keywords 月 故乡 \
  --temperature 0.8 \
  --top-k 20
```

Greedy 基准：

```bash
python -m transformer_poetry.generate \
  --checkpoint transformer_poetry/outputs/best.pt \
  --vocab transformer_poetry/outputs/vocab.json \
  --genre WUJUE \
  --keywords 山水
```

藏头诗：

```bash
python -m transformer_poetry.generate \
  --checkpoint transformer_poetry/outputs/best.pt \
  --vocab transformer_poetry/outputs/vocab.json \
  --genre QIJUE \
  --acrostic 深度学习 \
  --temperature 0.8 \
  --top-k 20
```

批量生成统一 JSONL：

```bash
python -m transformer_poetry.batch_generate \
  --checkpoint transformer_poetry/outputs/best.pt \
  --vocab transformer_poetry/outputs/vocab.json \
  --cases transformer_poetry/tests/test_cases.json \
  --output results/generated_samples.jsonl \
  --candidates 5
```

正式测试集 loss 和 perplexity：

```bash
python -m transformer_poetry.evaluate_model \
  --checkpoint transformer_poetry/outputs/best.pt \
  --vocab transformer_poetry/outputs/vocab.json \
  --test-data ../poetry-data/data/processed/test.jsonl \
  --output results/test_metrics.json
```

## 连接评价脚本

评价脚本需要额外依赖：

```bash
pip install -r requirements-eval.txt
```

`2_evaluate.py` 的模式1现在会要求输入检查点和词表路径，并在程序启动后
只加载一次模型。设置训练集路径后，还会检查生成诗是否与训练集完全相同：

```bash
export POETRY_TRAIN_DATA=../poetry-data/data/processed/train.jsonl
python 2_evaluate.py
```

## 武大超算训练示例

作业脚本 `train_gpu.sbatch` 可写为：

```bash
#!/bin/bash
#SBATCH --job-name=poetry_transformer
#SBATCH --partition=gpu
#SBATCH --account=你的导师账号
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source ~/project/miniconda3/etc/profile.d/conda.sh
conda activate poetry

nvidia-smi

python -u -m transformer_poetry.train \
  --train-data ../poetry-data/data/processed/train.jsonl \
  --valid-data ../poetry-data/data/processed/valid.jsonl \
  --output-dir transformer_poetry/outputs \
  --genres WUJUE QIJUE \
  --epochs 10 \
  --batch-size 64 \
  --d-model 256 \
  --nhead 8 \
  --num-layers 4 \
  --ffn-dim 1024
```

将脚本保存为 UTF-8 无 BOM、LF 换行，然后：

```bash
dos2unix train_gpu.sbatch
sbatch train_gpu.sbatch
squeue -u "$USER"
```

## 正式实验前检查

1. 数据仓库的 train/valid/test 已经去重且互不泄漏；
2. `python -m transformer_poetry.smoke_test` 通过；
3. 先用几十首诗做小样本过拟合；
4. GPU作业日志显示 `device=cuda`；
5. 保存 `best.pt`、`vocab.json` 和两个配置文件；
6. 生成和评价必须记录解码参数及模型版本。
