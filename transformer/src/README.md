# 字符级因果 Transformer 古诗模型

该目录独立于原 LSTM 项目，实现：

- Decoder-only 风格的因果 Transformer；
- JSONL 与原始 TXT 输入；
- 五绝、七绝、五律、七律控制 token；
- 关键词条件；
- `PLACEHOLDER` 可输入、目标损失忽略、生成禁止；
- PAD 注意力和损失掩码；
- Greedy、temperature、top-k、top-p；
- 开头续写与藏头诗强制解码；
- 批量JSONL生成和独立测试集loss/perplexity；
- 固定句数、句长和标点生成；
- best/latest 检查点。

## 数据格式

推荐 JSONL：

```json
{"id":"1","source":"CCPC","content":"白日依山尽|黄河入海流|欲穷千里目|更上一层楼","genre":"WUJUE","keywords":["登楼"],"split":"train"}
```

也可直接读取现有 `peot.txt`；代码会按句数和句长推断形式体裁，但 TXT 没有关键词和官方划分。

## 环境检查

从工作区根目录运行：

```powershell
conda activate nlp
python -m transformer_poetry.smoke_test
```

当前机器的 `nlp` 环境是 CPU 版 PyTorch。它足够做冒烟测试和小数据
调试；正式训练十万级 CCPC 数据建议使用安装了 CUDA 版 PyTorch 的环境。

## 训练 JSONL

```powershell
python -m transformer_poetry.train `
  --train-data data/processed/train.jsonl `
  --valid-data data/processed/valid.jsonl `
  --output-dir transformer_poetry/outputs `
  --epochs 10 `
  --batch-size 64
```

默认只训练 `WUJUE QIJUE WULV QILV`，只保留 `clean` 与
`has_placeholder`，并要求 `high_confidence=true`。处理后数据已经将
低频字写成 `[UNK]`，所以默认 `--min-frequency 1`，不会重复执行低频
映射。编码器会把 `[UNK]` 和 `[PLACEHOLDER]` 各自视为一个 token，
而不是按方括号和字母拆分。
每条样本最多使用4个关键词、合计24个关键词字符；超过最大序列长度
的异常样本会跳过，不会静默截断诗尾和 EOP。
如需改变范围，可使用：

```powershell
--genres WUJUE QIJUE `
--quality-flags clean has_placeholder `
--include-low-confidence
```

## 用现有 TXT 快速验证

```powershell
python -m transformer_poetry.train `
  --train-data pytorch_peot_rnn-main/pytorch_peot_rnn-main/data/peot.txt `
  --output-dir transformer_poetry/outputs_txt `
  --epochs 1 `
  --batch-size 32
```

## 生成

```powershell
python -m transformer_poetry.generate `
  --checkpoint transformer_poetry/outputs/best.pt `
  --vocab transformer_poetry/outputs/vocab.json `
  --genre QIJUE `
  --keywords 月 故乡 `
  --temperature 0.8 `
  --top-k 20
```

Greedy 基准使用默认参数（`temperature=1, top-k=0, top-p=1`）。

藏头诗增加 `--acrostic 深度学习`。批量生成使用
`python -m transformer_poetry.batch_generate`，正式测试集指标使用
`python -m transformer_poetry.evaluate_model`；完整示例见仓库根目录README。

## 重要约定

- 词表只从训练集建立；
- `□` 映射为 `<PLACEHOLDER>`；
- PAD 和 PLACEHOLDER 不计目标损失；
- 如传 `--ignore-unk-target`，UNK 也不计目标损失；
- 生成时禁止 PAD、UNK、SOP、PLACEHOLDER 和控制 token；
- CCPC 官方 test/valid 不应混入训练文件；
- 正式训练前必须先运行 smoke test 和小样本过拟合测试。
