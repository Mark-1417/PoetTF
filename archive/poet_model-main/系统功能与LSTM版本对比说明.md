# 可控古诗生成系统功能与 LSTM 版本对比说明

> 日期：2026-07-12  
> 对比对象：原始双层单向 LSTM 与当前字符级因果 Transformer。  
> 仅将代码中真实存在的能力写为“已实现”。

## 1. 系统定位

原始系统：

```text
纯文本诗歌 → 字符编号 → 双层单向LSTM → 下一个字符 → Greedy生成
```

当前系统：

```text
体裁 + 关键词 + SOP + 正文
→ 字符/控制token
→ Decoder-only因果Transformer
→ 下一个token logits
→ Greedy / Temperature / Top-k / Top-p
→ 句数、句长、标点约束
→ 普通/续写/藏头生成
→ 自动评价
```

## 2. 总体对比

| 项目 | 原始 LSTM | 当前 Transformer |
|---|---|---|
| 模型 | 双层单向LSTM | 2～4层因果Transformer |
| 未来屏蔽 | 单向循环保证 | causal mask保证 |
| 数据 | 一行一诗TXT | JSONL为主，兼容TXT |
| 划分 | 原train/test代码有错误 | 独立train/valid/test |
| 条件 | 开头 | 体裁、关键词、开头、藏头 |
| 体裁 | 不控制 | 五绝、七绝、五律、七律 |
| 占位符 | 无专门处理 | 可输入、目标忽略、输出禁止 |
| 解码 | Greedy | Greedy、温度、Top-k、Top-p |
| 格式 | 模型自行生成 | 强制句数、字数、标点、EOP |
| 批量生成 | 无 | 统一JSONL |
| 测试指标 | 旧test loss不可靠 | Test Loss、Perplexity |
| 自动评价 | 无 | 格式、重复、关键词、押韵等 |

## 3. 数据和预处理

### 3.1 LSTM版本

读取 `data/peot.txt`，每行一首诗，转换为：

```text
SOP + 字符序列 + EOP
```

再补齐或截断到125。主要问题：

- 无体裁、关键词、来源字段；
- `tang.npz`可能让新文本不生效；
- 超长诗从尾部截断，可能丢失EOP；
- `test_data`错误复制了训练集；
- UNK没有形成完整处理链路；
- 没有缺字占位符策略。

### 3.2 当前JSONL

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

已经实现：

- JSON、JSONL、TXT读取；
- UTF-8-SIG兼容；
- `content`或`poem`字段；
- 列表或字符串关键词；
- `|`句界恢复为中文逗号、句号；
- TXT无体裁时自动推断形式体裁。

### 3.3 形式体裁推断

```text
4句×5字 → WUJUE
4句×7字 → QIJUE
8句×5字 → WULV
8句×7字 → QILV
其他     → OTHER
```

标点不计字数，占位符计一个字位。该标签是形式弱标签，不是严格格律鉴定。

### 3.4 默认筛选

```text
genre = WUJUE/QIJUE/WULV/QILV
quality_flag = clean/has_placeholder
high_confidence = true
```

可用 `--genres`、`--quality-flags`、`--include-low-confidence`修改。

### 3.5 其他数据Feature

- 每条最多4个关键词；
- 关键词合计最多24字符；
- 关键词仍按汉字编码，不为每个关键词创建token；
- 超过 `max_seq_len` 的异常样本跳过，不截断诗尾；
- Batch动态补齐到当前batch最大长度；
- 可按随机种子确定性80/10/10划分TXT数据。

## 4. 词表和特殊token

LSTM版本：

```text
PAD、UNK、SOP、EOP
```

当前版本：

```text
<PAD> <UNK> <SOP> <EOP> <PLACEHOLDER>
<GENRE_WUJUE> <GENRE_QIJUE> <GENRE_WULV> <GENRE_QILV> <GENRE_OTHER>
<KW_BEGIN> <KW_SEP> <KW_END>
```

处理数据中的哨兵串会编码为单个token：

```text
[UNK]         → <UNK>
[PLACEHOLDER] → <PLACEHOLDER>
□             → <PLACEHOLDER>
```

不会拆成方括号和英文字母。

PLACEHOLDER策略：

```text
输入允许
target为PLACEHOLDER时忽略loss
生成禁止
```

UNK策略：输入允许；默认正常参与目标loss；可用 `--ignore-unk-target`忽略；生成默认禁止。

## 5. 模型架构

### 5.1 原始LSTM

```text
Embedding(vocab_size, 300)
→ 两层单向LSTM(hidden=256)
→ Linear(256, vocab_size)
```

### 5.2 当前Transformer

```text
Input IDs
→ Token Embedding
→ 可学习Position Embedding
→ Dropout
→ 多层TransformerEncoderLayer
   ├─ Multi-Head Self-Attention
   ├─ GELU Feed Forward
   ├─ Pre-Norm
   └─ causal mask + padding mask
→ 最终LayerNorm
→ Linear(d_model, vocab_size)
```

PyTorch使用 `nn.TransformerEncoder`作为自注意力层容器，但causal mask使每个位置只能看左侧，所以实际行为是Decoder-only因果语言模型，而非BERT式双向Encoder。

默认小模型：

```text
d_model=128, nhead=4, layers=2, FFN=512, dropout=0.1, max_len=128
```

正式推荐：

```text
d_model=256, nhead=8, layers=4, FFN=1024, dropout=0.1, max_len=128
```

架构细节：

- Embedding指定 `padding_idx`；
- Token Embedding乘 `sqrt(d_model)`；
- 可学习绝对位置Embedding；
- GELU激活；
- `norm_first=True`，属于Pre-Norm；
- 输出 `[batch, seq_len, vocab_size]`；
- 模型不显式Softmax；
- Linear和Embedding以标准差0.02正态初始化。

## 6. 掩码和损失

### Causal Mask

上三角布尔mask屏蔽未来位置。冒烟测试会改变未来token，并断言此前logits不变。

### Padding Mask

`input_ids == pad_id`作为注意力padding mask，真实字符不关注PAD。

### Loss Mask

按目标token过滤：

```text
PAD忽略
PLACEHOLDER忽略
UNK默认保留，可选忽略
```

这修复了LSTM按输入过滤导致部分PAD目标可能进入loss的问题。

## 7. 训练Feature

两代模型都使用错位的下一个token预测：

```text
input=sequence[:-1]
target=sequence[1:]
```

当前训练配置：

- Cross Entropy；
- AdamW；
- 默认学习率 `3e-4`；
- `weight_decay=0.01`；
- 梯度裁剪1.0；
- Python、NumPy、PyTorch CPU/CUDA随机种子；
- 每epoch训练loss；
- 验证loss；
- 默认patience=3的Early Stopping；
- 每epoch保存 `latest.pt`；
- 验证最优保存 `best.pt`。

检查点保存：

```text
model_state、optimizer_state、model_config、train_config、epoch、metrics
```

另存：

```text
vocab.json、model_config.json、train_config.json、metrics.json
```

原LSTM用Adam且配置中的weight decay未传入优化器；当前版本真正使用AdamW和weight decay。

## 8. 解码Feature

### Greedy

`temperature=1、top_k=0、top_p=1`时执行argmax，与原LSTM的 `topk(1)`等价。

### Temperature

```text
logits = logits / temperature
```

小于1更稳定，大于1更多样；代码限制最小正值避免除零。

### Top-k

保留分数最高的k个token，其余logit设为负无穷，再采样。`top_k=0`关闭。

### Top-p

按概率排序，保留累计概率达到p的最小集合，再采样。`top_p=1`关闭。

### 组合顺序

```text
Temperature → Top-k → Top-p → Softmax → multinomial采样
```

原LSTM只有Greedy，没有温度、Top-k随机采样或Top-p。

## 9. 体裁格式约束

| 体裁 | 句数 | 每句字数 |
|---|---:|---:|
| WUJUE | 4 | 5 |
| QIJUE | 4 | 7 |
| WULV | 8 | 5 |
| QILV | 8 | 7 |

生成状态机：

- 正文位置禁止标点和EOP；
- 奇数句后强制逗号；
- 偶数句后强制句号；
- 最后句号后追加EOP；
- 返回正文不显示EOP；
- 禁止PAD、UNK、SOP、PLACEHOLDER、体裁token和关键词边界token。

格式由状态机保证，不依赖模型碰巧生成正确标点。

## 10. 条件生成

### 体裁

使用独立 `<GENRE_*>` token，同时由格式状态机强制外形。

### 关键词

```text
<KW_BEGIN>关键词1<KW_SEP>关键词2<KW_END>
```

属于软条件，模型可以读取但不保证关键词出现；评价器会计算精确覆盖率。

### 开头续写

`start_text`字符被强制放在诗歌开头。输入标点被移除，再按目标体裁添加。词表外开头字会报错。

### 藏头诗

```text
QIJUE + 深度学习
→ 深□□□□□□，度□□□□□□。学□□□□□□，习□□□□□□。
```

- 绝句需要4个藏头字；
- 律诗需要8个；
- 每句首字强制指定；
- 藏头字不能是UNK/PLACEHOLDER；
- `start_text`和`acrostic`不能同时传入。

LSTM通过上一标点判断插入藏头字；当前系统依据体裁行号强制，位置更稳定。

## 11. 批量生成和Adapter

`batch_generate.py`读取JSON/JSONL测试题，模型只加载一次，可为每题生成多个候选。

输出包含：

```text
id、candidate_index、mode、genre、prompt、keywords、poem
temperature、top_k、top_p、checkpoint
```

`TransformerAdapter`负责：

- 一次加载checkpoint/vocab；
- 自动选择CPU/CUDA；
- 恢复ModelConfig；
- 映射评价器体裁；
- `normal`转keywords；
- `prefix_continue`转start_text；
- `cangtou`转acrostic。

映射：

```text
wuyan_jueju→WUJUE，qiyan_jueju→QIJUE
wuyan_lvshi→WULV，qiyan_lvshi→QILV
```

## 12. 测试集评价

`evaluate_model.py`实现：

```text
加载best.pt/vocab
→ 按训练相同规则筛选test
→ 总NLL/有效token数
→ test_loss
→ perplexity=exp(test_loss)
```

输出：

```text
test_loss、perplexity、records_loaded、records_evaluated
batches、active_tokens、device、checkpoint、genres、quality_flags
```

指数输入设上限避免溢出。原LSTM没有Perplexity且旧测试划分不可靠。

## 13. 自动评价功能

`2_evaluate.py`目前实现：

### 格式

- 五绝/七绝句数；
- 每句字数；
- 综合格式分。

律诗生成已支持，但D脚本严格格式评价目前主要覆盖绝句。

### 特殊token泄漏

检查基础token、所有体裁token、关键词边界token、`[UNK]`和`[PLACEHOLDER]`。

### 重复和丰富度

- 字符重复率；
- 二元组重复率；
- 唯一字符比例。

### 藏头

比较四句首字，输出 `cangtou_acc`。

### 关键词

```text
keyword_count、keyword_hit_count、keyword_coverage
```

为精确字符串匹配，不识别同义词。

### 训练集复制

设置 `POETRY_TRAIN_DATA`后加载训练正文，输出：

```text
train_exact_copy=1/0；未加载训练集时=-1
```

完全复制会判为不合格。

### 押韵

当前使用pypinyin和现代韵母归并，比较第二、第四句末字。这是现代拼音粗评，不是平水韵；CRRD尚未接入。

### 合格与重试

默认条件：

```text
format_score>=0.8
bigram_repeat<=0.2
token泄漏=0
藏头任务准确率=1
未完全复制训练诗
二四句现代拼音粗略押韵
```

不合格最多重生成3次。

### 输出

- 单首手动评价；
- 固定TXT批量评价；
- 统一JSONL批量评价；
- CSV；
- RNN/Transformer题目总分图；
- 全局指标图；
- “都市记忆”专项图。

普通题理论最高0.95，藏头题额外0.05，所以总分适合同题模型对比，不适合跨任务直接比较。

## 14. 工程化与测试

模块职责：

| 文件 | 功能 |
|---|---|
| `config.py` | 模型/训练配置 |
| `data.py` | 数据、体裁、词表、Dataset、collate |
| `model.py` | 因果Transformer |
| `trainer.py` | loss、优化、验证、检查点 |
| `train.py` | 训练CLI |
| `generation.py` | 采样、体裁和藏头约束 |
| `generate.py` | 单首生成CLI |
| `adapter.py` | 外部调用适配 |
| `batch_generate.py` | 批量JSONL生成 |
| `evaluate_model.py` | Test Loss/Perplexity |
| `smoke_test.py` | 回归测试 |
| `2_evaluate.py` | 规则评价、CSV和绘图 |

冒烟测试覆盖：

- 编码和动态Batch；
- 前向/反向；
- causal mask隔离；
- UNK/PLACEHOLDER单token；
- 五绝格式；
- 藏头首字完整匹配。

依赖拆分：

```text
模型：torch、numpy
评价：pandas、matplotlib、pypinyin、numpy
```

## 15. 已实现Feature清单

### 数据

- JSON/JSONL/TXT；
- UTF-8-SIG；
- 结构字段兼容；
- 句界恢复；
- 体裁推断和筛选；
- 质量/置信度筛选；
- 确定性拆分；
- 动态Padding；
- 超长跳过；
- 关键词预算；
- UNK/PLACEHOLDER解析。

### 模型训练

- Token/Position Embedding；
- 多头注意力；
- GELU FFN；
- Pre-Norm、Dropout、LayerNorm；
- causal/padding/loss mask；
- Cross Entropy；
- AdamW、weight decay、梯度裁剪；
- 随机种子；
- 训练/验证loss；
- Early Stopping；
- best/latest；
- 配置和词表保存。

### 生成

- Greedy、Temperature、Top-k、Top-p及组合；
- 四种体裁；
- 关键词、开头续写、藏头；
- 固定句数/句长/标点/EOP；
- 特殊token过滤；
- 多候选JSONL；
- Adapter单次加载。

### 评价

- Test Loss、Perplexity、有效token数；
- 格式、重复、丰富度；
- 藏头准确率；
- 关键词覆盖；
- token泄漏；
- 训练集复制；
- 现代拼音粗略押韵；
- 合格阈值与重试；
- CSV、图表、TXT/JSONL/手动评价。

## 16. 明确未实现

以下不能写为已完成：

1. CRRD平水韵及平仄生成约束；
2. 关键词强制覆盖；
3. repetition penalty/no-repeat n-gram；
4. Beam Search；
5. FP16/BF16；
6. warmup/scheduler；
7. CLI恢复训练；
8. 多GPU；
9. KV Cache；
10. 情感控制；
11. 起承转合规划；
12. PQED评价模型；
13. 用典评价；
14. D脚本完整律诗格式评价。

## 17. 总结

LSTM版本是基础字符级续写模型；当前Transformer在同样的下一个token预测任务上增加了因果自注意力、结构化数据、体裁/关键词控制、正确的UNK/PLACEHOLDER、四种解码策略、强制格式、普通/续写/藏头统一接口、批量JSONL、Test Loss/Perplexity以及自动评价。因此系统已经从“基础古诗语言模型”扩展为可训练、可控生成、可批量测试和可评价的完整实验链路。
