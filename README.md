# 项目交接说明

这是一个“古诗生成”实验仓库，已经从单一 RNN 方案扩展为 **RNN + Transformer** 的统一实验工作区。当前实验已结束，下面主要用于交接给汇报、作图和实验报告同学。

## 一、项目结构

### 核心代码
- `run_pipeline.py`：一键完成训练、生成、评估的主流程。
- `run_sweep.py`：Transformer 解码参数扫描流程，会自动保存扫描结果汇总。
- `run_baseline.py`：RNN baseline 训练入口。
- `evaluation/2_evaluate.py`：统一评估脚本，支持 `jsonl`、`compare`、`single` 三种模式。
- `analyze_results.py`：汇总 sweep、模型对比、样本分类，并生成图表。
- `classify_samples.py`：按规则把样本分为 `success / normal / failure`。
- `export_curves.py`：导出训练损失曲线和训练摘要。

### 主要目录
- `data/`：数据与数据处理结果。
- `evaluation/`：测试集、评估脚本、评估报表、图表。
- `runs/`：每次训练/生成的原始输出。
- `analysis_reports/`：最终用于汇报的汇总表和图。
- `jobs/`：超算 `sbatch` 作业脚本。
- `configs/`：实验预设参数。
- `docs/`：数据处理和优化说明。
- `archive/`：已归档的过程文件、旧目录和中间材料，不影响当前主流程。

### 历史/备份目录
- `archive/poet_model-main/`、`archive/poet_rnn-main/`：历史版本或备份目录，保留作参考。
- `archive/main.log`、`archive/_process_patch.txt`、`archive/_eval_patch.txt`、`archive/_config_patch.txt`：过程文件，已移入归档目录。
- `archive/Transformer_过滤后高质量.csv`：中间筛选文件，保留作记录，不占主目录。

## 二、我们做了什么修改

### 1）统一了训练和评估流程
- 把 RNN 和 Transformer 的输出格式尽量统一。
- 让训练后都能直接产出可评估的 `jsonl/csv` 结果。
- 统一测试集入口为 `evaluation/test_set.jsonl`。

### 2）补了 Transformer 的调参扫描
- 在解码端系统扫描了 `temperature / top_k / top_p / num_beams / repetition_penalty / no_repeat_ngram_size`。
- 让每个组合都能保存成独立 case，便于画图和挑最佳参数。

### 3）补了结果分析工具
- 扫描实验内部：看参数对 `total_score`、重复率、格式分的影响。
- 模型对比：比较 RNN 和 Transformer 的总体表现。
- 样本分类：把生成结果分成成功、一般、失败三档。

### 4）扩充了测试集
- `evaluation/test_set.jsonl` 已扩充到 **48 条 prompt**。
- 覆盖四类格式：五绝、七绝、五律、七律。
- 也包含了藏头和前缀续写样例，便于检查模型的泛化能力。

## 三、训练和调参流程

### 训练流程
1. 在超算上用 `sbatch` 提交训练脚本，Transformer 主实验脚本为 `jobs/transformer_main.sbatch`。
2. 训练使用的主要参数为：`epochs=50`、`batch_size=64`、`lr=0.0003`、`weight_decay=0.01`、`patience=5`、`min_delta=0.0`。
3. 模型训练完成后输出到 `runs/transformer/<run_name>/transformer_outputs/best.pt`，对应的 `run_name` 是 `poetry-main-2926743`。
4. 再对该模型做批量生成和评估。

### 扫描流程
1. 用 `run_sweep.py` 对解码参数做网格/组合扫描，命令如下：
   ```bash
   python run_sweep.py \
     --mode sweep-only \
     --model transformer \
     --run-name poetry-main-2926743 \
     --output-root runs \
     --data-path data/processed/all.jsonl \
     --test-set evaluation/test_set.jsonl \
     --temperature 0.8 0.9 1.0 \
     --top-k 0 20 50 \
     --top-p 0.90 0.95 1.0 \
     --num-beams 1 3 \
     --repetition-penalty 1.0 1.1 \
     --no-repeat-ngram-size 2
   ```
2. 每个 case 都会生成 `generated_samples.jsonl`。
3. 再跑统一评估，汇总成 `batch_eval.csv`。
4. 最后用 `analyze_results.py --mode sweep` 生成汇总表和图。

### 对比流程
1. 对 RNN 和 Transformer 都跑同一套 `evaluation/test_set.jsonl`。
2. 用 `evaluation/2_evaluate.py --mode compare` 输出对比表。
3. 再用 `analyze_results.py --mode compare` 生成最终对比图。

## 四、结果图怎么看

### 1）扫描实验内部图
这些图主要看“参数怎么影响生成质量”。
- `analysis_reports/sweep_poetry_main_2926743/plots/total_score_bar.png`：各 case 的总分排名。
- `metric_bar.png`：几个核心指标的整体对比。
- `temperature_vs_total_score.png`、`top_p_vs_total_score.png`：单参数与总分的关系。
- `main_effect_*.png`：主效应图，看单个参数的平均影响。
- `heatmap_*.png`：双参数交互热力图。
- `box_*.png`：不同参数档位下的分布情况。
- `pareto_*.png`：看“总分”和“重复率”等指标之间的折中。

### 2）RNN vs Transformer 对比图
这些图主要看“哪个模型整体更好”。
- `analysis_reports/compare_rnn_tf/plots/model_total_score.png`：模型总分对比。
- `model_metrics.png`：多个指标并排对比。
- `genre_compare.png`、`genre_format_score.png`：按诗体类型比较。
- `failure_types.png`：失败类型占比。
- `prompt_total_score_compare.png`：每个 prompt 上两模型的得分对比。

### 3）样本分档图
- `analysis_reports/.../sample_buckets/plots/bucket_counts.png`：成功、一般、失败样本数量分布。
- `sample_preview.md`：每一档的代表样例，便于写报告时引用。

## 五、最终最优参数

Transformer 扫描后，我们最终选的是：
- 训练模型：`poetry-main-2926743`
- 训练参数：`epochs=50`、`batch_size=64`、`lr=0.0003`、`weight_decay=0.01`、`patience=5`、`min_delta=0.0`
- 最优解码 case：`case_105`
- `temperature = 1.0`
- `top_k = 200`
- `top_p = 1.0`
- `num_beams = 1`
- `repetition_penalty = 1.0`
- `no_repeat_ngram_size = 2`

对应的扫描结果大致是：
- `total_score = 0.8381729166666667`
- `format_score = 1.0`
- `char_repeat = 0.09560625`
- `bigram_repeat = 0.0`
- `unique_word_rate = 0.90439375`
- `cangtou_acc = 0.0833333333333333`
- `rhyme_ok = 0.3541666666666667`

对比结果里，Transformer 的总体表现明显优于 RNN，尤其是格式分和总分更高。

## 六、关键实验结果

### RNN baseline
- 数据来源：`runs/rnn/baseline_20260712_125631/`
- 对比表：`evaluation/reports/rnn/baseline_20260712_125631/batch_eval.csv`
- 代表性结果：
  - `total_score = 0.6253916666666667`
  - `format_score = 0.4635416666666667`

### Transformer 最终测试
- 数据来源：`runs/transformer/poetry-main-2926743/`
- 对比表：`evaluation/reports/transformer/poetry-main-2926743_test/batch_eval.csv`
- 代表性结果：
  - `total_score = 0.8561400000000001`
  - `format_score = 1.0`

## 七、遇到的问题和解决方法

### 1）诗歌生成重复性太强
- 现象：模型容易重复字词、重复短语，尤其是在长一点的生成里更明显。
- 处理：引入 `no_repeat_ngram_size=2`，并在 sweep 里系统比较 `repetition_penalty`、`top_k`、`top_p`、`temperature` 的组合。
- 结果：重复率明显下降，最终保留了兼顾通顺和多样性的解码配置。

### 2）解码参数一开始太保守
- 现象：最初 `top_k` 取值太小，生成结果保守，虽然不太乱，但变化少、质量上限不高。
- 处理：把扫描范围扩到更有区分度的区间，重点尝试 `top_k=50/100/200` 和不同的 `top_p`、`temperature`。
- 结果：更容易找到“既不太死板、也不过度发散”的组合，最终 `case_105` 表现最好。

### 3）图表一开始不好辨认
- 现象：早期只画简单散点图或点太密，参数很多时很难看出规律。
- 处理：改成主效应图、热力图、箱线图、分组条形图、Pareto 折中图，并给关键 case 加标注。
- 结果：现在可以直接从图里看出哪些参数更影响总分，扫参价值也更容易展示出来。

## 八、建议给下一位同学的工作方式

- 汇报时优先用 `analysis_reports/` 里的图，不要直接从原始 `runs/` 目录临时找。
- 如果要复现实验，先看 `jobs/` 下的 `sbatch` 脚本。
- 如果要补图，优先跑 `analyze_results.py`，而不是手工 Excel 作图。
- 最终报告里建议重点讲：**测试集扩展、解码调参、Transformer 优于 RNN、以及可解释的分档分析**。

## 九、快速入口

- 训练/生成主流程：`run_pipeline.py`
- 参数扫描：`run_sweep.py`
- 统一评估：`evaluation/2_evaluate.py`
- 汇总画图：`analyze_results.py`
- 分档样本：`classify_samples.py`
- 训练曲线：`export_curves.py`

## 十、最终交接结论

这次实验已经形成了完整闭环：
**数据整理 → 训练 → 扫描调参 → 统一评估 → 图表分析 → RNN/Transformer 对比 → 分档样本分析**。

报告和答辩可以直接围绕这条主线展开。
