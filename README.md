# 地层记录抽取

从钻孔记录叙述中抽取地层物质及深度短语。用户提供带字符范围的标注，训练稀疏序列模型，随后可离线复推和评估实体跨度。

需要 Python 3.11 或更新版本。运行时只使用标准库。样例使用确定性的本地合成输入。

```bash
python3 -m compileall -q siltspan_extractor examples
```

在仓库根目录运行样例，程序将结果以 JSON 写到标准输出。

| 操作 | 命令 | 可观察结果 |
|---|---|---|
| 序列训练及预测 | `python3 -m examples.demo predict` | 输出抽取实体的类别、范围和原词内容 |
| 模型序列化后复推 | `python3 -m examples.demo roundtrip` | 持久化后复推输出相同跨度 |
| 跨度级误差评估 | `python3 -m examples.demo report` | 输出严格跨度精确率、召回率及错误记录 |
| 钻孔岩芯录入对账 | `python3 -m examples.demo ledger` | 使用现行取芯记录的模型抽取与人工标注，计算深度区间的岩性证据，提交缺段、重叠冲突和待审核段。 |
| 跨进程保存与续跑 | `python3 -m examples.demo checkpoint` | 分段中断并在新进程恢复后，权重与留验预测和不间断训练完全一致 |

## Python 调用

```python
from siltspan_extractor import Record, Span, predict, train

examples = (Record('B1', 'Depth 2 m contains red clay.', (
    Span(6, 9, 'DEPTH'), Span(19, 27, 'MATERIAL'),
)),)
model = train(examples)
print(predict(model, 'Depth 5 m contains red clay.'))
```

- 基线训练和示例以有分词边界的英文钻孔记录为主。实体为同一记录内互不重叠的半开字符范围，两端需要与词项边界对齐。类别名使用大写 ASCII 字母，可接数字和下划线。
- `train` 的随机顺序可通过 `seed` 重现。模型对 BIO 转移施加约束，预测同时返回类别、字符范围和原文片段。`dumps`、`loads` 提供版本化 JSON 复推。
- `evaluate` 按实体类别和两个端点都相同判为精确匹配。部分重叠的预测会进入诊断，按边界或类别错误列出。

## 训练进度保存与跨进程续跑

训练以逐条记录为确认边界，配额到期后可在新进程从最近一次已确认边界续跑，结果与同一配置下不间断训练逐键完全一致：

```python
from siltspan_extractor import TrainingRun

run = TrainingRun.start(examples, epochs=10, seed=71)
run.advance(5)          # 本次处理 5 条记录（批大小可在每次调用间变化）
run.save('task.ckpt')   # 原子写入可读 JSON 检查点

# 新进程：只凭同一组带稳定编号的记录与检查点恢复
run = TrainingRun.resume(examples, 'task.ckpt', epochs=10, seed=71)
model = run.finish()    # 与 train(examples, epochs=10, seed=71) 完全相同
```

- `run.progress()` / `checkpoint_progress(path)` 查询已确认的轮次、轮内位置、累计处理数、引发权重变化的记录计数和已确认样本编号顺序；该顺序始终是不间断对照顺序的前缀，每轮每个样本只出现一次。
- 进程内已处理但未保存的记录不会被确认：恢复一律以检查点边界为准并按同一随机顺序重做。
- 语料顺序、原文、标注、种子或轮次配置与已保存任务不一致时，`resume` 在继续训练前抛出 `TrainingMismatch`，原检查点保持可读且不被修改。
- 旧推断模型（`dumps` 产物，version=1）继续用于抽取；仅提供旧模型申请续训时抛出 `ProgressUnavailable`，明确报告进度不足并拒绝恢复。
- 完整验收见 `python3 tests/resume_acceptance.py`。

## 钻孔岩芯录入对账

每条记录以井号、记录编号和修订号识别，深度按整毫米的半开区间处理。已审核记录采用录入员的原文标记，其余采用模型输出。输出将整个实测深度切分为已审核、暂定、待复核、岩性冲突和无记录区间，并保留每项来源的原文字符范围。

基线使用生产入口验证，自动化测试套件延后维护。
