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
| 部分审核证据对照 | `python3 -m examples.demo review` | 同一段叙述在保持未知、审核为空、审核为已知岩性三种证据下的抽取差异，以及未审核区不进 P/R 分母的评估口径 |
| 钻孔岩芯录入对账 | `python3 -m examples.demo ledger` | 使用现行取芯记录的模型抽取与人工标注，计算深度区间的岩性证据，提交缺段、重叠冲突和待审核段。 |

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

## 部分审核记录

地质员常常只审核过叙述中的一段文字。`Record` 可选地携带 `reviewed_ranges`（已审核的半开字符区间元组）；缺省为空表示整条叙述都已审核，与历史记录完全兼容。

- 整条叙述仍被切分并作为模型上下文，但只有完全落在已审核区间内的词项持有 BIO 标记；未审核词项使用占位标记，既不是正例也不是负例——未审核位置的空白没有「确认无实体」含义。已审核区间内确认没有实体的文字才作为负例（`O`）参与更新。
- 已确认实体必须完整落在某个已审核区间内，否则构造 `Record` 时抛出 `ValueError`；跨审核边界、无法判真假的预测不会被当成已确认训练标记。
- 整篇都未审核的记录不参与随机洗牌和训练循环，加入它不会改变其余记录的训练顺序、步号或权重，因而原训练结果保持不变。
- `evaluate` 只在已审核区内计精确率/召回率分母：未审核区的预测登记为 `inside_unreviewed_region`，跨越审核边界的预测或确认实体登记为 `crosses_review_boundary`，统一进入返回结果的 `review_queue`，不计入 P/R 分母，也不算边界错误。整条记录都已审核时，仍按原有的严格跨度口径评分。

```python
from siltspan_extractor import Record, Span, train, evaluate

text = 'Depth 9 m contains dark shale.'
depth = Span(6, 9, 'DEPTH')          # 只审核深度这一段
record = Record('H1', text, (depth,), reviewed_ranges=((6, 9),))
model = train((record, *other_records), seed=71)
report = evaluate(model, (record,))  # 未审核区的岩性预测不进入 P/R 分母
```

## 钻孔岩芯录入对账

每条记录以井号、记录编号和修订号识别，深度按整毫米的半开区间处理。已审核记录采用录入员的原文标记，其余采用模型输出。输出将整个实测深度切分为已审核、暂定、待复核、岩性冲突和无记录区间，并保留每项来源的原文字符范围。

基线使用生产入口验证，自动化测试套件延后维护。
