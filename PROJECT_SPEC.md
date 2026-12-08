# 地层记录抽取产品规格

从钻孔记录叙述中抽取地层物质及深度短语。用户提供带字符范围的标注，训练稀疏序列模型，随后可离线复推和评估实体跨度。

**领域** AI/ML · NLP

地质记录员从钻孔叙述中提取层位和物质短语。保留原文坐标→感知机序列标注→BIO 约束解码→跨度评估。

## 生产工作流

### 序列训练及预测

`python3 -m examples.demo predict`

- 流程为 加载字符标注 → 训练 BIO 模型 → 解码原文范围 → 核查跨度粒度。
- 成功时输出抽取实体的类别、范围和原词内容。
- 边界或失败表现为边界未对齐或标注重叠时引发 ValueError。

### 模型序列化后复推

`python3 -m examples.demo roundtrip`

- 流程为 训练稀疏模型 → 编码权重 → 载入核验 → 复推比较。
- 成功时持久化后复推输出相同跨度。
- 边界或失败表现为加载未知模型版本或非法标签图时引发 ValueError。

### 分块交付与原子换模

`python3 -m examples.demo stream`

- 流程为 训练新旧模型 → 以整批/逐字节/切断 UTF-8 字符、字符串转义和指数的突发块交付同一 JSON → 增量扫描并核验标签图与全部权重 → 完整通过后原子启用新模型。
- 成功时所有分块方式的标签、有限权重与同一批岩芯叙述的类别、范围、原文完全一致；字段顺序交换仍可加载。
- 重复权重、非法转移、额外尾随内容、不完整字符和未闭合文档均拒收，错误类别与首个绝对字节位置不受分块影响；缓冲上限约束临时保留字节，超长单项报超限错误；流未结束或加载失败时旧记录仍由原模型复推。

### 跨度级误差评估

`python3 -m examples.demo report`

- 流程为 识别验证记录 → 确定准确配对 → 解释边界差异 → 汇总指标。
- 成功时输出严格跨度精确率、召回率及错误记录。
- 边界或失败表现为重复评估编号引发 ValueError。

### 钻孔岩芯录入对账

`python3 -m examples.demo ledger`

- 工作流依次执行在同井内选择现行记录修订 → 依据审核状态选择人工标注或模型抽取 → 扫描深度端点并保留缺段、冲突和复核证据。
- 给出完整深度分段及可以回指原文的岩性来源。
- 同井同记录版本重复或现行范围越界时拒绝，未知材料进入待复核。

## 职责与接口

| 模块 | 职责 |
|---|---|
| `siltspan_extractor/tokenization.py` | 切分地质记录词项并保留 Unicode 字符范围 |
| `siltspan_extractor/span.py` | 验证带类别的半开原文实体跨度 |
| `siltspan_extractor/records.py` | 绑定钻孔记录身份、正文与独立标注集合 |
| `siltspan_extractor/alignment.py` | 按首尾字符查找标注对应的记录词项位置 |
| `siltspan_extractor/bio.py` | 将对齐的单层实体编码为 BIO 序列 |
| `siltspan_extractor/label_vocab.py` | 由训练跨度生成支持的标记字典 |
| `siltspan_extractor/transitions.py` | 执行 BIO 初始化和连续实体的合法性约束 |
| `siltspan_extractor/orthography.py` | 提取词形与压缩后的字符类型模式 |
| `siltspan_extractor/affixes.py` | 提取短词在不同长度下的头尾特征 |
| `siltspan_extractor/lexicon.py` | 提供含地质语义族的词项先验 |
| `siltspan_extractor/context.py` | 在文档内提取带相对方向的邻词特征 |
| `siltspan_extractor/feature_map.py` | 组合词形、邻接、形态和术语语义的特征向量 |
| `siltspan_extractor/sequences.py` | 构造标注与向量逐位置对应的训练序列 |
| `siltspan_extractor/emissions.py` | 求每个位置和标签的稀疏线性发射分值 |
| `siltspan_extractor/viterbi.py` | 在合法标记转移图上计算确定性的最优完整路径 |
| `siltspan_extractor/averaging.py` | 惰性累加结构化训练期间的权重总量 |
| `siltspan_extractor/emission_update.py` | 在路径分歧位置更新发射特征的结构感知机权重 |
| `siltspan_extractor/edge_update.py` | 更新首尾和内部相邻标记的训练计数差 |
| `siltspan_extractor/model.py` | 封装已训练标签、发射权重和相邻标记权重 |
| `siltspan_extractor/trainer.py` | 在可复现样本随机顺序上训练平均结构化感知机 |
| `siltspan_extractor/decoding_spans.py` | 把 BIO 标记连续段还原为原始字符坐标 |
| `siltspan_extractor/inference.py` | 将预测标记和值映射为可直接核对的原文抽取 |
| `siltspan_extractor/weight_format.py` | 转换稀疏权重与带键的可验证数据行 |
| `siltspan_extractor/model_errors.py` | 模型拒收错误：稳定错误类别与首次出错的绝对字节位置 |
| `siltspan_extractor/model_stream.py` | 逐字节增量解析分块到达的 JSON 模型，限定临时缓冲，校验标签图与权重，并原子启用新模型、保留旧模型兜底 |
| `siltspan_extractor/model_io.py` | 读取和写出具有严格标签图的 JSON 推断参数；`loads` 与流式加载共用位置感知校验内核 |
| `siltspan_extractor/overlap.py` | 测量抽取范围和真实范围的字符交集 |
| `siltspan_extractor/diagnostics.py` | 识别错类、边界偏差、漏检和多检 |
| `siltspan_extractor/metrics.py` | 提供精确跨度计数对应的 P、R 和 F1 |
| `siltspan_extractor/evaluation.py` | 按文档身份在准确实体匹配后汇总质量及具体错误 |
| `siltspan_extractor/suffix_groups.py` | 为诊断记录按词项首尾位置检查标注粒度 |
| `siltspan_extractor/inspection.py` | 为抽取记录提供按词项粒度统计的来源核查 |
| `siltspan_extractor/core_ledger.py` | 结合现行岩芯记录、地质代码和抽取证据切分实测深度区间 |

用户可通过 `__init__.py` 导出的入口直接组合上述模块。示例数据及调用方式位于 `examples/demo.py`。验证覆盖离线示例的计算结果、边界和拒绝行为。自动化测试套件延后维护。
