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
| 分块交付与原子换模 | `python3 -m examples.demo stream` | 整批/逐字节/特殊边界突发分块结果一致，旧模型在中断或失败时继续服务 |
| 跨度级误差评估 | `python3 -m examples.demo report` | 输出严格跨度精确率、召回率及错误记录 |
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

## 模型分块交付与原子换模

模型文件可能从不可回读的连接逐块到达，块会切在 UTF-8 字符、`\uXXXX` 转义或指数数字中间。`loads` 与流式读取共用同一个逐字节严格扫描/校验内核：

```python
from siltspan_extractor import (
    StreamingModelLoader, load_chunks, load_connection,
    WellExtractor, ModelLoadError,
)

# 方式一：块可迭代对象（bytes 或 str 均可）
model = load_chunks(connection_chunks, max_buffer=4096)

# 方式二：逐块喂入，最后确认完整并通过全部标签/权重检查
loader = StreamingModelLoader(max_buffer=4096)
for chunk in connection.recv_chunks():
    loader.feed(chunk)
model = loader.finish()

# 方式三：socket 类连接（提供 recv）或二进制流（提供 read）
model = load_connection(socket, max_buffer=4096)

# 原子启用：新模型完整校验通过前，旧模型继续服务
extractor = WellExtractor(old_model)
try:
    new_model = extractor.update_from_chunks(chunks, max_buffer=4096)
except ModelLoadError as exc:
    # exc.category 为稳定类别码（也可与中文类别名比较），
    # exc.offset 为首次出错的绝对字节位置，与分块方式无关
    print(exc.category, exc.offset, exc)
# 流未结束或加载失败时，extractor.predict(旧记录文本) 仍来自 old_model
```

- 整批读取、逐字节读取与任意突发分块对同一份合法模型得到相同标签、有限权重，以及同一批岩芯叙述上完全相同的类别、字符范围和原文；顶层字段顺序任意交换均可加载。
- 重复权重、非法转移、额外尾随内容、不完整/非法 UTF-8、未闭合文档以及既有标签图检查失败都会拒收；错误类别与首个绝对字节位置在所有分块策略下一致。
- `max_buffer`（别名 `buffer_limit`/`max_bytes` 等）只约束加载器临时保留的单个词项原始字节；解析出的标签与新旧模型权重不计入该上限。单个词项超过上限时抛出 `BufferLimitError`（`ModelLoadError` 子类，类别 `buffer_limit`）。
- `ModelSlot`/`WellExtractor` 只在候选模型通过全部检查后原子替换引用；可先用 `begin_update()` 开启会话逐块接收，`finish()` 成功才提交，`abort()` 或失败均保留旧模型。回归测试见 `tests/test_model_stream.py`（`python3 tests/test_model_stream.py`）。

## 钻孔岩芯录入对账

每条记录以井号、记录编号和修订号识别，深度按整毫米的半开区间处理。已审核记录采用录入员的原文标记，其余采用模型输出。输出将整个实测深度切分为已审核、暂定、待复核、岩性冲突和无记录区间，并保留每项来源的原文字符范围。

基线使用生产入口验证，自动化测试套件延后维护。
