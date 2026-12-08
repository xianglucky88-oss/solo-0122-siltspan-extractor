"""读取和写出具有严格标签图的 JSON 推断参数。

``dumps`` 保持原有版本化 JSON 格式不变；``loads`` 与分块流式读取
（:mod:`siltspan_extractor.model_stream`）共用同一个严格扫描与校验
内核，因此整批读取、逐字节读取和任意突发分块得到的标签、有限权重
与抽取结果完全一致，拒收时的错误类别和首个绝对字节位置也一致。
"""

import json
from collections.abc import Iterable as _Iterable
from .model import SequenceModel
from .weight_format import encode
from .model_stream import (
    ModelLoader,
    ModelSlot,
    StreamingModelLoader,
    WellExtractor,
    load_binary_stream,
    load_chunks,
    load_connection,
    load_model_file,
    load_model_stream,
    hot_swap,
    parse_model_bytes,
    resolve_buffer,
)
from .model_errors import ModelLoadError, BufferLimitError

__all__ = [
    'dumps', 'loads', 'load_model', 'read_model',
    'ModelLoadError', 'BufferLimitError',
    'StreamingModelLoader', 'ModelLoader',
    'load_chunks', 'load_model_stream', 'load_binary_stream',
    'load_connection', 'load_model_file', 'parse_model_bytes', 'hot_swap',
    'ModelSlot', 'WellExtractor',
]


def dumps(model):
    return json.dumps({'version': 1, 'tags': model.tags, 'emissions': encode(model.emissions),
                       'edges': encode(model.edges)}, separators=(',', ':'), allow_nan=False)


def loads(text, *, max_buffer=None, **buffer_aliases):
    """解析模型 JSON。

    支持三种交付形态：

    * 完整 ``str`` / UTF-8 ``bytes``（整批读取，默认不限制缓冲）；
    * 字节/文本块的可迭代对象（分块交付，走增量扫描，缓冲上限由
      ``max_buffer`` 或 ``buffer_limit`` 等别名关键字给定，默认 1 MiB）；
    * 二进制流/连接请使用 :func:`load_binary_stream` / :func:`load_connection`。

    失败时抛出 :class:`~siltspan_extractor.model_errors.ModelLoadError`
    （``ValueError`` 子类），其 ``category`` 与 ``offset`` 契约与
    流式分块加载完全相同。
    """
    if isinstance(text, str):
        data = text.encode('utf-8')
        return parse_model_bytes(data, max_buffer=resolve_buffer(max_buffer, **buffer_aliases)
                                 if (max_buffer is not None or buffer_aliases) else None)
    if isinstance(text, (bytes, bytearray, memoryview)):
        data = bytes(text)
        return parse_model_bytes(data, max_buffer=resolve_buffer(max_buffer, **buffer_aliases)
                                 if (max_buffer is not None or buffer_aliases) else None)
    if isinstance(text, _Iterable):
        return load_chunks(text, max_buffer=max_buffer, **buffer_aliases)
    raise ModelLoadError('type_error', 'loads 只接受 str、bytes 或块可迭代对象', None)


# 语义化别名：整批载入一份模型。
load_model = loads
read_model = loads
