"""分块到达 JSON 模型的流式交付接口（门面模块）。

实现位于 :mod:`siltspan_extractor.model_stream`，错误契约位于
:mod:`siltspan_extractor.model_errors`；本模块把最常用的流式名称
集中导出，便于 ``from siltspan_extractor.streaming import ...``。

工作流::

    from siltspan_extractor import WellExtractor, train
    from siltspan_extractor.streaming import load_chunks

    extractor = WellExtractor(current_model)
    extractor.update_from_chunks(connection_chunks, max_buffer=4096)
    # 只有完整接收且通过全部标签/权重检查后，current_model 才被替换；
    # 中途断流或拒收时，extractor.predict(旧记录文本) 仍来自旧模型。
"""

from .model_errors import (
    ModelLoadError,
    BufferLimitError,
    ModelFormatError,
    ModelStreamError,
    StreamingModelError,
    ModelParseError,
    ModelValidationError,
    ChunkedModelError,
    ModelBufferError,
    ErrorCategory,
    CATEGORY_ALIASES,
)
from .model_stream import (
    StreamingModelLoader,
    ModelStreamLoader,
    StreamModelLoader,
    ModelStreamReader,
    ChunkedModelLoader,
    IncrementalModelLoader,
    ModelLoader,
    ModelReader,
    ModelUpdateSession,
    ModelSlot,
    ModelRegistry,
    ModelManager,
    ModelSwitch,
    ModelHolder,
    ActiveModelSlot,
    WellExtractor,
    FieldExtractor,
    CoreExtractor,
    BoreholeExtractor,
    Extractor,
    load_chunks,
    load_model_stream,
    stream_model_chunks,
    read_model_chunks,
    stream_load,
    load_incremental,
    load_binary_stream,
    load_connection,
    load_model_file,
    parse_model_bytes,
    resolve_buffer,
    hot_swap,
    iter_byte_chunks,
    set_active_model,
    get_active_model,
    extract,
)

__all__ = [
    'ModelLoadError', 'BufferLimitError', 'ModelFormatError', 'ModelStreamError',
    'StreamingModelError', 'ModelParseError', 'ModelValidationError',
    'ChunkedModelError', 'ModelBufferError', 'ErrorCategory', 'CATEGORY_ALIASES',
    'StreamingModelLoader', 'ModelStreamLoader', 'StreamModelLoader',
    'ModelStreamReader', 'ChunkedModelLoader', 'IncrementalModelLoader',
    'ModelLoader', 'ModelReader', 'ModelUpdateSession',
    'ModelSlot', 'ModelRegistry', 'ModelManager', 'ModelSwitch', 'ModelHolder',
    'ActiveModelSlot',
    'WellExtractor', 'FieldExtractor', 'CoreExtractor', 'BoreholeExtractor',
    'Extractor',
    'load_chunks', 'load_model_stream', 'stream_model_chunks', 'read_model_chunks',
    'stream_load', 'load_incremental', 'load_binary_stream', 'load_connection',
    'load_model_file', 'parse_model_bytes', 'resolve_buffer', 'hot_swap',
    'iter_byte_chunks', 'set_active_model', 'get_active_model', 'extract',
]
