"""地层记录抽取领域库。"""

from .span import Span
from .records import Record
from .trainer import train
from .inference import predict
from .inspection import inspect
from .model_io import (
    dumps,
    loads,
    load_model,
    read_model,
    ModelLoadError,
    BufferLimitError,
    StreamingModelLoader,
    ModelLoader,
    load_chunks,
    load_model_stream,
    load_binary_stream,
    load_connection,
    load_model_file,
    parse_model_bytes,
    hot_swap,
    ModelSlot,
    WellExtractor,
)
from .model_stream import (
    ModelUpdateSession,
    ModelRegistry,
    ModelSwitch,
    ModelManager,
    ModelHolder,
    FieldExtractor,
    CoreExtractor,
    BoreholeExtractor,
    Extractor,
    iter_byte_chunks,
    set_active_model,
    get_active_model,
    extract as active_extract,
)
from .model_errors import (
    ModelFormatError,
    ModelStreamError,
    StreamingModelError,
    ModelParseError,
    ChunkedModelError,
    ModelBufferError,
)
from .evaluation import evaluate
from .core_ledger import CoreRun, reconcile_borehole

__all__ = [
    'Span', 'Record', 'train', 'predict', 'inspect',
    'dumps', 'loads', 'load_model', 'read_model',
    'ModelLoadError', 'BufferLimitError',
    'ModelFormatError', 'ModelStreamError', 'StreamingModelError',
    'ModelParseError', 'ModelValidationError', 'ChunkedModelError', 'ModelBufferError',
    'StreamingModelLoader', 'ModelLoader', 'ModelUpdateSession',
    'load_chunks', 'load_model_stream', 'load_binary_stream', 'load_connection',
    'load_model_file', 'parse_model_bytes', 'hot_swap',
    'ModelSlot', 'ModelRegistry', 'ModelSwitch', 'ModelManager', 'ModelHolder',
    'WellExtractor', 'FieldExtractor', 'CoreExtractor', 'BoreholeExtractor', 'Extractor',
    'iter_byte_chunks', 'set_active_model', 'get_active_model', 'active_extract',
    'evaluate', 'CoreRun', 'reconcile_borehole',
]
