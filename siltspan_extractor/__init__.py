"""地层记录抽取领域库。"""

from .span import Span
from .records import Record
from .trainer import train
from .inference import predict
from .inspection import inspect
from .model_io import dumps, loads
from .evaluation import evaluate
from .core_ledger import CoreRun, reconcile_borehole
# 偶然命中对照为独立工作流，按需从 siltspan_extractor.chance / chance_io 导入，
# 避免 python -m siltspan_extractor.chance_io 时的包重复初始化告警。
