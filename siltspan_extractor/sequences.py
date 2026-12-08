"""构造标注与向量逐位置对应的训练序列。"""

from dataclasses import dataclass
from .alignment import align
from .bio import encode
from .feature_map import extract
from .tokenization import tokenize

@dataclass(frozen=True)
class Sequence:
    key: str
    rows: tuple
    tags: tuple

def prepare(record):
    tokens = tokenize(record.text)
    if not tokens:
        raise ValueError(f'没有可用词项：{record.key}')
    return Sequence(record.key, extract(tokens),
                    encode(len(tokens), align(tokens, record.spans)))
