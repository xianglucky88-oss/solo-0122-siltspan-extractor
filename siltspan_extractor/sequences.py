"""构造标注与向量逐位置对应的训练序列。

整条叙述都会被切分并提取特征作为上下文，但标签序列中只有已审核词项持有
BIO 标记，未审核词项持有占位标记，供训练器跳过。
"""

from dataclasses import dataclass
from .alignment import align
from .bio import encode
from .feature_map import extract
from .review import token_mask
from .tokenization import tokenize


@dataclass(frozen=True)
class Sequence:
    rows: tuple
    tags: tuple
    mask: tuple = ()  # tuple[bool, ...]，空元组表示全部位置已审核

    @property
    def any_reviewed(self):
        return not self.mask or any(self.mask)


def prepare(record):
    tokens = tokenize(record.text)
    if not tokens:
        raise ValueError(f'没有可用词项：{record.key}')
    mask = token_mask(tokens, record.reviewed_ranges)
    tags = encode(len(tokens), align(tokens, record.spans), mask)
    return Sequence(extract(tokens), tags, mask.reviewed)
