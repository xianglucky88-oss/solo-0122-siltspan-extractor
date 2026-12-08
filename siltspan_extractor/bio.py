"""将对齐的单层实体编码为 BIO 序列。

传入审核掩码时，未审核词项使用 :data:`~siltspan_extractor.review.UNREVIEWED`
占位：这些位置既没有确认实体，也不代表「确认无实体」，训练时不会产生更新。
"""

from .review import UNREVIEWED


def encode(size, aligned, mask=None):
    tags = ['O'] * size
    for start, end, kind in aligned:
        tags[start] = 'B-' + kind
        tags[start + 1:end] = ['I-' + kind] * (end - start - 1)
    if mask is not None:
        for index, reviewed in enumerate(mask.reviewed):
            if not reviewed:
                tags[index] = UNREVIEWED
    return tuple(tags)
