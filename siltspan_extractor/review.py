"""已审核字符范围与词项位置之间的换算。

地质员通常只审核过叙述中的一段文字（例如深度和一小段岩性说明），其余文字
尚未审核。本模块把字符坐标上的已审核半开区间换算成词项级布尔掩码，使整条
叙述仍可作为模型上下文，而只有已审核位置能产生确认实体或「确认无实体」的
负例。未审核位置的空白不具有「无实体」含义。
"""

from dataclasses import dataclass

# 未审核词项在训练标签序列中的占位标记；它不是 BIO 标签，不参与任何权重更新。
UNREVIEWED = '<UNREVIEWED>'


@dataclass(frozen=True)
class ReviewMask:
    """记录每个词项是否落在已审核字符范围内。"""

    reviewed: tuple  # tuple[bool, ...]，与词项序列等长

    def __post_init__(self):
        if not self.reviewed or any(type(flag) is not bool for flag in self.reviewed):
            raise ValueError('审核掩码需要覆盖全部词项')

    @property
    def any_reviewed(self):
        return any(self.reviewed)

    @property
    def all_reviewed(self):
        return all(self.reviewed)


def normalize_ranges(reviewed_ranges, text_length):
    """校验并归并已审核字符区间，返回按起点排序且互不重叠的半开区间元组。"""
    if reviewed_ranges is None:
        return ((0, text_length),)
    ranges = tuple(reviewed_ranges)
    normalized = []
    for start, end in ranges:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= text_length:
            raise ValueError('已审核字符范围非法')
        if normalized and start < normalized[-1][1]:
            raise ValueError('已审核字符范围存在重叠')
        normalized.append((start, end))
    return tuple(normalized)


def token_mask(tokens, reviewed_ranges):
    """按字符范围标记每个词项：词项整体处于某个已审核区间内才算已审核。

    与实体边界口径保持一致——只有词项边界完全落在已审核区间内的词项才能
    成为确认标记，跨审核边界的词项保持未审核，避免把跨未知区的任意续接当
    作已确认训练标记。
    """
    reviewed = tuple(
        any(start <= token.start and token.end <= end for start, end in reviewed_ranges)
        for token in tokens
    )
    return ReviewMask(reviewed)


def span_status(span, reviewed_ranges):
    """分类实体跨度相对审核边界的位置。

    返回 ``reviewed``（完全在已审核区，可判真假）、``cross``（跨越审核边界，
    无法判真假，应单列待复核）或 ``unreviewed``（完全处于未审核区）。
    """
    inside = [start <= span.start and span.end <= end for start, end in reviewed_ranges]
    if any(inside):
        return 'reviewed'
    overlaps = [max(0, min(span.end, end) - max(span.start, start)) > 0
                for start, end in reviewed_ranges]
    return 'cross' if any(overlaps) else 'unreviewed'
