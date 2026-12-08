"""更新首尾和内部相邻标记的训练计数差。

带审核掩码时，只统计两端词项都已审核的转移；跨越审核边界的转移不参与更新，
因为未审核一侧的标记没有确认含义。
"""

from collections import Counter
from .transitions import START, END


def edge_counts(labels, mask=None):
    path = (START, *labels, END)
    counts = Counter()
    for index, pair in enumerate(zip(path, path[1:])):
        if mask is None:
            counts[pair] += 1
            continue
        # 对位置 0..n-1 的词项，边界 (path[i], path[i+1]) 涉及词项 i-1 与 i；
        # START/END 边界只要求唯一相邻词项已审核。
        left_reviewed = index == 0 or mask[index - 1]
        right_reviewed = index == len(mask) or mask[index]
        if left_reviewed and right_reviewed:
            counts[pair] += 1
    return counts


def update_edges(params, gold, decoded, step, mask=None):
    diff = edge_counts(gold, mask)
    diff.subtract(edge_counts(decoded, mask))
    for pair, delta in diff.items():
        if delta:
            params.update(pair, delta, step)
