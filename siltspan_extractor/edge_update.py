"""更新首尾和内部相邻标记的训练计数差。"""

from collections import Counter
from .transitions import START, END

def edge_counts(labels):
    path = (START, *labels, END)
    return Counter(zip(path, path[1:]))

def update_edges(params, gold, decoded, step):
    diff = edge_counts(gold)
    diff.subtract(edge_counts(decoded))
    for pair, delta in diff.items():
        if delta:
            params.update(pair, delta, step)
