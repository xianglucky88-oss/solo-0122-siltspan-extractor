"""将对齐的单层实体编码为 BIO 序列。"""

def encode(size, aligned):
    tags = ['O'] * size
    for start, end, kind in aligned:
        tags[start] = 'B-' + kind
        tags[start + 1:end] = ['I-' + kind] * (end - start - 1)
    return tuple(tags)
