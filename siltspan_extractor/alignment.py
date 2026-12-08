"""按首尾字符查找标注对应的记录词项位置。"""

def align(tokens, spans):
    starts = {token.start: i for i, token in enumerate(tokens)}
    ends = {token.end: i + 1 for i, token in enumerate(tokens)}
    result = []
    for span in sorted(spans):
        if span.start not in starts or span.end not in ends:
            raise ValueError(f'实体边界没有对齐词项：{span}')
        start, end = starts[span.start], ends[span.end]
        if start >= end:
            raise ValueError('实体没有覆盖词项')
        result.append((start, end, span.kind))
    return tuple(result)
