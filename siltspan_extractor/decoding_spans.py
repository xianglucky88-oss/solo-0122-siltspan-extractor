"""把 BIO 标记连续段还原为原始字符坐标。"""

from .span import Span
from .transitions import START, allowed

def decode_spans(tokens, labels):
    result = []
    previous = START
    start = None
    last = None
    for token, label in zip(tokens, labels, strict=True):
        if not allowed(previous, label):
            raise ValueError('无法还原非法 BIO 序列')
        if start is not None and not label.startswith('I-'):
            result.append(Span(start, last.end, previous[2:]))
            start = None
        if label.startswith('B-'):
            start = token.start
        previous, last = label, token
    if start is not None:
        result.append(Span(start, last.end, previous[2:]))
    return tuple(result)
