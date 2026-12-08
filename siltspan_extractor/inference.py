"""将预测标记和值映射为可直接核对的原文抽取。"""

from dataclasses import dataclass
from .decoding_spans import decode_spans
from .feature_map import extract
from .tokenization import tokenize

@dataclass(frozen=True)
class Extraction:
    kind: str
    start: int
    end: int
    value: str

def predict(model, text):
    tokens = tokenize(text)
    tagged = model.predict(extract(tokens))
    return tuple(Extraction(span.kind, span.start, span.end, text[span.start:span.end])
                 for span in decode_spans(tokens, tagged))
