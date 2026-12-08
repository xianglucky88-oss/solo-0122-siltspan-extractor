"""为抽取记录提供按词项粒度统计的来源核查。"""

from dataclasses import asdict
from .inference import predict
from .suffix_groups import boundary_groups
from .tokenization import tokenize

def inspect(model, record):
    extractions = predict(model, record.text)
    groups = boundary_groups(tokenize(record.text), extractions)
    return {'key': record.key, 'groups': {name: [asdict(row) for row in rows] for name, rows in groups.items()}}
