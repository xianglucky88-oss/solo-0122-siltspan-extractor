"""按文档身份在准确实体匹配后汇总质量及具体错误。"""

from collections import defaultdict
from dataclasses import asdict
from .diagnostics import diagnose
from .inference import predict
from .metrics import measures
from .span import Span

def evaluate(model, records):
    counts = defaultdict(lambda: [0, 0, 0])
    issues, seen = [], set()
    for record in records:
        if record.key in seen:
            raise ValueError('评估记录编号重复')
        seen.add(record.key)
        predicted = {Span(e.start, e.end, e.kind) for e in predict(model, record.text)}
        expected = set(record.spans)
        common = predicted & expected
        for column, values in enumerate((predicted, expected, common)):
            for span in values:
                counts[span.kind][column] += 1
        mismatches = diagnose(predicted - common, sorted(expected - common))
        for reason, found, gold in mismatches:
            issues.append(dict(record=record.key, reason=reason, found=asdict(found) if found else None,
                               expected=asdict(gold) if gold else None))
    totals = [sum(row[column] for row in counts.values()) for column in range(3)]
    return {'overall': measures(*totals), 'by_type': {kind: measures(*row) for kind, row in sorted(counts.items())},
            'records': len(seen), 'issues': issues}
