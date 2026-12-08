"""按文档身份在准确实体匹配后汇总质量及具体错误。

只在已审核字符范围内评分：

* 完全位于已审核区的预测与确认实体按现有严格跨度口径（类别与两端点完全
  相同）配对，进入精确率/召回率分母。
* 已审核区内确认无实体的文字上的多余预测属于多检（``extra``），计入精确率
  分母——这是审核过的负例。
* 跨越审核边界、无法判断真假的预测或确认实体进入 ``review_queue``，既不计入
  P/R 分母，也不算作边界错误；完全处于未审核区的预测同样不进入分母。
* 整篇已审核的记录保持与既有严格跨度评估完全一致的结果。
"""

from collections import defaultdict
from dataclasses import asdict
from .diagnostics import diagnose
from .inference import predict
from .metrics import measures
from .review import span_status
from .span import Span


def _asdict(span):
    return asdict(span) if span is not None else None


def evaluate(model, records):
    counts = defaultdict(lambda: [0, 0, 0])
    issues, review_queue, seen = [], [], set()
    for record in records:
        if record.key in seen:
            raise ValueError('评估记录编号重复')
        seen.add(record.key)
        predicted = [Span(e.start, e.end, e.kind) for e in predict(model, record.text)]
        expected = sorted(record.spans)
        ranges = record.reviewed_ranges

        pred_status = {span: span_status(span, ranges) for span in predicted}
        gold_status = {span: span_status(span, ranges) for span in expected}

        # 可判真假的范围：完全落在已审核区内的预测与确认实体。
        scoped_predicted = {span for span in predicted if pred_status[span] == 'reviewed'}
        scoped_expected = {span for span in expected if gold_status[span] == 'reviewed'}
        common = scoped_predicted & scoped_expected

        for column, values in enumerate((scoped_predicted, scoped_expected, common)):
            for span in values:
                counts[span.kind][column] += 1

        # 已审核区内的误差仍按现有诊断口径解释（边界/错类/漏检/多检）。
        for reason, found, gold in diagnose(scoped_predicted - common,
                                            sorted(scoped_expected - common)):
            issues.append(dict(record=record.key, reason=reason, found=_asdict(found),
                               expected=_asdict(gold)))

        # 无法判真假的确认实体（跨越审核边界）单列待复核，不算边界错。
        for span in expected:
            if gold_status[span] == 'cross':
                review_queue.append(dict(record=record.key, role='confirmed_entity',
                                         reason='crosses_review_boundary', span=_asdict(span)))

        # 与已审核确认实体有交集、但端点跨越审核边界的预测：无法判真假。
        for span in predicted:
            if pred_status[span] != 'cross':
                continue
            touched = [gold for gold in expected
                       if gold_status[gold] in ('reviewed', 'cross')
                       and max(0, min(span.end, gold.end) - max(span.start, gold.start)) > 0]
            review_queue.append(dict(
                record=record.key, role='prediction', reason='crosses_review_boundary',
                span=_asdict(span),
                related=sorted(_asdict(gold) for gold in touched)))

        # 完全处于未审核区的预测：空白没有「无实体」含义，仅登记、不进分母。
        for span in predicted:
            if pred_status[span] == 'unreviewed':
                review_queue.append(dict(record=record.key, role='prediction',
                                         reason='inside_unreviewed_region', span=_asdict(span)))

    totals = [sum(row[column] for row in counts.values()) for column in range(3)]
    return {'overall': measures(*totals),
            'by_type': {kind: measures(*row) for kind, row in sorted(counts.items())},
            'records': len(seen), 'issues': issues, 'review_queue': review_queue}
