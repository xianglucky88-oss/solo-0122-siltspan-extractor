"""抽取质量的偶然命中对照（环形词项平移基线）。

实际结果仍以全文的严格（词项跨度, 类别）匹配为准，跨字段的模型预测保留在
原始统计与错例中。偶然对照只保留每条记录人工实体的类别、词项长度和环形
相对位置：同一记录的全部实体使用同一个词项偏移 d，平移后所有实体既不跨越
全文首尾（环形绕行即判非法），又完整落在与原实体字段类型相同的单个字段内，
偏移 d 才合法。每条记录的合法偏移等可能（含零偏移），不同井相互独立，同一
井只纳入一条记录。
"""

from collections import Counter
from dataclasses import dataclass
from .alignment import align
from .span import KIND, Span
from .tokenization import tokenize


@dataclass(frozen=True)
class Field:
    """原文连续字段：半开字符范围与字段类型，可在记录内重复出现。"""

    start: int
    end: int
    kind: str

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError('字段字符范围非法')
        if not KIND.fullmatch(self.kind):
            raise ValueError('未知格式的字段类型')


@dataclass(frozen=True)
class GoldEntity:
    """人工实体（词项半开区间 [start, end) 与类别）。"""

    start: int
    end: int
    kind: str

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError('人工实体词项范围非法')
        if not KIND.fullmatch(self.kind):
            raise ValueError('未知格式的实体类别')


@dataclass(frozen=True)
class PredEntity:
    """模型预测实体（词项半开区间 [start, end) 与类别），允许跨字段。"""

    start: int
    end: int
    kind: str

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError('预测实体词项范围非法')
        if not KIND.fullmatch(self.kind):
            raise ValueError('未知格式的实体类别')


@dataclass(frozen=True)
class HitEvidence:
    """一条实际命中及其原文证据。"""

    kind: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    value: str


@dataclass(frozen=True)
class OffsetOutcome:
    """单个合法偏移的对照结果。"""

    offset: int
    hits: int
    shifted: tuple


@dataclass
class RecordChance:
    """单条记录的实际命中、证据与偶然对照分布。"""

    well: str
    record_id: str
    token_count: int
    fields: tuple
    gold: tuple
    predicted: tuple
    actual_hits: int
    precision: float
    recall: float
    evidence: tuple
    cross_field_gold: tuple
    cross_field_predictions: tuple
    legal_offsets: tuple
    legal_offset_count: int
    hit_histogram: dict
    offset_outcomes: tuple
    zero_offset_hits: int
    valid: bool
    rejection_reasons: tuple

    def to_dict(self):
        return {
            'well': self.well,
            'record_id': self.record_id,
            'token_count': self.token_count,
            'fields': [_field_to_dict(item) for item in self.fields],
            'gold': [_entity_to_dict(item) for item in self.gold],
            'predicted': [_entity_to_dict(item) for item in self.predicted],
            'actual_hits': self.actual_hits,
            'precision': self.precision,
            'recall': self.recall,
            'evidence': [item.__dict__.copy() for item in self.evidence],
            'cross_field_gold': [_entity_to_dict(item) for item in self.cross_field_gold],
            'cross_field_predictions': [_entity_to_dict(item) for item in self.cross_field_predictions],
            'legal_offsets': list(self.legal_offsets),
            'legal_offset_count': self.legal_offset_count,
            'hit_histogram': dict(sorted(self.hit_histogram.items())),
            'offset_outcomes': [
                {'offset': item.offset, 'hits': item.hits,
                 'shifted': [_entity_to_dict(shifted) for shifted in item.shifted]}
                for item in self.offset_outcomes
            ],
            'zero_offset_hits': self.zero_offset_hits,
            'valid': self.valid,
            'rejection_reasons': list(self.rejection_reasons),
        }


@dataclass
class BatchChance:
    """整批的实际总命中、偶然总命中分布与拒绝信息。"""

    records: tuple
    valid_records: tuple
    rejected_records: tuple
    duplicate_wells: dict
    valid: bool
    rejection_reasons: tuple
    actual_total_hits: int
    legal_combination_count: int
    total_hit_distribution: dict
    tail_count: int
    tail_probability: float
    tail_probability_numerator: int
    tail_probability_denominator: int

    def to_dict(self):
        if self.valid:
            distribution = [
                {'total_hits': hits, 'offset_combinations': count,
                 'probability': count / self.legal_combination_count}
                for hits, count in sorted(self.total_hit_distribution.items())
            ]
        else:
            # 整批结论被拒绝时不提供分布与概率，避免被误用
            distribution = []
        return {
            'valid': self.valid,
            'rejection_reasons': list(self.rejection_reasons),
            'duplicate_wells': {well: list(ids) for well, ids in sorted(self.duplicate_wells.items())},
            'records': [item.to_dict() for item in self.records],
            'valid_record_count': len(self.valid_records),
            'rejected_records': [
                {'well': item.well, 'record_id': item.record_id,
                 'rejection_reasons': list(item.rejection_reasons)}
                for item in self.rejected_records
            ],
            'actual_total_hits': self.actual_total_hits,
            'legal_combination_count': self.legal_combination_count,
            'total_hit_distribution': distribution,
            'tail_probability': self.tail_probability,
            'tail_probability_numerator': self.tail_probability_numerator,
            'tail_probability_denominator': self.tail_probability_denominator,
        }


def _field_to_dict(item):
    return {'start': item.start, 'end': item.end, 'kind': item.kind}


def _entity_to_dict(item):
    return {'start': item.start, 'end': item.end, 'kind': item.kind}


def _token_fields(tokens, fields):
    """校验字段构成对全部词项的唯一划分，并返回每个词项归属的字段序号。"""

    if not tokens:
        raise ValueError('记录正文没有词项')
    token_starts = {token.start: index for index, token in enumerate(tokens)}
    token_ends = {token.end: index + 1 for index, token in enumerate(tokens)}
    ordered = sorted(fields, key=lambda item: (item.start, item.end))
    owner = [None] * len(tokens)
    cursor = 0
    for field_index, field in enumerate(ordered):
        if field.start not in token_starts or field.end not in token_ends:
            raise ValueError(f'字段边界没有对齐词项：{field}')
        left, right = token_starts[field.start], token_ends[field.end]
        if left < cursor:
            raise ValueError('字段存在重叠或乱序')
        if left > cursor:
            raise ValueError('字段未连续覆盖全部词项')
        for index in range(left, right):
            owner[index] = field_index
        cursor = right
    if cursor != len(tokens):
        raise ValueError('字段未连续覆盖全部词项')
    return tuple(ordered), tuple(owner)


def _containing_field(owner, start, end):
    """返回完整包含词项区间 [start, end) 的字段序号；跨字段时返回 None。"""

    index = owner[start]
    if all(owner[position] == index for position in range(start, end)):
        return index
    return None


def analyze_record(well, record_id, text, fields, gold_spans, predicted_spans):
    """计算单条记录的实际命中与合法环形偏移对照。

    参数均为全文坐标：``fields`` 为 :class:`Field`，``gold_spans`` 与
    ``predicted_spans`` 为 :class:`Span`（字符半开区间）。返回
    :class:`RecordChance`；人工实体跨字段时 ``valid`` 为假，仍交付实际统计，
    但不产生合法对照。
    """

    tokens = tokenize(text)
    ordered_fields, owner = _token_fields(tokens, fields)
    field_kind_by_index = tuple(item.kind for item in ordered_fields)

    gold_tokens = tuple(GoldEntity(start, end, kind) for start, end, kind in align(tokens, gold_spans))
    predicted_tokens = tuple(
        PredEntity(start, end, kind) for start, end, kind in align(tokens, predicted_spans)
    )
    if len(set(gold_tokens)) != len(gold_tokens):
        raise ValueError('存在重复的人工实体')
    if len(set(predicted_tokens)) != len(predicted_tokens):
        raise ValueError('存在重复的模型预测实体')

    gold_keys = {(item.start, item.end, item.kind) for item in gold_tokens}
    pred_keys = {(item.start, item.end, item.kind) for item in predicted_tokens}
    matched_keys = gold_keys & pred_keys
    actual_hits = len(matched_keys)
    precision = actual_hits / len(pred_keys) if pred_keys else 0.0
    recall = actual_hits / len(gold_keys) if gold_keys else 0.0

    char_starts = tuple(token.start for token in tokens)
    char_ends = tuple(token.end for token in tokens)
    evidence = tuple(
        HitEvidence(
            kind=kind,
            token_start=start,
            token_end=end,
            char_start=char_starts[start],
            char_end=char_ends[end - 1],
            value=text[char_starts[start]:char_ends[end - 1]],
        )
        for start, end, kind in sorted(matched_keys)
    )

    cross_field_gold = tuple(
        item for item in gold_tokens if _containing_field(owner, item.start, item.end) is None
    )
    cross_field_predictions = tuple(
        item for item in predicted_tokens if _containing_field(owner, item.start, item.end) is None
    )

    reasons = []
    if cross_field_gold:
        reasons.append('人工实体跨字段：' + ', '.join(str(_entity_to_dict(item))
                                                       for item in cross_field_gold))

    n = len(tokens)
    legal_offsets = ()
    outcomes = ()
    histogram = {}
    zero_offset_hits = 0

    if not cross_field_gold:
        legal = []
        outcomes_list = []
        counts = Counter()
        pred_index = pred_keys
        for offset in range(n):
            shifted_all = []
            ok = True
            for entity in gold_tokens:
                new_start = entity.start + offset
                new_end = entity.end + offset
                if new_end > n:  # 环形绕行即跨越全文首尾，判非法
                    ok = False
                    break
                field_index = _containing_field(owner, new_start, new_end)
                if field_index is None or field_kind_by_index[field_index] != entity.kind:
                    ok = False
                    break
                shifted_all.append(GoldEntity(new_start, new_end, entity.kind))
            if not ok:
                continue
            shifted_tuple = tuple(shifted_all)
            hits = sum(
                1 for item in shifted_tuple
                if (item.start, item.end, item.kind) in pred_index
            )
            legal.append(offset)
            outcomes_list.append(OffsetOutcome(offset, hits, shifted_tuple))
            counts[hits] += 1
            if offset == 0:
                zero_offset_hits = hits
        legal_offsets = tuple(legal)
        outcomes = tuple(outcomes_list)
        histogram = dict(sorted(counts.items()))
        if zero_offset_hits != actual_hits:  # 零偏移等价于原始人工实体位置
            raise AssertionError('零偏移对照命中与实际命中不一致')

    return RecordChance(
        well=well,
        record_id=record_id,
        token_count=n,
        fields=ordered_fields,
        gold=gold_tokens,
        predicted=predicted_tokens,
        actual_hits=actual_hits,
        precision=precision,
        recall=recall,
        evidence=evidence,
        cross_field_gold=cross_field_gold,
        cross_field_predictions=cross_field_predictions,
        legal_offsets=legal_offsets,
        legal_offset_count=len(legal_offsets),
        hit_histogram=histogram,
        offset_outcomes=outcomes,
        zero_offset_hits=zero_offset_hits,
        valid=not cross_field_gold,
        rejection_reasons=tuple(reasons),
    )


def _convolve_histograms(histograms):
    """对各记录独立的命中数分布做精确整数卷积。"""

    distribution = {0: 1}
    for histogram in histograms:
        merged = {}
        for current_hits, current_count in distribution.items():
            for add_hits, add_count in histogram.items():
                total = current_hits + add_hits
                merged[total] = merged.get(total, 0) + current_count * add_count
        distribution = merged
    return dict(sorted(distribution.items()))


def chance_report(records):
    """汇总整批偶然命中对照。

    ``records`` 为 :class:`RecordChance` 序列（逐条证据已固定，调序不改变
    结果）。重复井号与跨字段人工实体会指出记录身份并拒绝整批结论。
    """

    record_tuple = tuple(records)
    seen_wells = {}
    duplicate_wells = {}
    for item in record_tuple:
        seen_wells.setdefault(item.well, []).append(item.record_id)
    for well, ids in seen_wells.items():
        if len(ids) > 1:
            duplicate_wells[well] = tuple(ids)

    rejected = tuple(item for item in record_tuple if not item.valid)
    valid = tuple(item for item in record_tuple if item.valid)

    reasons = []
    for well, ids in sorted(duplicate_wells.items()):
        reasons.append(f'重复井号 {well}：记录 ' + ', '.join(ids))
    for item in rejected:
        for reason in item.rejection_reasons:
            reasons.append(f'{item.well}/{item.record_id}：{reason}')

    # 逐条实际命中始终交付；但只要存在拒绝原因，就不计算任何整批对照结论。
    actual_total = sum(item.actual_hits for item in record_tuple)
    if reasons:
        distribution = {}
        combination_count = 0
        tail_count = 0
        denominator = 0
        probability = None
    else:
        histograms = [item.hit_histogram for item in valid]
        distribution = _convolve_histograms(histograms) if valid else {0: 1}
        combination_count = sum(distribution.values())
        expected_product = 1
        for item in valid:
            expected_product *= item.legal_offset_count
        if combination_count != expected_product:
            raise AssertionError('对照组合数与各记录合法偏移乘积不一致')
        tail_count = sum(count for hits, count in distribution.items() if hits >= actual_total)
        denominator = combination_count
        probability = tail_count / denominator

    return BatchChance(
        records=record_tuple,
        valid_records=valid,
        rejected_records=rejected,
        duplicate_wells=duplicate_wells,
        valid=not reasons,
        rejection_reasons=tuple(reasons),
        actual_total_hits=actual_total,
        legal_combination_count=combination_count,
        total_hit_distribution=distribution,
        tail_count=tail_count,
        tail_probability=probability,
        tail_probability_numerator=tail_count,
        tail_probability_denominator=denominator,
    )
