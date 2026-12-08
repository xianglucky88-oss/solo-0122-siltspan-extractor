"""独立暴力参考实现：仅复用分词器与数据类，判定逻辑全部独立重写。

用于与生产实现 chance.py 交叉核对合法偏移集合、逐偏移命中、逐条直方图、
整批卷积分布与尾部概率。注意：这里不导入 chance.py 的任何判定函数，字段
归属、绕行判断、同类型字段约束和命中集合都在本文件内独立实现，避免两处
共享同一份（可能同样出错的）逻辑。
"""

from siltspan_extractor.chance import Field
from siltspan_extractor.span import Span
from siltspan_extractor.tokenization import tokenize


def _token_index(tokens, char_pos, endpoint):
    for index, token in enumerate(tokens):
        if endpoint == 'start' and token.start == char_pos:
            return index
        if endpoint == 'end' and token.end == char_pos:
            return index + 1
    raise ValueError('边界未对齐词项')


def brute_force(sample):
    """返回 (legal_offsets, histogram, outcomes, actual_hits, cross_gold)。"""

    text = sample['text']
    tokens = tokenize(text)
    n = len(tokens)

    owner = [None] * n
    ordered = sorted(sample['fields'], key=lambda f: (f.start, f.end))
    for field_id, field in enumerate(ordered):
        left = _token_index(tokens, field.start, 'start')
        right = _token_index(tokens, field.end, 'end')
        for pos in range(left, right):
            if owner[pos] is not None:
                raise ValueError('字段重叠')
            owner[pos] = field_id
    if any(value is None for value in owner):
        raise ValueError('字段未全覆盖')
    field_kinds = [field.kind for field in ordered]

    def to_tokens(spans):
        result = []
        for span in spans:
            start = _token_index(tokens, span.start, 'start')
            end = _token_index(tokens, span.end, 'end')
            result.append((start, end, span.kind))
        return result

    gold = to_tokens(sample['gold'])
    predicted = set(to_tokens(sample['predicted']))

    def home_field(start, end):
        field_id = owner[start]
        if all(owner[pos] == field_id for pos in range(start, end)):
            return field_id
        return None

    cross_gold = [entity for entity in gold if home_field(entity[0], entity[1]) is None]
    actual_hits = sum(1 for entity in gold if entity in predicted)

    if cross_gold:
        return (), {}, (), actual_hits, cross_gold

    legal, outcomes, histogram = [], [], {}
    for offset in range(n):
        shifted = []
        valid = True
        for start, end, kind in gold:
            new_start, new_end = start + offset, end + offset
            if new_end > n:
                valid = False
                break
            field_id = home_field(new_start, new_end)
            if field_id is None or field_kinds[field_id] != kind:
                valid = False
                break
            shifted.append((new_start, new_end, kind))
        if not valid:
            continue
        hits = sum(1 for entity in shifted if entity in predicted)
        legal.append(offset)
        outcomes.append((offset, hits, tuple(shifted)))
        histogram[hits] = histogram.get(hits, 0) + 1
    return tuple(legal), dict(sorted(histogram.items())), tuple(outcomes), actual_hits, cross_gold


def brute_batch(samples):
    """枚举全部偏移组合，返回 (distribution, combination_count, actual_total)。"""

    distribution = {0: 1}
    combination_count = 1
    actual_total = 0
    for sample in samples:
        legal, histogram, _, actual_hits, cross_gold = brute_force(sample)
        if cross_gold:
            raise ValueError('参考实现拒绝跨字段人工实体记录')
        actual_total += actual_hits
        combination_count *= len(legal)
        merged = {}
        for total, count in distribution.items():
            for add, add_count in histogram.items():
                merged[total + add] = merged.get(total + add, 0) + count * add_count
        distribution = merged
    return dict(sorted(distribution.items())), combination_count, actual_total
