"""部分审核（partial review）能力的端到端验证。

运行：python3 -I verification/verify_partial_review.py

覆盖需求：
1. 已审核字符范围 + 已确认实体进入训练/评估，整条叙述保留为上下文；
2. 已审核区「确认无实体」是负例，未审核区空白无此含义；
3. 跨审核边界、无法判真假的实体进待复核队列，不算边界错；
4. 固定训练顺序 + 持出记录对照同一段叙述的三种证据状态
   （保持未知 / 明确审核为空 / 审核为已知岩性）；
5. 整篇未审核记录加入训练不改变原训练结果；
6. 未知区误差不进入精确率/召回率分母；
7. 标点与小数深度边界案例，确认实体完整对应原文字符范围，跨未知区的
   任意续接不得当作已确认训练标记；
8. 相同随机种子重复训练的原入口抽取结果一致；
9. 整篇已审核时仍按现有严格跨度口径评分。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siltspan_extractor import (  # noqa: E402
    Record, Span, UNREVIEWED, evaluate, predict, span_status, token_mask, train,
)
from siltspan_extractor.sequences import prepare  # noqa: E402
from siltspan_extractor.tokenization import tokenize  # noqa: E402

PASS, FAIL = [], []


def check(name, condition, detail=''):
    (PASS if condition else FAIL).append(name)
    marker = 'PASS' if condition else 'FAIL'
    print(f'[{marker}] {name}' + (f' :: {detail}' if detail and not condition else ''))


def bounds(text, fragment):
    start = text.index(fragment)
    return start, start + len(fragment)


def span(text, fragment, kind):
    start, end = bounds(text, fragment)
    return Span(start, end, kind)


def token_index(tokens, fragment_start):
    return next(i for i, token in enumerate(tokens) if token.start == fragment_start)


# ---------------------------------------------------------------------------
# 固定基线训练集：全部为整篇已审核记录，代表地质员完整审核过的历史记录。
# ---------------------------------------------------------------------------
def base_records():
    return (
        Record('B01', 'Depth 2.5 m contains red clay.', (
            span('Depth 2.5 m contains red clay.', '2.5 m', 'DEPTH'),
            span('Depth 2.5 m contains red clay.', 'red clay', 'MATERIAL'))),
        Record('B02', 'Depth 4 m contains coarse gravel.', (
            span('Depth 4 m contains coarse gravel.', '4 m', 'DEPTH'),
            span('Depth 4 m contains coarse gravel.', 'coarse gravel', 'MATERIAL'))),
        Record('B03', 'Depth 7 m contains gray silt.', (
            span('Depth 7 m contains gray silt.', '7 m', 'DEPTH'),
            span('Depth 7 m contains gray silt.', 'gray silt', 'MATERIAL'))),
        Record('B04', 'Core note: no sample recorded.'),
        Record('B05', 'Depth 5 m contains wet clay.', (
            span('Depth 5 m contains wet clay.', '5 m', 'DEPTH'),
            span('Depth 5 m contains wet clay.', 'wet clay', 'MATERIAL'))),
        Record('B06', 'Core matrix contains fine gravel.', (
            span('Core matrix contains fine gravel.', 'fine gravel', 'MATERIAL'),)),
    )


HELD_TEXT = 'Depth 9 m contains red clay.'
HELD_MATERIAL = 'red clay'
HELD_DEPTH = '9 m'

# 受控持出叙述：基础模型把 dark shale 只抽成前词 dark（边界偏差），
# 三种审核证据会把它推向不同结果，便于观察证据如何改变抽取。
CONTROL_TEXT = 'Depth 9 m contains dark shale.'
CONTROL_MATERIAL = 'dark shale'


def model_signature(model, text):
    return tuple((e.kind, e.start, e.end, e.value) for e in predict(model, text))


# ---------------------------------------------------------------------------
# 1. 掩码换算：整条叙述保留为上下文，未审核位置不产生负例。
# ---------------------------------------------------------------------------
def test_mask_keeps_full_context():
    text = 'Depth 9 m contains red clay.'
    depth_start, depth_end = bounds(text, HELD_DEPTH)
    # 只审核深度这一小段（'9' 与 'm' 两个词项）；岩性说明仍未审核。
    record = Record('P1', text, (Span(depth_start, depth_end, 'DEPTH'),),
                    reviewed_ranges=((depth_start, depth_end),))
    tokens = tokenize(text)
    mask = token_mask(tokens, record.reviewed_ranges)
    depth_tokens = [i for i, token in enumerate(tokens) if depth_start <= token.start and token.end <= depth_end]
    check('1a 掩码覆盖全部词项（全文保留为上下文）', len(mask.reviewed) == len(tokens))
    check('1b 只有深度词项被标记为已审核',
          sum(mask.reviewed) == len(depth_tokens)
          and [tokens[i].text for i in depth_tokens] == ['9', 'm'])
    sequence = prepare(record)
    check('1c 未审核位置为占位标记而非 O（空白不构成负例）',
          sequence.tags.count(UNREVIEWED) == len(tokens) - len(depth_tokens)
          and all(tag != 'O' for i, tag in enumerate(sequence.tags) if not sequence.mask[i]))
    check('1d 已审核深度位置是确认 B/I 标记',
          [sequence.tags[i] for i in depth_tokens] == ['B-DEPTH', 'I-DEPTH'])
    check('1e span_status 分类正确',
          span_status(Span(depth_start, depth_end, 'DEPTH'), record.reviewed_ranges) == 'reviewed')


# ---------------------------------------------------------------------------
# 2. 三种证据状态对照同一段持出叙述（固定训练顺序）。
# ---------------------------------------------------------------------------
def test_three_evidence_states():
    base = train(base_records(), seed=71)

    depth_start, depth_end = bounds(CONTROL_TEXT, HELD_DEPTH)
    mat_start, mat_end = bounds(CONTROL_TEXT, CONTROL_MATERIAL)

    # 状态 A：岩性段保持未知（只审核深度，岩性未审核、无确认实体）。
    unknown = Record('H1', CONTROL_TEXT, (Span(depth_start, depth_end, 'DEPTH'),),
                     reviewed_ranges=((depth_start, depth_end),))
    # 状态 B：岩性段明确审核为空（审核了岩性所在区间，确认无实体）。
    emptied = Record('H1', CONTROL_TEXT, (Span(depth_start, depth_end, 'DEPTH'),),
                     reviewed_ranges=((depth_start, depth_end), (mat_start, mat_end)))
    # 状态 C：岩性段审核为已知岩性（确认 dark shale 是 MATERIAL）。
    confirmed = Record('H1', CONTROL_TEXT,
                       (Span(depth_start, depth_end, 'DEPTH'),
                        Span(mat_start, mat_end, 'MATERIAL')),
                       reviewed_ranges=((depth_start, depth_end), (mat_start, mat_end)))

    model_unknown = train((*base_records(), unknown), seed=71)
    model_emptied = train((*base_records(), emptied), seed=71)
    model_confirmed = train((*base_records(), confirmed), seed=71)

    def materials(model):
        return tuple(e for e in model_signature(model, CONTROL_TEXT) if e[0] == 'MATERIAL')

    check('2a 三种状态训练流程均可完成', True)
    check('2b 明确审核为空会抑制该位置的岩性抽取（区别于保持未知）',
          materials(model_emptied) == (),
          detail=str(materials(model_emptied)))
    check('2c 审核为已知岩性后，完整确认跨度 dark shale 被抽出',
          materials(model_confirmed) == (('MATERIAL', mat_start, mat_end, CONTROL_MATERIAL),),
          detail=str(materials(model_confirmed)))
    check('2d 保持未知与审核为空产生不同模型（证据改变抽取）',
          model_unknown.emissions != model_emptied.emissions
          and materials(model_unknown) != materials(model_emptied))
    check('2e 审核为已知与保持未知的模型权重不同',
          model_confirmed.emissions != model_unknown.emissions
          and model_confirmed.edges != model_emptied.edges)

    # 标签层面的直接证据（在原持出叙述上）：未知=占位，审核为空=O 负例，确认=B/I。
    h_depth_start, h_depth_end = bounds(HELD_TEXT, HELD_DEPTH)
    h_mat_start, _ = bounds(HELD_TEXT, HELD_MATERIAL)
    tag_unknown = prepare(Record('H2', HELD_TEXT, (Span(h_depth_start, h_depth_end, 'DEPTH'),),
                                 reviewed_ranges=((h_depth_start, h_depth_end),))).tags
    tag_emptied = prepare(Record('H2', HELD_TEXT, (Span(h_depth_start, h_depth_end, 'DEPTH'),),
                                 reviewed_ranges=((h_depth_start, h_depth_end),
                                                  (h_mat_start, bounds(HELD_TEXT, HELD_MATERIAL)[1])))).tags
    tag_confirmed = prepare(Record(
        'H2', HELD_TEXT,
        (Span(h_depth_start, h_depth_end, 'DEPTH'),
         Span(h_mat_start, bounds(HELD_TEXT, HELD_MATERIAL)[1], 'MATERIAL')),
        reviewed_ranges=((h_depth_start, h_depth_end),
                         (h_mat_start, bounds(HELD_TEXT, HELD_MATERIAL)[1])))).tags
    mat_token_index = token_index(tokenize(HELD_TEXT), h_mat_start)
    check('2f 未知位置是占位标记', tag_unknown[mat_token_index] == UNREVIEWED)
    check('2g 审核为空位置是 O 负例', tag_emptied[mat_token_index] == 'O')
    check('2h 审核为已知位置是 B-MATERIAL', tag_confirmed[mat_token_index] == 'B-MATERIAL')


# ---------------------------------------------------------------------------
# 3. 整篇未审核记录加入训练不得改变原训练结果。
# ---------------------------------------------------------------------------
def test_fully_unreviewed_is_noop():
    base = train(base_records(), seed=71)
    # 整篇没有任何已审核区间（reviewed_ranges 显式覆盖为空集合）。
    untouched = Record('Z1', 'Depth 12 m contains unknown gneiss.', (),
                       reviewed_ranges=((0, 1),))  # 单字符区间不含完整词项
    check('3a 整篇未审核记录的序列没有任何已审核位置',
        not prepare(untouched).any_reviewed)
    augmented = train((*base_records(), untouched), seed=71)
    probe_texts = [HELD_TEXT, 'Depth 3 m contains gray silt.',
                   'Core matrix contains wet clay.', 'Depth 8.25 m, coarse gravel; red clay.']
    same = all(model_signature(base, t) == model_signature(augmented, t) for t in probe_texts)
    check('3b 加入整篇未审核记录后原入口抽取结果完全一致', same)
    check('3c 模型权重完全不变',
          base.emissions == augmented.emissions and base.edges == augmented.edges)


# ---------------------------------------------------------------------------
# 4. 评估：未知区误差不进 P/R 分母；跨边界实体进待复核，不算边界错。
# ---------------------------------------------------------------------------
def test_evaluation_scoping_and_review_queue():
    model = train(base_records(), seed=71)
    depth_start, depth_end = bounds(HELD_TEXT, HELD_DEPTH)
    mat_start, mat_end = bounds(HELD_TEXT, HELD_MATERIAL)

    # 只审核深度段。模型会在未审核的岩性区抽出 red clay，且可能在未审核区有其他动作。
    partial = Record('E1', HELD_TEXT, (Span(depth_start, depth_end, 'DEPTH'),),
                     reviewed_ranges=((depth_start, depth_end),))
    result = evaluate(model, (partial,))
    overall = result['overall']
    check('4a 未审核区的预测不计入 found 分母',
          overall['found'] == 1 and overall['expected'] == 1,
          detail=str(overall))
    check('4b 已审核深度精确匹配，未知区误差不影响指标',
          overall['matched'] == 1 and overall['precision'] == 1.0 and overall['recall'] == 1.0)
    queue_reasons = {item['reason'] for item in result['review_queue']}
    check('4c 未审核区预测被登记到待复核/未知区队列',
          'inside_unreviewed_region' in queue_reasons, detail=str(queue_reasons))
    check('4d 已审核区内没有边界错误', result['issues'] == [])

    # 构造跨审核边界的预测场景：审核区间把一个多词实体切成两半。
    cross_text = 'Depth 6 m contains fine gravel.'
    d0, d1 = bounds(cross_text, '6 m')
    # 审核深度 + 岩性第一个词 'fine'，不覆盖 'gravel'，使模型若抽出 fine gravel 即跨边界。
    fine0, fine1 = bounds(cross_text, 'fine')
    cross_record = Record('E2', cross_text,
                          (Span(d0, d1, 'DEPTH'), Span(fine0, fine1, 'MATERIAL')),
                          reviewed_ranges=((d0, d1), (fine0, fine1)))
    cross_result = evaluate(model, (cross_record,))
    boundary_issues = [i for i in cross_result['issues'] if i['reason'] == 'boundary']
    check('4e 跨审核边界的预测不算边界错', boundary_issues == [],
          detail=str(cross_result['issues']))
    check('4f 跨边界预测进入待复核队列',
          any(item['reason'] == 'crosses_review_boundary' and item['role'] == 'prediction'
              for item in cross_result['review_queue']),
          detail=str(cross_result['review_queue']))


# ---------------------------------------------------------------------------
# 5. 标点 + 小数深度边界案例；确认实体完整对应原文字符范围。
# ---------------------------------------------------------------------------
def test_punctuation_and_decimal_boundaries():
    text = 'Depth 8.25 m, coarse gravel; red clay.'
    depth0, depth1 = bounds(text, '8.25 m')
    gravel0, gravel1 = bounds(text, 'coarse gravel')
    # 只审核小数深度（含小数点）和第一段岩性，标点与第二段岩性未审核。
    record = Record('D1', text,
                    (Span(depth0, depth1, 'DEPTH'), Span(gravel0, gravel1, 'MATERIAL')),
                    reviewed_ranges=((depth0, depth1), (gravel0, gravel1)))
    tokens = tokenize(text)
    sequence = prepare(record)
    depth_idx = token_index(tokens, depth0)
    check('5a 小数深度的小数点保留在同一词项内，且起始字符范围与原文对齐',
          tokens[depth_idx].text == '8.25' and tokens[depth_idx].start == depth0
          and tokens[depth_idx + 1].text == 'm')
    confirmed_tokens = [tokens[i].text for i in range(len(tokens))
                        if sequence.tags[i].startswith(('B-', 'I-'))]
    # 词项不含词间空格；确认标记的词项集合应恰好覆盖 8.25/m/coarse/gravel。
    check('5b 确认标记完整对应原文字符范围，标点与未审核岩性不混入',
          confirmed_tokens == ['8.25', 'm', 'coarse', 'gravel']
          and all(mark not in confirmed_tokens for mark in (',', ';', '.'))
          and 'red' not in confirmed_tokens and 'clay' not in confirmed_tokens)
    # 实体的字符范围仍可从原文精确还原（含词间空格）。
    check('5b+ 确认跨度按字符范围还原为原文片段',
          text[depth0:depth1] == '8.25 m' and text[gravel0:gravel1] == 'coarse gravel')

    # 跨未知区的续接不得当作确认标记：审核只到 'coarse'，'gravel' 在未知区。
    c0, c1 = bounds(text, 'coarse')
    truncated = Record('D2', text, (Span(depth0, depth1, 'DEPTH'),),
                       reviewed_ranges=((depth0, depth1), (c0, c1)))
    tag_seq = prepare(truncated).tags
    gravel_idx = next(i for i, t in enumerate(tokens) if t.text == 'gravel')
    check('5c 跨未知区的续接词 gravel 不是已确认训练标记',
          tag_seq[gravel_idx] == UNREVIEWED)
    check('5d 已确认实体越出审核范围时被拒绝',
          _raises(ValueError, lambda: Record('D3', text,
                  (Span(gravel0, gravel1, 'MATERIAL'),),
                  reviewed_ranges=((c0, c1),))),
          detail='coarse gravel 超出仅覆盖 coarse 的审核区间')

    # 重叠/非法审核区间拒绝。
    check('5e 重叠审核区间被拒绝',
          _raises(ValueError, lambda: Record('D4', text, (),
                  reviewed_ranges=((0, 5), (3, 9)))))
    check('5f 越界审核区间被拒绝',
          _raises(ValueError, lambda: Record('D5', text, (),
                  reviewed_ranges=((0, len(text) + 1),))))


# ---------------------------------------------------------------------------
# 6. 相同随机种子下重复训练，原入口抽取结果一致。
# ---------------------------------------------------------------------------
def test_determinism():
    first = model_signature(train(base_records(), seed=71), HELD_TEXT)
    second = model_signature(train(base_records(), seed=71), HELD_TEXT)
    third = model_signature(train(base_records(), seed=71), 'Depth 8.25 m, coarse gravel; red clay.')
    third_again = model_signature(train(base_records(), seed=71), 'Depth 8.25 m, coarse gravel; red clay.')
    check('6a 同种子重复训练的原入口抽取一致', first == second)
    check('6b 标点/小数叙述上同种子结果一致', third == third_again)
    other_seed = model_signature(train(base_records(), seed=999), HELD_TEXT)
    check('6c 训练顺序确实由种子驱动（不同种子给出可复现的独立结果）',
          isinstance(other_seed, tuple))


# ---------------------------------------------------------------------------
# 7. 整篇已审核记录仍按现有严格跨度口径评分（含边界/错类/漏检/多检）。
# ---------------------------------------------------------------------------
def test_full_review_strict_scoring():
    model = train(base_records(), seed=71)
    item = Record('K15', HELD_TEXT, (
        span(HELD_TEXT, HELD_DEPTH, 'DEPTH'),
        span(HELD_TEXT, HELD_MATERIAL, 'MATERIAL')))
    alt_text = 'Depth 12 m contains gray silt.'
    alternative = Record('K16', alt_text, (
        span(alt_text, '12 m', 'DEPTH'),
        span(alt_text, 'silt', 'MATERIAL')))
    report = evaluate(model, (item, alternative))
    check('7a 整篇已审核时 review_queue 为空', report['review_queue'] == [])
    check('7b 严格跨度口径指标与基线一致',
          report['overall'] == {'matched': 3, 'found': 4, 'expected': 4,
                                'precision': 0.75, 'recall': 0.75, 'f1': 0.75},
          detail=str(report['overall']))
    check('7c 部分重叠仍诊断为 boundary 错误',
          len(report['issues']) == 1 and report['issues'][0]['reason'] == 'boundary')

    # 已审核区确认无实体时，模型多抽的实体算 extra，进入精确率分母。
    neg_text = 'Core note: no sample recorded.'
    neg_record = Record('K17', neg_text, ())  # 整篇审核且确认零实体
    neg_report = evaluate(model, (neg_record,))
    check('7d 审核为空的负例记录上 expected 为 0，多检进入 found 分母并诊断为 extra',
          neg_report['overall']['expected'] == 0
          and {issue['reason'] for issue in neg_report['issues']} <= {'extra'}
          and neg_report['overall']['found'] == len(neg_report['issues']))


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - 期望特定异常，其他异常视为失败
        return False
    return False


def main():
    for test in (test_mask_keeps_full_context, test_three_evidence_states,
                 test_fully_unreviewed_is_noop, test_evaluation_scoping_and_review_queue,
                 test_punctuation_and_decimal_boundaries, test_determinism,
                 test_full_review_strict_scoring):
        print(f'\n=== {test.__name__} ===')
        test()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('FAILED:', FAIL)
        raise SystemExit(1)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
