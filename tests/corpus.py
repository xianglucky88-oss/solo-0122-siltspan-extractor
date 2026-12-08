"""偶然命中对照测试语料与构造助手。

所有坐标由分词结果推导，字段在词项粒度上连续且唯一覆盖全文。
"""

from siltspan_extractor.chance import Field
from siltspan_extractor.span import Span
from siltspan_extractor.tokenization import tokenize


def token_bounds(text):
    tokens = tokenize(text)
    starts = [token.start for token in tokens]
    ends = [token.end for token in tokens]
    return starts, ends


def char_span(text, token_start, token_end, kind):
    starts, ends = token_bounds(text)
    return Span(starts[token_start], ends[token_end - 1], kind)


def field_span(text, token_start, token_end, kind):
    starts, ends = token_bounds(text)
    return Field(starts[token_start], ends[token_end - 1], kind)


def record_one():
    """同类型字段重复 + 相邻不同类型字段；含跨字段预测（保留为误报）。"""

    text = 'Depth 2 m red clay then 9 m gravel end'
    # 词项：0 Depth,1 2,2 m,3 red,4 clay,5 then,6 9,7 m,8 gravel,9 end
    fields = (
        field_span(text, 0, 1, 'NARR'),      # [0,1)
        field_span(text, 1, 3, 'DEPTH'),     # [1,3)
        field_span(text, 3, 5, 'MATERIAL'),  # [3,5)
        field_span(text, 5, 6, 'NARR'),      # [5,6)
        field_span(text, 6, 8, 'DEPTH'),     # [6,8)
        field_span(text, 8, 9, 'MATERIAL'),  # [8,9)
        field_span(text, 9, 10, 'NARR'),     # [9,10)
    )
    gold = (
        char_span(text, 1, 3, 'DEPTH'),      # 2 m，可平移到第二个 DEPTH 字段
    )
    predicted = (
        char_span(text, 1, 3, 'DEPTH'),      # 实际命中（零偏移）
        char_span(text, 6, 8, 'DEPTH'),      # 偏移 5 的对照命中位置
        char_span(text, 3, 5, 'MATERIAL'),   # 与人工无关的正确预测
        char_span(text, 2, 4, 'MATERIAL'),   # 跨字段误报，保留在原始统计
    )
    return dict(well='W1', record_id='R1', text=text, fields=fields,
                gold=gold, predicted=predicted)


def record_two_adjacent():
    """不同类型字段相邻：DEPTH 与 MATERIAL 字段邻接，多实体共用同一偏移。"""

    text = 'Depth 2 m red clay then 9 m gravel end extra note here'
    # 13 个词项；两个相邻的 (DEPTH, MATERIAL) 字段块，中间与尾部为 NARR
    fields = (
        field_span(text, 0, 1, 'NARR'),       # 0 Depth
        field_span(text, 1, 3, 'DEPTH'),      # 1-2 2 m
        field_span(text, 3, 5, 'MATERIAL'),   # 3-4 red clay
        field_span(text, 5, 6, 'NARR'),       # 5 then
        field_span(text, 6, 8, 'DEPTH'),      # 6-7 9 m
        field_span(text, 8, 10, 'MATERIAL'),  # 8-9 gravel end
        field_span(text, 10, 13, 'NARR'),     # 10-12 extra note here
    )
    gold = (
        char_span(text, 1, 3, 'DEPTH'),      # 2 m
        char_span(text, 3, 5, 'MATERIAL'),   # red clay
    )
    # 偏移 5 把两个实体平移到第二个相邻字段块
    predicted = (
        char_span(text, 6, 8, 'DEPTH'),
        char_span(text, 8, 10, 'MATERIAL'),
    )
    return dict(well='W2', record_id='R2', text=text, fields=fields,
                gold=gold, predicted=predicted)


def record_no_entities():
    """有正文和字段、没有人工实体：N 个偏移全部合法，命中恒为 0。"""

    text = 'no entity only narrative field text block'
    fields = (field_span(text, 0, 7, 'NARR'),)
    return dict(well='W3', record_id='R3', text=text, fields=fields,
                gold=(), predicted=())


def record_wrap():
    """单个实体可能跨越全文首尾：尾部实体仅前几个偏移不绕行。"""

    text = 'DEPTH 5 m and MATERIAL clay repeated DEPTH 8 m zone'
    # 11 个词项；DEPTH 字段 [0,3) 与 [7,11)，NARR 位于中间
    fields = (
        field_span(text, 0, 3, 'DEPTH'),
        field_span(text, 3, 7, 'NARR'),
        field_span(text, 7, 11, 'DEPTH'),
    )
    # 单 token 实体位于起点 9；偏移 0/1 不绕行（均落在 DEPTH 字段内），
    # 偏移 2..10 跨越全文首尾（环形绕行），判非法
    gold = (char_span(text, 9, 10, 'DEPTH'),)  # m
    predicted = (char_span(text, 10, 11, 'DEPTH'),)  # zone：偏移 1 时命中
    return dict(well='W4', record_id='R4', text=text, fields=fields,
                gold=gold, predicted=predicted)


def record_cross_field_gold():
    """人工实体跨越两个同类型字段，必须拒绝整批结论并指出身份。"""

    text = 'Depth 2 m red clay then 9 m gravel end'
    fields = (
        field_span(text, 0, 1, 'NARR'),
        field_span(text, 1, 3, 'DEPTH'),
        field_span(text, 3, 5, 'MATERIAL'),
        field_span(text, 5, 6, 'NARR'),
        field_span(text, 6, 8, 'DEPTH'),
        field_span(text, 8, 9, 'MATERIAL'),
        field_span(text, 9, 10, 'NARR'),
    )
    # 词项 2-4：m(DEPTH) + red clay(MATERIAL)，跨字段
    gold = (char_span(text, 2, 5, 'MATERIAL'),)
    predicted = (char_span(text, 2, 5, 'MATERIAL'),)
    return dict(well='W5', record_id='R5', text=text, fields=fields,
                gold=gold, predicted=predicted)
