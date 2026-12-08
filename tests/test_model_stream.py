"""分块模型交付的回归测试（仅用标准库；可直接 ``python3 tests/test_model_stream.py``）。

覆盖任务契约：
* 整批 / 逐字节 / 切断 UTF-8 字符、字符串转义、指数的突发分块得到
  相同标签、有限权重与完全一致的抽取（类别/范围/原文）；
* 顶层字段顺序任意交换仍可加载；
* 重复权重、非法转移、额外尾随内容、不完整字符、未闭合文档均被拒收，
  错误类别与首个绝对字节位置不受分块影响；
* 临时缓冲受调用方上限约束，过长单项给出明确超限错误；
* 流未结束或加载失败时，同一旧记录仍由原模型复推；完整校验通过后
  新模型才原子启用。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from siltspan_extractor import (  # noqa: E402
    Record, Span, train, dumps, predict, loads,
    StreamingModelLoader, load_chunks, ModelSlot, WellExtractor,
    ModelLoadError, BufferLimitError,
)

_CHECKS = 0
_FAILURES = []


def check(cond, label):
    global _CHECKS
    _CHECKS += 1
    if not cond:
        _FAILURES.append(label)
        print('  FAIL:', label)


def expect_error(fn, category, offset=None):
    try:
        fn()
    except ModelLoadError as exc:
        check(exc.category == category, f'category {exc.category!r} != {category!r}')
        check(isinstance(exc, ValueError), 'ModelLoadError 是 ValueError 子类')
        if offset is not None:
            check(exc.offset == offset, f'offset {exc.offset} != {offset}')
            check(exc.position == exc.offset and exc.byte_offset == exc.offset,
                  '位置别名一致')
        return exc
    check(False, f'期望 {category} 错误但未抛出')
    return None


def sample_records():
    def rec(key, text, *entities):
        spans = tuple(Span(text.index(v), text.index(v) + len(v), kind)
                      for v, kind in entities)
        return Record(key, text, spans)
    return (
        rec('B01', 'Depth 2.5 m contains red clay.', ('2.5 m', 'DEPTH'), ('red clay', 'MATERIAL')),
        rec('B02', 'Depth 4 m contains coarse gravel.', ('4 m', 'DEPTH'), ('coarse gravel', 'MATERIAL')),
        rec('B03', 'Depth 7 m contains gray silt.', ('7 m', 'DEPTH'), ('gray silt', 'MATERIAL')),
        Record('B04', 'Core note: no sample recorded.'),
        rec('B05', 'Depth 5 m contains wet clay.', ('5 m', 'DEPTH'), ('wet clay', 'MATERIAL')),
        rec('B06', 'Core matrix contains fine gravel.', ('fine gravel', 'MATERIAL')),
    )


def signature(model, texts):
    return tuple(
        tuple((e.kind, e.start, e.end, e.value) for e in predict(model, text))
        for text in texts
    )


def adversarial_chunks(data: bytes):
    """生成多种分块：整批、逐字节、固定块、在特殊词项中间下刀的突发块。"""
    yield 'whole', [data]
    yield 'bytewise', [data[i:i + 1] for i in range(len(data))]
    for size in (2, 5, 17, 64):
        yield f'fixed{size}', [data[i:i + size] for i in range(0, len(data), size)]
    cuts = set()
    i = 0
    while i < len(data):
        b = data[i]
        if b >= 0x80:
            width = 4 if b & 0xF8 == 0xF0 else 3 if b & 0xF0 == 0xE0 else 2 if b & 0xE0 == 0xC0 else 1
            cuts.update(i + k for k in range(1, width))
            i += width
            continue
        if b == 0x5C and i + 1 < len(data) and data[i + 1] == 0x75:
            cuts.update(i + 2 + k for k in (1, 2, 3))
            i += 6
            continue
        if 0x30 <= b <= 0x39 or b in b'-.':
            j = i
            while j < len(data) and chr(data[j]) in '0123456789.eE+-':
                j += 1
            token = data[i:j]
            if b'e' in token or b'E' in token:
                e = max(token.find(b'e'), token.find(b'E'))
                cuts.add(i + e + 1)
            i = j
            continue
        i += 1
    boundaries = sorted(c for c in cuts if 0 < c < len(data))
    chunks, prev = [], 0
    for c in boundaries + [len(data)]:
        chunks.append(data[prev:c])
        prev = c
    yield 'locus', [c for c in chunks if c]
    # 确定性随机突发
    import random
    rnd = random.Random(42)
    chunks, prev, i = [], 0, 0
    while i < len(data):
        end = min(len(data), i + rnd.randint(1, 29))
        for c in boundaries:
            if i < c < end:
                end = c
                break
        chunks.append(data[i:end])
        i = end
    yield 'burst', chunks


def test_chunk_invariance_and_predictions():
    model = train(sample_records())
    raw = dumps(model).encode('utf-8')
    texts = ('Depth 9 m contains red clay.',
             'Depth 12 m contains gray silt.',
             'Core matrix contains wet clay.')
    base_fp = (model.tags, tuple(sorted(model.emissions.items())),
               tuple(sorted(model.edges.items())))
    base_pred = signature(model, texts)
    for name, chunks in adversarial_chunks(raw):
        loaded = load_chunks(chunks, max_buffer=4096)
        fp = (loaded.tags, tuple(sorted(loaded.emissions.items())),
              tuple(sorted(loaded.edges.items())))
        check(fp == base_fp, f'[{name}] 标签与权重完全一致')
        check(signature(loaded, texts) == base_pred, f'[{name}] 抽取类别/范围/原文一致')
        loader = StreamingModelLoader(max_buffer=4096)
        for chunk in chunks:
            loader.feed(chunk)
        check(loader.finish().emissions == loaded.emissions, f'[{name}] loader 路径一致')


def test_utf8_escape_exponent_cuts_on_chinese_model():
    zh = (
        Record('C01', '深度2米，含红色黏土。', (Span(0, 4, 'DEPTH'), Span(5, 10, 'MATERIAL'))),
        Record('C02', '深度4米，含粗砾石。', (Span(0, 4, 'DEPTH'), Span(5, 9, 'MATERIAL'))),
        Record('C03', '深度7米，含灰色粉砂。', (Span(0, 4, 'DEPTH'), Span(5, 10, 'MATERIAL'))),
        Record('C04', '岩芯描述：无取样记录。'),
    )
    model = train(zh)
    payload = {'version': 1, 'tags': list(model.tags),
               'emissions': [[k[0], k[1], v] for k, v in sorted(model.emissions.items())],
               'edges': [[k[0], k[1], v] for k, v in sorted(model.edges.items())]}
    for label, data in (
        ('escape', json.dumps(payload, separators=(',', ':'), ensure_ascii=True).encode()),
        ('utf8', json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode()),
    ):
        texts = ('深度9米，含红色黏土。', '深度12米，含灰色粉砂。')
        expected = signature(model, texts)
        for name, chunks in adversarial_chunks(data):
            loaded = load_chunks(chunks, max_buffer=8192)
            check(loaded.emissions == model.emissions and loaded.tags == model.tags,
                  f'[{label}/{name}] 中文特征权重一致')
            check(signature(loaded, texts) == expected, f'[{label}/{name}] 中文叙述抽取一致')
    # 手工指数权重在指数中间被切开
    exp_doc = (b'{"version":1,"tags":["O"],"emissions":[["O","bias",1.5e-3]],"edges":[]}')
    for name, chunks in adversarial_chunks(exp_doc):
        got = load_chunks(chunks)
        check(got.emissions[('O', 'bias')] == 1.5e-3, f'[exponent/{name}] 指数解析一致')


def test_top_level_field_order():
    doc = {
        'version': 1,
        'tags': ['O', 'B-D', 'I-D'],
        'emissions': [['O', 'bias', 0.5], ['B-D', 'w', 1.25e-3]],
        'edges': [['<START>', 'O', 0.1], ['O', 'B-D', 0.2],
                  ['B-D', 'I-D', 0.3], ['B-D', '<END>', 0.4], ['O', '<END>', 0.5]],
    }
    import itertools
    canonical = loads(json.dumps(doc, separators=(',', ':')))
    for perm in itertools.permutations(doc.keys()):
        reordered = {k: doc[k] for k in perm}
        text = json.dumps(reordered, separators=(',', ':'))
        got = loads(text)
        check(got.tags == canonical.tags and got.emissions == canonical.emissions
              and got.edges == canonical.edges, f'字段顺序 {perm} 可加载且一致')


def test_rejections_chunk_invariant():
    base = json.dumps({
        'version': 1,
        'tags': ['O', 'B-DEPTH', 'I-DEPTH', 'B-MATERIAL', 'I-MATERIAL'],
        'emissions': [['O', 'bias', 0.5]],
        'edges': [['<START>', 'O', 0.1], ['O', 'B-DEPTH', 0.2],
                  ['B-DEPTH', 'I-DEPTH', 0.3], ['O', 'B-MATERIAL', 0.4],
                  ['B-MATERIAL', 'I-MATERIAL', 0.5], ['B-MATERIAL', '<END>', 0.6],
                  ['O', '<END>', 0.7]],
    }, separators=(',', ':')).encode()

    cases = [
        ('duplicate_weight',
         b'{"version":1,"tags":["O","B-D","I-D"],"emissions":[["O","a",1],["O","a",2]],"edges":[]}',
         'duplicate_weight', None),
        ('illegal_transition',
         b'{"version":1,"tags":["O","B-D","I-D","B-M","I-M"],"emissions":[["O","b",0.1]],"edges":[["B-D","I-M",0.9]]}',
         'illegal_transition', None),
        ('trailing_content', base + b'@@TAIL', 'trailing_content', len(base)),
        ('invalid_utf8',
         b'{"version":1,"tags":["O"],"emissions":[],"edges":[],"note":"\xe4\xb8"}',
         'invalid_utf8', None),
        ('unterminated', b'{"version":1,"tags":["O"]', 'unterminated_document', None),
        ('truncated', base[:len(base) // 2], 'unterminated_document', None),
    ]
    for label, raw, category, offset in cases:
        # 计算约定位置（语义错误指向首个出错词项首字节）
        expected_offset = offset
        if label == 'duplicate_weight':
            # 两行键相同 ("O","a")、值不同；错误位置是第二行左键的开引号
            row_prefix = b'["O","a"'
            first = raw.index(row_prefix)
            second = raw.index(row_prefix, first + 1)
            expected_offset = second + 1
        elif label == 'illegal_transition':
            expected_offset = raw.index(b'["B-D","I-M"') + 1
        elif label == 'invalid_utf8':
            expected_offset = raw.index(b'\xe4')
        elif label in ('unterminated', 'truncated'):
            expected_offset = len(raw)
        batch = expect_error(lambda: loads(raw), category, expected_offset)
        if batch is None:
            continue
        for name, chunks in adversarial_chunks(raw):
            err = None
            try:
                load_chunks(chunks, max_buffer=4096)
            except ModelLoadError as exc:
                err = exc
            check(err is not None, f'[{label}/{name}] 被拒收')
            if err is not None:
                check(err.category == category, f'[{label}/{name}] 类别一致')
                check(err.offset == expected_offset,
                      f'[{label}/{name}] 位置 {err.offset} == {expected_offset}')
                check(err.category == {
                    'duplicate_weight': '重复权重',
                    'illegal_transition': '非法转移',
                    'trailing_content': '额外尾随内容',
                    'invalid_utf8': '不完整字符',
                    'unterminated_document': '未闭合文档',
                }[category], f'[{label}/{name}] 中文类别名可比较')


def test_buffer_limit():
    long_item = (b'{"version":1,"tags":["O"],"emissions":[],"edges":[],'
                 b'"note":"' + b'x' * 4096 + b'"}')
    for name, chunks in adversarial_chunks(long_item):
        try:
            load_chunks(chunks, max_buffer=64)
            check(False, f'[long/{name}] 应触发缓冲超限')
        except BufferLimitError as exc:
            check(exc.category == 'buffer_limit', f'[long/{name}] 超限类别')
            check(exc.offset == long_item.index(b'"x'), f'[long/{name}] 超长单项起点稳定')
        except ModelLoadError:
            check(False, f'[long/{name}] 应抛 BufferLimitError')
    # 正常模型在合理上限下任意分块可加载
    model = train(sample_records())
    raw = dumps(model).encode()
    for name, chunks in adversarial_chunks(raw):
        loaded = load_chunks(chunks, max_buffer=512)
        check(loaded.emissions == model.emissions, f'[ok-buffer/{name}] 上限内加载')


def test_atomic_swap_and_old_model_fallback():
    old = train(sample_records()[:3], epochs=6, seed=11)
    new = train(sample_records())
    old_text = 'Depth 2 m contains red clay.'
    old_sig = signature(old, [old_text])[0]

    extractor = WellExtractor(old)
    slot = ModelSlot(old)
    check(extractor.model is old and slot.model is old, '初始现役模型为旧模型')

    # 流未结束
    session = extractor.begin_update(max_buffer=4096)
    raw_new = dumps(new).encode()
    chunks = list(adversarial_chunks(raw_new))[1][1]  # bytewise
    for chunk in chunks[: len(chunks) // 2]:
        session.feed(chunk)
    check(signature(extractor.model, [old_text])[0] == old_sig, '流未结束：旧记录仍来自旧模型')
    check(extractor.generation == 0, '流未结束：版本号不变')
    session.abort()
    check(signature(extractor.model, [old_text])[0] == old_sig, '中止后：旧模型继续')

    # 加载失败
    try:
        extractor.update_from_chunks([raw_new + b'TRAIL'], max_buffer=4096)
        check(False, '尾随内容必须使更换失败')
    except ModelLoadError as exc:
        check(exc.category == 'trailing_content', '失败原因是尾随内容')
    check(extractor.model is old and extractor.generation == 0, '失败后：仍是旧模型')
    check(signature(extractor.model, [old_text])[0] == old_sig, '失败后复推旧记录结果不变')
    try:
        bad_dup_chunks = list(adversarial_chunks(
            b'{"version":1,"tags":["O"],"emissions":[["O","a",1],["O","a",2]],"edges":[]}'))
        slot.load_chunks(bad_dup_chunks[1][1], max_buffer=4096)
        check(False, '重复权重必须使 slot 更换失败')
    except ModelLoadError:
        pass
    check(slot.model is old and signature(slot.model, [old_text])[0] == old_sig,
          'slot 失败后旧模型服务不变')

    # 完整合法交付 -> 原子启用
    candidate = extractor.update_from_chunks(
        list(adversarial_chunks(raw_new))[-1][1], max_buffer=4096)
    check(extractor.model is candidate and extractor.generation == 1, '成功后原子启用新模型')
    check(signature(extractor.model, ['Depth 9 m contains red clay.'])
          == signature(new, ['Depth 9 m contains red clay.']), '新模型抽取结果正确')


def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    for name, fn in tests:
        print(f'-- {name}')
        fn()
    print(f'\nTEST FUNCTIONS={len(tests)} CHECKS={_CHECKS} FAILURES={len(_FAILURES)}')
    if _FAILURES:
        for item in _FAILURES:
            print(' -', item)
        return 1
    print('ALL STREAMING TESTS PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(_run_all())
