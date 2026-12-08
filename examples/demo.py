import json
import sys
from dataclasses import asdict
from siltspan_extractor import Record, Span, dumps, evaluate, inspect, loads, predict, train
from siltspan_extractor import CoreRun, reconcile_borehole
from siltspan_extractor import WellExtractor, ModelLoadError, load_chunks


def record(key, text, *entities):
    spans = tuple(Span(text.index(value), text.index(value) + len(value), kind) for value, kind in entities)
    return Record(key, text, spans)


def sample_training():
    return (
        record('B01', 'Depth 2.5 m contains red clay.', ('2.5 m', 'DEPTH'), ('red clay', 'MATERIAL')),
        record('B02', 'Depth 4 m contains coarse gravel.', ('4 m', 'DEPTH'), ('coarse gravel', 'MATERIAL')),
        record('B03', 'Depth 7 m contains gray silt.', ('7 m', 'DEPTH'), ('gray silt', 'MATERIAL')),
        record('B04', 'Core note: no sample recorded.'),
        record('B05', 'Depth 5 m contains wet clay.', ('5 m', 'DEPTH'), ('wet clay', 'MATERIAL')),
        record('B06', 'Core matrix contains fine gravel.', ('fine gravel', 'MATERIAL')),
    )


def ledger_demo(model):
    clay = record('R-31', 'Depth 2 m contains red clay.', ('red clay', 'MATERIAL'))
    gravel = record('R-32', 'Depth 4 m contains coarse gravel.')
    retired_note = record('R-32', 'Depth 4 m contains gray silt.', ('gray silt', 'MATERIAL'))
    unknown = record('R-33', 'Depth 7 m contains braided wash.', ('braided wash', 'MATERIAL'))
    runs = (CoreRun(clay, 'DH-21', 0, 4000, 1, reviewed=True),
            CoreRun(retired_note, 'DH-21', 3200, 7000, 1, reviewed=True),
            CoreRun(gravel, 'DH-21', 3500, 7000, 2),
            CoreRun(unknown, 'DH-21', 7500, 9000, 1, reviewed=True))
    codes = {'red clay': 'CL', 'coarse gravel': 'GR', 'gray silt': 'SI'}
    return asdict(reconcile_borehole(model, runs, borehole='DH-21',
                                    total_depth_mm=9000, material_codes=codes))


def adversarial_chunks(raw: bytes):
    """构造多种突发分块：逐字节、固定小块，以及专切 UTF-8/转义/指数中间的块。"""
    yield 'bytewise', [raw[i:i + 1] for i in range(len(raw))]
    for size in (3, 13, 64):
        yield f'fixed{size}', [raw[i:i + size] for i in range(0, len(raw), size)]
    cuts = set()
    i = 0
    while i < len(raw):
        b = raw[i]
        if b >= 0x80:
            width = {0xE0: 3, 0xF0: 4}.get(b & 0xF0, 2 if b & 0xE0 == 0xC0 else 1)
            cuts.update(i + k for k in range(1, width))
            i += width
            continue
        if b == 0x5C and i + 1 < len(raw) and raw[i + 1] == 0x75:
            cuts.update(i + 2 + k for k in (1, 2, 3))
            i += 6
            continue
        if 0x30 <= b <= 0x39 or b in b'-.':
            j = i
            while j < len(raw) and chr(raw[j]) in '0123456789.eE+-':
                j += 1
            token = raw[i:j]
            if b'e' in token or b'E' in token:
                e = max(token.find(b'e'), token.find(b'E'))
                cuts.add(i + e + 1)
            i = j
            continue
        i += 1
    boundaries = sorted(c for c in cuts if 0 < c < len(raw))
    chunks, prev = [], 0
    for c in boundaries + [len(raw)]:
        chunks.append(raw[prev:c])
        prev = c
    yield 'locus', [c for c in chunks if c]


def extraction_rows(model, text):
    return [asdict(row) for row in predict(model, text)]


def stream_demo():
    old_model = train(sample_training()[:3], epochs=6, seed=11)
    new_model = train(sample_training())
    raw = dumps(new_model).encode('utf-8')
    text = 'Depth 9 m contains red clay.'
    batch_rows = extraction_rows(loads(raw), text)
    strategies = {}
    for name, chunks in adversarial_chunks(raw):
        loaded = load_chunks(chunks, max_buffer=4096)
        strategies[name] = extraction_rows(loaded, text)
    chunk_invariant = all(rows == batch_rows for rows in strategies.values())

    extractor = WellExtractor(old_model)
    old_record_text = 'Depth 2 m contains red clay.'
    old_rows = extraction_rows(extractor.model, old_record_text)

    # 流只到达一半：旧记录仍由原模型复推。
    session = extractor.begin_update(max_buffer=4096)
    all_chunks = list(adversarial_chunks(raw))[0][1]
    for chunk in all_chunks[:max(1, len(all_chunks) // 2)]:
        session.feed(chunk)
    mid_stream_rows = extraction_rows(extractor.model, old_record_text)
    session.abort()

    # 交付失败（尾随内容）：错误带类别与字节位置，旧模型继续服务。
    bad_error = None
    try:
        load_chunks([raw + b'EXTRA_TRAILING'], max_buffer=4096)
    except ModelLoadError as exc:
        bad_error = {'category': str(exc.category), 'offset': exc.offset}
    failed_rows = extraction_rows(extractor.model, old_record_text)

    # 完整合法交付后才原子启用新模型。
    swapped = extractor.update_from_chunks(list(adversarial_chunks(raw))[-1][1], max_buffer=4096)
    swapped_rows = extraction_rows(extractor.model, text)
    return {
        'batch_extractions': batch_rows,
        'chunk_strategies': {name: rows for name, rows in strategies.items()},
        'chunk_invariant': chunk_invariant,
        'old_record_while_streaming': mid_stream_rows,
        'old_record_after_failure': failed_rows,
        'old_model_fallback_unchanged': mid_stream_rows == old_rows == failed_rows,
        'rejection_sample_trailing': bad_error,
        'swapped_generation': extractor.generation,
        'swapped_model_matches_batch': swapped_rows == batch_rows and swapped is not old_model,
    }


def run(case):
    if case == 'ledger':
        return ledger_demo(train(sample_training()))
    model = train(sample_training())
    item = record('K15', 'Depth 9 m contains red clay.', ('9 m', 'DEPTH'), ('red clay', 'MATERIAL'))
    if case == 'predict':
        return inspect(model, item)
    if case == 'roundtrip':
        raw = dumps(model)
        return {'stable': predict(loads(raw), item.text) == predict(model, item.text), 'json_size': len(raw)}
    if case == 'stream':
        return stream_demo()
    if case == 'report':
        alternative = record('K16', 'Depth 12 m contains gray silt.', ('12 m', 'DEPTH'), ('silt', 'MATERIAL'))
        return evaluate(model, (item, alternative))
    raise ValueError(f'未知演示 {case}')


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=2))
