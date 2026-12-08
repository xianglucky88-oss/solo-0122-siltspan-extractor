import json
import sys
from siltspan_extractor import Record, Span, dumps, evaluate, inspect, loads, predict, train
from dataclasses import asdict
from siltspan_extractor import CoreRun, reconcile_borehole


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


def reviewed(text, fragment, kind):
    start = text.index(fragment)
    return Span(start, start + len(fragment), kind), (start, start + len(fragment))


def review_demo():
    """同一段叙述在三种审核证据下的训练差异，以及部分审核的评估口径。"""
    text = 'Depth 9 m contains dark shale.'
    depth_span, depth_range = reviewed(text, '9 m', 'DEPTH')
    mat_span, mat_range = reviewed(text, 'dark shale', 'MATERIAL')

    unknown = Record('H1', text, (depth_span,), reviewed_ranges=(depth_range,))
    emptied = Record('H1', text, (depth_span,), reviewed_ranges=(depth_range, mat_range))
    confirmed = Record('H1', text, (depth_span, mat_span),
                       reviewed_ranges=(depth_range, mat_range))

    def material_of(model):
        return [asdict(item) for item in predict(model, text) if item.kind == 'MATERIAL']

    base = train(sample_training(), seed=71)
    outcomes = {
        'baseline': material_of(base),
        'material_kept_unknown': material_of(train((*sample_training(), unknown), seed=71)),
        'material_reviewed_empty': material_of(train((*sample_training(), emptied), seed=71)),
        'material_reviewed_known': material_of(train((*sample_training(), confirmed), seed=71)),
    }
    # 只审核深度段：未审核区的预测不进 P/R 分母，跨边界预测单列待复核。
    scoped = evaluate(base, (unknown,))
    return {'held_out_text': text, 'evidence_outcomes': outcomes,
            'scoped_evaluation': {'overall': scoped['overall'], 'review_queue': scoped['review_queue']}}


def run(case):
    if case == 'ledger':
        return ledger_demo(train(sample_training()))
    if case == 'review':
        return review_demo()
    model = train(sample_training())
    item = record('K15', 'Depth 9 m contains red clay.', ('9 m', 'DEPTH'), ('red clay', 'MATERIAL'))
    if case == 'predict':
        return inspect(model, item)
    if case == 'roundtrip':
        raw = dumps(model)
        return {'stable': predict(loads(raw), item.text) == predict(model, item.text), 'json_size': len(raw)}
    if case == 'report':
        alternative = record('K16', 'Depth 12 m contains gray silt.', ('12 m', 'DEPTH'), ('silt', 'MATERIAL'))
        return evaluate(model, (item, alternative))
    raise ValueError(f'未知演示 {case}')


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=2))
