import json
import os
import sys
import tempfile
from siltspan_extractor import (Record, Span, TrainingRun, TrainingMismatch, dumps, evaluate,
                                inspect, loads, predict, train)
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


def checkpoint_demo():
    """模拟配额到期：分段训练、写检查点、新进程恢复，最终与不间断训练等价。"""
    records = sample_training()
    baseline = train(records, epochs=8, seed=71)
    held_out = record('K17', 'Depth 14 m contains wet clay.', ('14 m', 'DEPTH'), ('wet clay', 'MATERIAL'))
    segments = []
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'training-task.ckpt')
        run = TrainingRun.start(records, epochs=8, seed=71)
        for batch in (3, 5, 2):
            run.advance(batch)
            run.save(path)
            # 下一个进程只拿到检查点文件与同一组带编号记录
            run = TrainingRun.resume(records, path, epochs=8, seed=71)
            segments.append(run.progress().copy())
        resumed_model = run.finish()

        altered = tuple([record('B01', 'Depth 2.5 m contains blue clay.',
                                ('2.5 m', 'DEPTH'), ('blue clay', 'MATERIAL')), *records[1:]])
        try:
            TrainingRun.resume(altered, path, epochs=8, seed=71)
            mismatch = '未检测到不匹配'
        except TrainingMismatch as error:
            mismatch = str(error)

    return {
        'confirmed_segments': segments,
        'processed_order_prefix': segments[-1]['confirmed_order'],
        'weight_parity': (resumed_model.emissions == baseline.emissions
                          and resumed_model.edges == baseline.edges),
        'held_out_prediction_match': predict(resumed_model, held_out.text) == predict(baseline, held_out.text),
        'mismatch_rejected_before_training': mismatch,
    }


def run(case):
    if case == 'ledger':
        return ledger_demo(train(sample_training()))
    if case == 'checkpoint':
        return checkpoint_demo()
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
