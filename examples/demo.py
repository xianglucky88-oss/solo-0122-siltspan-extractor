import json
import sys
from siltspan_extractor import Record, Span, dumps, evaluate, inspect, loads, predict, train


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


def run(case):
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
