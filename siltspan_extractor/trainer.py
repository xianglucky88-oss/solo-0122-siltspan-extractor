"""在可复现样本随机顺序上训练平均结构化感知机。"""

from random import Random
from .averaging import AveragedWeights
from .edge_update import update_edges
from .emission_update import update_emissions
from .label_vocab import vocabulary
from .model import SequenceModel
from .sequences import prepare

def train(records, epochs=10, seed=71):
    records = tuple(records)
    if type(epochs) is not int or epochs < 1 or len({r.key for r in records}) != len(records):
        raise ValueError('训练轮次或记录编号非法')
    tags = vocabulary(records)
    sequences = [prepare(record) for record in records]
    emissions = AveragedWeights()
    edges = AveragedWeights()
    live = SequenceModel(tags, emissions.live, edges.live)
    random = Random(seed)
    step = 0
    for _ in range(epochs):
        random.shuffle(sequences)
        for sequence in sequences:
            decoded = live.predict(sequence.rows)
            update_emissions(emissions, sequence.rows, sequence.tags, decoded, step)
            update_edges(edges, sequence.tags, decoded, step)
            step += 1
    return SequenceModel(tags, emissions.average(step), edges.average(step))
