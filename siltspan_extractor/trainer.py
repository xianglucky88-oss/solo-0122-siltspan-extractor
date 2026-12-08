"""在可复现样本随机顺序上训练平均结构化感知机。

未审核词项不产生发射或转移更新；整篇都未审核的记录（没有任何已审核词项）
既不参与随机洗牌，也不进入训练循环，因此把它们加入或移出训练集都不会改变
其余记录的训练顺序、步号或最终权重——原训练结果保持不变。
"""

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
    # 只有含已审核词项的记录才是有效训练样本；整篇未审核记录对训练完全惰性。
    sequences = [sequence for sequence in (prepare(record) for record in records)
                 if sequence.any_reviewed]
    if not sequences:
        raise ValueError('训练至少需要一条含已审核内容的记录')
    tags = vocabulary(records)
    emissions = AveragedWeights()
    edges = AveragedWeights()
    live = SequenceModel(tags, emissions.live, edges.live)
    random = Random(seed)
    step = 0
    for _ in range(epochs):
        random.shuffle(sequences)
        for sequence in sequences:
            decoded = live.predict(sequence.rows)
            mask = sequence.mask or None
            update_emissions(emissions, sequence.rows, sequence.tags, decoded, step, mask)
            update_edges(edges, sequence.tags, decoded, step, mask)
            step += 1
    return SequenceModel(tags, emissions.average(step), edges.average(step))
