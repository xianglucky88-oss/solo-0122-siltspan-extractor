"""在可复现样本随机顺序上训练平均结构化感知机，支持跨进程保存与续跑。

训练状态以“逐条记录确认”为边界：只有处理完一条记录后才允许保存进度。
调用方可查询的最近一次已确认进度可能早于进程内已经处理过的记录，恢复时一律
以检查点中的已确认边界为准，进程内未确认的部分会在同一随机顺序上重新处理。
"""

from random import Random

from .averaging import AveragedWeights
from .checkpoint import (
    TrainingMismatch,
    build_checkpoint,
    corpus_fingerprint,
    load_checkpoint,
    save_checkpoint,
)
from .edge_update import update_edges
from .emission_update import update_emissions
from .label_vocab import vocabulary
from .model import SequenceModel
from .sequences import prepare


def _validate_records(records):
    records = tuple(records)
    if not records or len({r.key for r in records}) != len(records):
        raise ValueError('训练记录编号非法或存在重复')
    return records


def _validate_config(epochs, seed):
    if type(epochs) is not int or epochs < 1:
        raise ValueError('训练轮次非法')
    if type(seed) is not int:
        raise ValueError('训练种子非法')


class TrainingRun:
    """一次可暂停、可在新进程中恢复的训练任务。

    每个实例始终位于某个已确认边界上；:meth:`advance` 推进若干条记录，
    :meth:`save` 只持久化已经确认的边界状态。
    """

    def __init__(self, state, sequences, fingerprint):
        self._epochs = state['config']['epochs']
        self._seed = state['config']['seed']
        self._fingerprint = fingerprint
        self._tags = state['tags']
        self._emissions = state['emissions']
        self._edges = state['edges']
        self._random = state['random']
        self._epoch = state['epoch']
        self._index = state['index']
        self._step = state['step']
        self._updated_samples = state['updated_samples']
        self._order = list(state['order'])
        self._sequences = sequences
        self._live = SequenceModel(self._tags, self._emissions.live, self._edges.live)

    @classmethod
    def start(cls, records, epochs=10, seed=71):
        """从零开始一次训练任务，状态位于第一条记录之前的边界。"""
        _validate_config(epochs, seed)
        records = _validate_records(records)
        tags = vocabulary(records)
        sequences = [prepare(record) for record in records]
        random = Random(seed)
        size = len(sequences)
        order = [tuple(range(size)) for _ in range(epochs)]
        state = {
            'config': {'epochs': epochs, 'seed': seed,
                       'corpus_fingerprint': corpus_fingerprint(records)},
            'tags': tags,
            'emissions': AveragedWeights(),
            'edges': AveragedWeights(),
            'random': random,
            'epoch': 0,
            'index': 0,
            'step': 0,
            'updated_samples': 0,
            'order': tuple(order),
        }
        return cls(state, sequences, state['config']['corpus_fingerprint'])

    @classmethod
    def resume(cls, records, checkpoint_path, *, epochs=None, seed=None):
        """从检查点恢复训练；继续前严格核对语料与配置。"""
        if epochs is not None and (type(epochs) is not int or epochs < 1):
            raise ValueError('训练轮次非法')
        if seed is not None and type(seed) is not int:
            raise ValueError('训练种子非法')
        records = _validate_records(records)
        saved = load_checkpoint(checkpoint_path)
        cls._verify(saved, records, epochs, seed)
        sequences = [prepare(record) for record in records]
        if len(sequences) != len(saved['order'][0]):
            raise TrainingMismatch('记录数量与已保存任务不一致',
                                   f'当前 {len(sequences)} 条，已保存 {len(saved["order"][0])} 条')
        if vocabulary(records) != saved['tags']:
            raise TrainingMismatch('标注类别集合与已保存任务不一致')
        return cls(saved, sequences, saved['config']['corpus_fingerprint'])

    @staticmethod
    def _verify(saved, records, epochs, seed):
        fingerprint = corpus_fingerprint(records)
        if fingerprint != saved['config']['corpus_fingerprint']:
            raise TrainingMismatch('语料顺序、原文或标注与已保存任务不一致', '记录指纹不同')
        if epochs is not None and epochs != saved['config']['epochs']:
            raise TrainingMismatch('训练轮次配置与已保存任务不一致',
                                   f'当前 {epochs}，已保存 {saved["config"]["epochs"]}')
        if seed is not None and seed != saved['config']['seed']:
            raise TrainingMismatch('训练种子与已保存任务不一致',
                                   f'当前 {seed}，已保存 {saved["config"]["seed"]}')

    @property
    def processed(self):
        """已确认边界处的累计处理记录数。"""
        return self._step

    @property
    def updated_samples(self):
        """已确认边界处引发过权重变化的记录计数。"""
        return self._updated_samples

    @property
    def epoch(self):
        return self._epoch

    @property
    def index_in_epoch(self):
        return self._index

    @property
    def finished(self):
        return self._epoch >= self._epochs

    def confirmed_order(self):
        """返回每次可查询的已确认样本编号顺序（不中断对照的前缀）。"""
        keys = self._sequence_keys()
        result = []
        for epoch in range(self._epoch):
            result.extend(keys[position] for position in self._order[epoch])
        if self._epoch < self._epochs:
            result.extend(keys[position] for position in self._order[self._epoch][:self._index])
        return tuple(result)

    def _sequence_keys(self):
        return tuple(sequence.key for sequence in self._sequences)

    def progress(self):
        """供调用方查询的最近一次已确认进度快照。"""
        return {
            'epoch': self._epoch,
            'index': self._index,
            'processed': self._step,
            'total': self._epochs * len(self._sequences),
            'updated_samples': self._updated_samples,
            'finished': self.finished,
            'confirmed_order': self.confirmed_order(),
        }

    def _checkpoint(self):
        return build_checkpoint(
            tags=self._tags, emissions=self._emissions, edges=self._edges, random=self._random,
            epoch=self._epoch, index=self._index, step=self._step,
            updated_samples=self._updated_samples, epochs=self._epochs, seed=self._seed,
            fingerprint=self._fingerprint, order=tuple(self._order))

    def save(self, path):
        """在当前已确认边界原子写入检查点。"""
        return save_checkpoint(path, self._checkpoint())

    def advance(self, max_samples=None):
        """从当前已确认边界继续处理记录，返回本次新确认的记录编号序列。

        ``max_samples`` 限制本次调用处理的记录数；恢复前后可使用不同的批大小。
        不传则一直推进到训练完成。
        """
        if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
            raise ValueError('批大小必须为正整数')
        processed_now = []
        size = len(self._sequences)
        budget = max_samples
        while not self.finished and (budget is None or budget > 0):
            if self._index == 0:
                epoch_order = list(range(size))
                self._random.shuffle(epoch_order)
                self._order[self._epoch] = tuple(epoch_order)
            position = self._order[self._epoch][self._index]
            sequence = self._sequences[position]
            decoded = self._live.predict(sequence.rows)
            update_emissions(self._emissions, sequence.rows, sequence.tags, decoded, self._step)
            update_edges(self._edges, sequence.tags, decoded, self._step)
            if sequence.tags != decoded:
                self._updated_samples += 1
            self._index += 1
            self._step += 1
            processed_now.append(self._sequence_keys()[position])
            if budget is not None:
                budget -= 1
            if self._index == size:
                self._epoch += 1
                self._index = 0
        return tuple(processed_now)

    def finish(self):
        """推进到全部轮次结束并返回训练好的平均模型。"""
        self.advance()
        return self.model()

    def model(self):
        """按当前已确认边界导出用于预测的平均模型。"""
        if self._step == 0:
            raise ValueError('尚未确认任何训练记录，模型进度不足')
        return SequenceModel(self._tags, self._emissions.average(self._step),
                             self._edges.average(self._step))


def checkpoint_progress(path):
    """不恢复训练，仅读取检查点中可查询的已确认进度。"""
    saved = load_checkpoint(path)
    total = len(saved['order'][0])
    return {
        'epoch': saved['epoch'],
        'index': saved['index'],
        'processed': saved['step'],
        'total': saved['config']['epochs'] * total,
        'updated_samples': saved['updated_samples'],
        'finished': saved['epoch'] >= saved['config']['epochs'],
    }


def train(records, epochs=10, seed=71):
    """不间断训练到结束，返回平均结构化感知机模型（与历史行为一致）。"""
    return TrainingRun.start(records, epochs=epochs, seed=seed).finish()
