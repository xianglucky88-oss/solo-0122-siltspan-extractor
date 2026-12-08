"""训练进度检查点：跨进程保存与恢复可续跑的平均感知机训练状态。

检查点与仅用于推断的旧模型文件（``model_io`` 写出的 version=1 JSON）相互独立。
检查点保存的是逐记录确认边界处的完整训练状态，恢复时先核对语料与配置指纹，
任一决定训练结果的输入与已保存任务不一致都会在继续训练前抛出
:class:`TrainingMismatch`，且不会改动磁盘上原有的可读进度文件。
"""

import hashlib
import json
import os
import tempfile
from random import Random

from .averaging import AveragedWeights

CHECKPOINT_VERSION = 2
CHECKPOINT_KIND = 'siltspan-training-checkpoint'


class TrainingMismatch(Exception):
    """续跑输入与已保存训练任务的语料或配置不一致。"""

    def __init__(self, reason, detail=None):
        self.reason = reason
        self.detail = detail
        message = '训练任务不匹配：' + reason
        if detail:
            message += '（' + detail + '）'
        super().__init__(message)


class ProgressUnavailable(Exception):
    """提供的文件不含可续跑的训练进度，例如只给了旧推断模型。"""


def corpus_fingerprint(records):
    """对带稳定编号的完整标注记录计算确定性指纹。

    语料顺序、记录编号、原文以及标注（类别与字符跨度）任一变化都会改变指纹。
    """
    digest = hashlib.sha256()
    for record in records:
        spans = ';'.join(f'{span.start}:{span.end}:{span.kind}' for span in sorted(record.spans))
        line = f'{record.key}\t{record.text}\t{spans}\n'
        digest.update(line.encode('utf-8'))
    return digest.hexdigest()


def _random_get_state(random):
    version, internal, gauss_next = random.getstate()
    return {'version': version, 'internal': list(internal), 'gauss_next': gauss_next}


def _random_set_state(state):
    if not isinstance(state, dict) or type(state.get('version')) is not int \
            or not isinstance(state.get('internal'), list) or not state['internal'] \
            or not all(type(value) is int for value in state['internal']):
        raise ValueError('随机数状态非法')
    gauss_next = state.get('gauss_next')
    if gauss_next is not None and type(gauss_next) not in (int, float):
        raise ValueError('随机数高斯缓存非法')
    random = Random()
    random.setstate((state['version'], tuple(state['internal']), gauss_next))
    return random


def build_checkpoint(*, tags, emissions, edges, random, epoch, index, step,
                     updated_samples, epochs, seed, fingerprint, order):
    """把训练运行在某条已确认记录边界处的状态组装为可序列化字典。"""
    corpus_size = len(order[0])
    return {
        'kind': CHECKPOINT_KIND,
        'version': CHECKPOINT_VERSION,
        'config': {'epochs': epochs, 'seed': seed, 'corpus_fingerprint': fingerprint},
        'progress': {
            'epoch': epoch,
            'index': index,
            'step': step,
            'processed': epoch * corpus_size + index,
            'updated_samples': updated_samples,
            'order': [list(epoch_order) for epoch_order in order],
        },
        'tags': list(tags),
        'emissions': emissions.snapshot(),
        'edges': edges.snapshot(),
        'random': _random_get_state(random),
    }


def parse_checkpoint(data):
    """校验并解析检查点字典，返回恢复训练所需的完整状态。"""
    if not isinstance(data, dict):
        raise ValueError('检查点不是 JSON 对象')
    if data.get('version') == 1 and data.get('kind') != CHECKPOINT_KIND:
        raise ProgressUnavailable('该文件是仅用于抽取的旧模型，不含训练进度，无法续跑')
    if data.get('kind') != CHECKPOINT_KIND or data.get('version') != CHECKPOINT_VERSION:
        raise ValueError('不支持的检查点版本或文件类型')

    config = data.get('config')
    progress = data.get('progress')
    if not isinstance(config, dict) or not isinstance(progress, dict):
        raise ValueError('检查点缺少配置或进度段')
    epochs, seed, fingerprint = config.get('epochs'), config.get('seed'), config.get('corpus_fingerprint')
    if type(epochs) is not int or epochs < 1 or type(seed) is not int or not isinstance(fingerprint, str):
        raise ValueError('检查点配置非法')

    order = progress.get('order')
    if not isinstance(order, list) or len(order) != epochs \
            or not all(isinstance(epoch_order, list) and epoch_order for epoch_order in order):
        raise ValueError('检查点样本顺序非法')
    corpus_size = len(order[0])
    if any(len(epoch_order) != corpus_size or any(type(pos) is not int or not 0 <= pos < corpus_size
                                                   for pos in epoch_order)
           or len(set(epoch_order)) != corpus_size for epoch_order in order):
        raise ValueError('检查点样本顺序非法')

    epoch, index, step, updated = (progress.get('epoch'), progress.get('index'),
                                   progress.get('step'), progress.get('updated_samples'))
    if type(epoch) is not int or not 0 <= epoch <= epochs:
        raise ValueError('检查点轮次非法')
    if type(index) is not int or not 0 <= index <= corpus_size:
        raise ValueError('检查点轮内位置非法')
    if type(step) is not int or step != epoch * corpus_size + index or step < 0:
        raise ValueError('检查点累计步数与边界不一致')
    if type(updated) is not int or updated < 0 or updated > step:
        raise ValueError('检查点权重更新计数非法')
    processed = progress.get('processed')
    if processed != step:
        raise ValueError('检查点累计处理数与边界不一致')

    tags = data.get('tags')
    if not isinstance(tags, list) or not tags or len(set(tags)) != len(tags):
        raise ValueError('检查点标签字典非法')

    emissions = AveragedWeights.restore(data.get('emissions'))
    edges = AveragedWeights.restore(data.get('edges'))
    random = _random_set_state(data.get('random'))
    return {
        'config': {'epochs': epochs, 'seed': seed, 'corpus_fingerprint': fingerprint},
        'epoch': epoch,
        'index': index,
        'step': step,
        'updated_samples': updated,
        'order': tuple(tuple(epoch_order) for epoch_order in order),
        'tags': tuple(tags),
        'emissions': emissions,
        'edges': edges,
        'random': random,
    }


def save_checkpoint(path, checkpoint):
    """原子写入可读的 JSON 检查点，失败时保留原有进度文件。"""
    text = json.dumps(checkpoint, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.checkpoint-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return path


def load_checkpoint(path):
    """读取检查点文件；旧推断模型等无进度文件以 ProgressUnavailable 明确拒绝。"""
    with open(path, 'r', encoding='utf-8') as handle:
        text = handle.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError('检查点不是合法 JSON') from error
    return parse_checkpoint(data)
