"""读取和写出具有严格标签图的 JSON 推断参数。"""

import json
from .model import SequenceModel
from .span import KIND
from .transitions import END, START, allowed
from .weight_format import encode, decode

def dumps(model):
    return json.dumps({'version': 1, 'tags': model.tags, 'emissions': encode(model.emissions),
                       'edges': encode(model.edges)}, separators=(',', ':'), allow_nan=False)

def loads(text):
    data = json.loads(text)
    if not isinstance(data, dict) or data.get('version') != 1:
        raise ValueError('不支持的模型版本')
    tags = data.get('tags')
    if not isinstance(tags, list) or not tags or tags[0] != 'O' or not all(isinstance(tag, str) for tag in tags):
        raise ValueError('无效的标签字典')
    tagset = set(tags)
    if len(tags) != len(tagset):
        raise ValueError('重复标签')
    for tag in tags[1:]:
        if tag[:2] not in ('B-', 'I-') or not KIND.fullmatch(tag[2:]) or not {'B-' + tag[2:], 'I-' + tag[2:]} <= tagset:
            raise ValueError('不完整的 BIO 标签对')
    if not isinstance(data.get('emissions'), list) or not isinstance(data.get('edges'), list):
        raise ValueError('缺少权重行')
    emissions, edges = decode(data['emissions']), decode(data['edges'])
    if any(tag not in tagset for tag, _ in emissions):
        raise ValueError('发射权重引用未知标签')
    if any(left not in tagset | {START} or right not in tagset | {END} or not allowed(left, right)
           for left, right in edges):
        raise ValueError('转移权重引用非法边')
    return SequenceModel(tuple(tags), emissions, edges)
