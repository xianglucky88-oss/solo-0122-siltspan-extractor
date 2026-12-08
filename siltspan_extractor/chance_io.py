"""偶然命中对照的 JSON 输入装载与命令行入口。

输入文件结构：

.. code-block:: json

    {
      "records": [
        {
          "well": "W1",
          "record_id": "R1",
          "text": "Depth 2 m ...",
          "fields": [{"start": 0, "end": 5, "kind": "HEADER"}],
          "gold": [{"start": 6, "end": 9, "kind": "DEPTH"}],
          "predicted": [{"start": 6, "end": 9, "kind": "DEPTH"}]
        }
      ]
    }

坐标均为全文半开字符区间；字段必须连续且唯一覆盖全部词项，同类型字段可
重复出现。
"""

import argparse
import json

from .chance import Field, analyze_record, chance_report
from .span import Span


def _require(mapping, key, record_identity):
    if key not in mapping:
        raise ValueError(f'{record_identity} 缺少字段 {key}')
    return mapping[key]


def _spans(items, record_identity, key):
    result = []
    for item in items:
        try:
            result.append(Span(int(item['start']), int(item['end']), str(item['kind'])))
        except (KeyError, TypeError) as error:
            raise ValueError(f'{record_identity} 的 {key} 条目结构非法') from error
    return tuple(result)


def load_sample(mapping):
    """把一条 JSON 样本转换为 :class:`RecordChance`。"""

    if not isinstance(mapping, dict):
        raise ValueError('样本必须是 JSON 对象')
    well = str(_require(mapping, 'well', '样本'))
    record_id = str(_require(mapping, 'record_id', f'井 {well} 的样本'))
    identity = f'{well}/{record_id}'
    text = str(_require(mapping, 'text', identity))
    raw_fields = _require(mapping, 'fields', identity)
    try:
        fields = tuple(
            Field(int(item['start']), int(item['end']), str(item['kind']))
            for item in raw_fields
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f'{identity} 的 fields 条目结构非法') from error
    gold = _spans(mapping.get('gold', ()), identity, 'gold')
    predicted = _spans(mapping.get('predicted', ()), identity, 'predicted')
    return analyze_record(well, record_id, text, fields, gold, predicted)


def load_input(payload):
    """装载整批 JSON 并返回 :class:`BatchChance`。"""

    if isinstance(payload, dict):
        items = payload.get('records', ())
    else:
        items = payload
    return chance_report(tuple(load_sample(item) for item in items))


def main(argv=None):
    parser = argparse.ArgumentParser(description='钻孔抽取的偶然命中对照')
    parser.add_argument('input', help='整批样本 JSON 文件路径')
    parser.add_argument('--output', help='输出 JSON 路径，缺省写到标准输出')
    args = parser.parse_args(argv)
    with open(args.input, encoding='utf-8') as handle:
        payload = json.load(handle)
    report = load_input(payload).to_dict()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(rendered)
    else:
        print(rendered)
    return 0 if report['valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
