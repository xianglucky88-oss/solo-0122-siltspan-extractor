"""转换稀疏权重与带键的可验证数据行。"""

from math import isfinite

def encode(weights):
    return [[left, right, value] for (left, right), value in sorted(weights.items())]

def decode(rows):
    result = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError('无效的权重行')
        left, right, value = row
        if not isinstance(left, str) or not isinstance(right, str) or type(value) not in (int, float) or not isfinite(value):
            raise ValueError('无效的权重字段')
        key = left, right
        if key in result:
            raise ValueError('存在重复权重键')
        result[key] = float(value)
    return result
