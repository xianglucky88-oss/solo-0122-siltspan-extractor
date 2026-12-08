"""提取短词在不同长度下的头尾特征。"""

def affixes(term, lengths=(2, 3)):
    result = []
    for length in lengths:
        if len(term) >= length:
            result.extend(('prefix=' + term[:length], 'suffix=' + term[-length:]))
    return tuple(result)
