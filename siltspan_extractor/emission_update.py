"""在路径分歧位置更新发射特征的结构感知机权重。"""

def update_emissions(params, rows, gold, decoded, step):
    for features, desired, found in zip(rows, gold, decoded, strict=True):
        if desired != found:
            for feature in features:
                params.update((desired, feature), 1, step)
                params.update((found, feature), -1, step)
