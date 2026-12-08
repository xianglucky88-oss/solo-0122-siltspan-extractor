"""求每个位置和标签的稀疏线性发射分值。"""

def emissions(features, tags, weights):
    return tuple({tag: sum(weights.get((tag, feature), 0.0) for feature in row)
                  for tag in tags} for row in features)
