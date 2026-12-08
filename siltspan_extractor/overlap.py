"""测量抽取范围和真实范围的字符交集。"""

def intersect(left, right):
    return max(0, min(left.end, right.end) - max(left.start, right.start))
