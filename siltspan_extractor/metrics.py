"""提供精确跨度计数对应的 P、R 和 F1。"""

def measures(found, expected, matched):
    precision = matched / found if found else 0.0
    recall = matched / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'matched': matched, 'found': found, 'expected': expected, 'precision': precision,
            'recall': recall, 'f1': f1}
