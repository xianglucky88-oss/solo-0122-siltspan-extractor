"""识别错类、边界偏差、漏检和多检。"""

from .overlap import intersect

def diagnose(predicted, reference):
    used = set()
    results = []
    for found in sorted(predicted):
        candidates = [(intersect(found, expected), j, expected) for j, expected in enumerate(reference)
                      if j not in used and intersect(found, expected)]
        if not candidates:
            results.append(('extra', found, None))
            continue
        _, j, expected = max(candidates, key=lambda item: (item[0], item[2].kind == found.kind, -item[1]))
        used.add(j)
        results.append(('boundary' if expected.kind == found.kind else 'label', found, expected))
    results.extend(('missed', None, span) for j, span in enumerate(reference) if j not in used)
    return tuple(results)
