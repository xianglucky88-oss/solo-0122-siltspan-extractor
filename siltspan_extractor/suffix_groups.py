"""为诊断记录按词项首尾位置检查标注粒度。"""

def boundary_groups(tokens, extractions):
    starts = {token.start: index for index, token in enumerate(tokens)}
    ends = {token.end: index for index, token in enumerate(tokens)}
    groups = {}
    for extraction in extractions:
        if extraction.start not in starts or extraction.end not in ends:
            group = 'partial'
        elif starts[extraction.start] == ends[extraction.end]:
            group = 'single'
        else:
            group = 'multi'
        groups.setdefault(group, []).append(extraction)
    return {group: tuple(entries) for group, entries in groups.items()}
