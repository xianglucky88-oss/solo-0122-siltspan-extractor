"""执行 BIO 初始化和连续实体的合法性约束。"""

START = '<START>'
END = '<END>'

def allowed(previous, current):
    if current == START or previous == END:
        return False
    if current.startswith('I-'):
        return previous in ('B-' + current[2:], current)
    return True

def predecessors(tags):
    return {tag: tuple(previous for previous in tags if allowed(previous, tag)) for tag in tags}
