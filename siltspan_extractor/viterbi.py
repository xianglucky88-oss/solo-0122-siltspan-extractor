"""在合法标记转移图上计算确定性的最优完整路径。"""

from .emissions import emissions
from .transitions import START, END, allowed, predecessors

def decode(features, tags, emission_weights, edge_weights):
    if not features:
        return ()
    emit = emissions(features, tags, emission_weights)
    sources = predecessors(tags)
    current = {tag: emit[0][tag] + edge_weights.get((START, tag), 0.0)
               for tag in tags if allowed(START, tag)}
    back = []
    for row in emit[1:]:
        forward, choices = {}, {}
        for tag in tags:
            options = [(current[prior] + edge_weights.get((prior, tag), 0.0), prior)
                       for prior in sources[tag] if prior in current]
            if options:
                value, prior = max(options, key=lambda item: (item[0], item[1] == 'O', item[1]))
                forward[tag] = value + row[tag]
                choices[tag] = prior
        current = forward
        back.append(choices)
    best = max(current, key=lambda tag: (current[tag] + edge_weights.get((tag, END), 0.0), tag == 'O', tag))
    labels = [best]
    for choices in reversed(back):
        labels.append(choices[labels[-1]])
    return tuple(reversed(labels))
