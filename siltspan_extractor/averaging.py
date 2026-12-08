"""惰性累加结构化训练期间的权重总量。"""

from collections import defaultdict

class AveragedWeights:
    def __init__(self):
        self.live = defaultdict(float)
        self.total = defaultdict(float)
        self.last = defaultdict(int)

    def update(self, key, delta, step):
        self.total[key] += (step - self.last[key]) * self.live[key]
        self.last[key] = step
        self.live[key] += delta

    def average(self, steps):
        result = {}
        for key, value in self.live.items():
            average = (self.total[key] + (steps - self.last[key]) * value) / steps
            if average:
                result[key] = average
        return result

    def snapshot(self):
        """导出可 JSON 序列化的完整权重状态。"""
        keys = sorted(self.live, key=lambda key: (key[0], key[1]))
        return {
            'keys': [[left, right] for left, right in keys],
            'live': [self.live[key] for key in keys],
            'total': [self.total[key] for key in keys],
            'last': [self.last[key] for key in keys],
        }

    @classmethod
    def restore(cls, snapshot):
        """由 snapshot 重建与中断前完全一致的权重累加器。"""
        weights = cls()
        keys = snapshot.get('keys')
        live = snapshot.get('live')
        total = snapshot.get('total')
        last = snapshot.get('last')
        if not isinstance(keys, list) or not isinstance(live, list) or not isinstance(total, list) \
                or not isinstance(last, list) or not (len(keys) == len(live) == len(total) == len(last)):
            raise ValueError('权重快照结构不完整')
        for row, live_value, total_value, last_step in zip(keys, live, total, last, strict=True):
            if not isinstance(row, list) or len(row) != 2 or not all(isinstance(part, str) for part in row):
                raise ValueError('权重快照键非法')
            if type(live_value) not in (int, float) or type(total_value) not in (int, float) \
                    or type(last_step) is not int:
                raise ValueError('权重快照值非法')
            key = tuple(row)
            weights.live[key] = float(live_value)
            weights.total[key] = float(total_value)
            weights.last[key] = last_step
        return weights
