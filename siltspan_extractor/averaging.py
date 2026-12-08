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
