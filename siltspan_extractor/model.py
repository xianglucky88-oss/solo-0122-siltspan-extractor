"""封装已训练标签、发射权重和相邻标记权重。"""

from dataclasses import dataclass
from .viterbi import decode

@dataclass(frozen=True)
class SequenceModel:
    tags: tuple[str, ...]
    emissions: dict
    edges: dict

    def predict(self, rows):
        return decode(rows, self.tags, self.emissions, self.edges)
