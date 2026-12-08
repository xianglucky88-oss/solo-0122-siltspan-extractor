"""验证带类别的半开原文实体跨度。"""

from dataclasses import dataclass
import re

KIND = re.compile(r'[A-Z][A-Z0-9_]*\Z')

@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    kind: str

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError('实体字符范围非法')
        if not KIND.fullmatch(self.kind):
            raise ValueError('未知格式的实体类别')
