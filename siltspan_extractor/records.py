"""绑定钻孔记录身份、正文、独立标注集合与已审核字符范围。"""

from dataclasses import dataclass
from .review import normalize_ranges, span_status


@dataclass(frozen=True)
class Record:
    key: str
    text: str
    spans: tuple = ()
    # 空元组表示整条叙述都已审核（兼容既有记录）；否则为已审核的半开字符区间。
    reviewed_ranges: tuple = ()

    def __post_init__(self):
        if not self.key.strip() or not self.text.strip():
            raise ValueError('记录需要编号和正文')
        last = 0
        for span in sorted(self.spans):
            if span.start < last or span.end > len(self.text):
                raise ValueError('存在重叠或越界实体')
            last = span.end
        ranges = normalize_ranges(self.reviewed_ranges or None, len(self.text))
        # frozen dataclass 通过 object.__setattr__ 写入归并后的规范区间。
        object.__setattr__(self, 'reviewed_ranges', ranges)
        for span in self.spans:
            if span_status(span, ranges) != 'reviewed':
                raise ValueError('已确认实体必须完整落在已审核字符范围内')
