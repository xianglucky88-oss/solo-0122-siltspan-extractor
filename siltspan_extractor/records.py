"""绑定钻孔记录身份、正文与独立标注集合。"""

from dataclasses import dataclass

@dataclass(frozen=True)
class Record:
    key: str
    text: str
    spans: tuple = ()

    def __post_init__(self):
        if not self.key.strip() or not self.text.strip():
            raise ValueError('记录需要编号和正文')
        last = 0
        for span in sorted(self.spans):
            if span.start < last or span.end > len(self.text):
                raise ValueError('存在重叠或越界实体')
            last = span.end
