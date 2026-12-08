"""切分地质记录词项并保留 Unicode 字符范围。"""

from dataclasses import dataclass
import re

TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)?|[^\W\d_]+(?:[-’'][^\W\d_]+)*|[^\s]", re.UNICODE)

@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int

def tokenize(text):
    return tuple(Token(match[0], match.start(), match.end()) for match in TOKEN.finditer(text))
