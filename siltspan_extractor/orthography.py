"""提取词形与压缩后的字符类型模式。"""

from itertools import groupby
import unicodedata

def fold(word):
    return unicodedata.normalize('NFKC', word).casefold()

def shape(word):
    marks = ('9' if char.isdigit() else 'X' if char.isupper() else 'x' if char.isalpha() else char for char in word)
    return ''.join(mark for mark, _ in groupby(marks))
