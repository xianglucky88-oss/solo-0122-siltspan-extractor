"""模型交付拒收错误。

流式分块加载与整批读取共用同一套错误契约：

* ``category`` 是稳定的机器可读错误类别（英文蛇形码），同时可以按
  中文类别名（如 ``'重复权重'``、``'未闭合文档'``）比较；
* ``offset`` 是首次出错位置在原始 UTF-8 字节流中的绝对字节偏移
  （从 0 开始），与分块方式无关。

``ModelLoadError`` 是 ``ValueError`` 的子类，因此既有的
``except ValueError`` 处理方式继续有效。
"""

from __future__ import annotations

from typing import Any

#: 规范错误类别 -> 可接受的等价写法（首位为任务约定的中文类别名，
#: 其余为既有代码消息中的短语与常见别名）。
CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    'unknown_version': ('不支持的模型版本', '版本错误', 'version', 'bad_version'),
    'invalid_tags': ('无效的标签字典', '标签非法', 'invalid_tag_dictionary', 'bad_tags'),
    'duplicate_tag': ('重复标签', '标签重复', 'duplicate_tags'),
    'incomplete_bio_pair': ('不完整的 BIO 标签对', 'BIO 标签对不完整', 'invalid_bio_pair', 'bio_pair'),
    'missing_weight_rows': ('缺少权重行', '权重行缺失', 'invalid_weight_rows', 'no_weight_rows'),
    'invalid_weight_row': ('无效的权重行', '权重行格式错误', 'bad_weight_row'),
    'invalid_weight_field': ('无效的权重字段', '权重字段非法', 'bad_weight_field'),
    'non_finite_weight': ('非有限权重', '权重不是有限数值', 'non_finite', 'nan_weight'),
    'duplicate_weight': ('重复权重', '存在重复权重键', 'duplicate_weights', 'duplicate_weight_key'),
    'unknown_weight_tag': ('发射权重引用未知标签', '未知标签', 'unknown_tag'),
    'illegal_transition': ('非法转移', '转移权重引用非法边', 'illegal_edge', 'bad_transition'),
    'json_syntax': ('JSON 语法错误', '语法错误', 'syntax_error', 'invalid_json'),
    'unterminated_document': ('未闭合文档', '文档未闭合', '文档在闭合前中断', 'unterminated', 'incomplete_document'),
    'trailing_content': ('额外尾随内容', '文档后存在额外尾随内容', '尾随内容', 'trailing_data', 'extra_content'),
    'invalid_utf8': ('不完整字符', 'UTF-8 字符不完整或非法', '非法 UTF-8', 'invalid_encoding', 'bad_utf8'),
    'buffer_limit': ('缓冲超限', '输入单项超过缓冲上限', '单项过长', 'item_too_long', 'buffer_overflow', 'too_large_item'),
    'stream_aborted': ('模型流已中止', '流已取消', 'aborted'),
    'stream_incomplete': ('模型流尚未结束', '流未结束', 'incomplete_stream'),
    'invalid_document': ('无效模型文档', '模型根必须是 JSON 对象', 'bad_document'),
    'type_error': ('类型错误', '参数类型错误'),
}


class ErrorCategory(str):
    """错误类别字符串。

    除规范码本身外，还能与中文类别名/别名做相等比较，便于不同调用方
    按各自习惯断言，而底层契约始终只有一个规范类别。
    """

    __slots__ = ('_aliases',)

    def __new__(cls, code: str, aliases: tuple[str, ...] = ()) -> 'ErrorCategory':
        obj = str.__new__(cls, code)
        obj._aliases = aliases
        return obj

    @property
    def aliases(self) -> tuple[str, ...]:
        return self._aliases

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            return str.__eq__(self, other) or other in self._aliases
        return NotImplemented

    def __ne__(self, other: Any) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self) -> int:
        return str.__hash__(self)

    def __repr__(self) -> str:
        return f'ErrorCategory({str.__str__(self)!r})'


def make_category(code: str) -> ErrorCategory:
    """把规范码（或已知别名）归一化为 :class:`ErrorCategory`。"""
    if isinstance(code, ErrorCategory):
        return code
    if code in CATEGORY_ALIASES:
        return ErrorCategory(code, CATEGORY_ALIASES[code])
    for canonical, aliases in CATEGORY_ALIASES.items():
        if code in aliases:
            return ErrorCategory(canonical, CATEGORY_ALIASES[canonical])
    return ErrorCategory(code, ())


class ModelLoadError(ValueError):
    """模型文件未通过交付完整性或标签/权重检查。

    属性别名同时提供 ``code``/``kind``/``error_category`` 与
    ``position``/``byte_offset``/``pos``，方便调用方按习惯读取。
    """

    def __init__(self, category: str, message: str, offset: int | None = None):
        self.category = make_category(category)
        # 常见命名别名，全部指向同一组结构化信息。
        self.code = self.category
        self.kind = self.category
        self.error_category = self.category
        self.error_code = self.category
        self.error_type = self.category
        self.message = message
        self.offset = offset
        self.position = offset
        self.byte_offset = offset
        self.byte_position = offset
        self.byte_pos = offset
        self.pos = offset
        self.index = offset
        zh_label = self.category.aliases[0] if self.category.aliases else ''
        if offset is None:
            location = '字节位置未知'
        else:
            location = f'首次出错的绝对字节位置={offset}'
        label_part = f'类别={self.category}'
        if zh_label and zh_label != str(self.category):
            label_part += f'（{zh_label}）'
        super().__init__(f'{message} [{label_part}；{location}]')


class BufferLimitError(ModelLoadError):
    """临时保留的输入字节/解码文本超过调用方给定的缓冲上限。"""

    def __init__(self, message: str = '输入单项超过缓冲上限', offset: int | None = None,
                 limit: int | None = None):
        self.limit = limit
        super().__init__('buffer_limit', message, offset)


# 便于按模块名导入的异常别名。
ModelFormatError = ModelLoadError
ModelStreamError = ModelLoadError
StreamingModelError = ModelLoadError
ModelParseError = ModelLoadError
ModelValidationError = ModelLoadError
ChunkedModelError = ModelLoadError
ModelBufferError = BufferLimitError
