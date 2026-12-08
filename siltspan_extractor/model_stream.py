"""分块到达的 JSON 模型读取、严格校验与原子启用。

模型文件可能来自不可回读的连接，字节块会在任意位置断开，包括：

* 一个多字节 UTF-8 字符的中间；
* 一个字符串转义（如 ``\\u4e2d``）的中间；
* 一个指数数字（如 ``1.5e-3``）的中间。

本模块实现了一个逐字节驱动的增量 JSON 扫描器：

* 跨块只保留当前正在扫描的单个词项原始字节（受 ``max_buffer`` 约束），
  不累积整份文档；模型解析后的标签与权重是结构化结果，不计入该上限；
* 所有错误都携带稳定的规范类别和首次出错的**绝对字节偏移**，
  与整批读取、逐字节读取或任意突发分块无关；
* :class:`StreamingModelLoader.finish` 只有在文档完整且通过全部
  标签图与权重检查后才返回新的 :class:`~siltspan_extractor.model.SequenceModel`；
* :class:`ModelSlot` / :class:`WellExtractor` 只在候选模型完整校验
  通过后原子替换当前模型；流未结束或加载失败时，旧模型继续服务。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from math import isfinite
from typing import Any, BinaryIO, Iterable, Iterator

from .model import SequenceModel
from .model_errors import BufferLimitError, ModelLoadError
from .span import KIND
from .transitions import END, START, allowed

# JSON 空白字节。
_WS = frozenset((0x20, 0x09, 0x0A, 0x0D))
# 数字/标量词项结束后允许重新分派的分隔字节。
_DELIMITERS = frozenset((0x20, 0x09, 0x0A, 0x0D, 0x2C, 0x5D, 0x7D, 0x3A))

_DEFAULT_BUFFER = 1 << 20  # 1 MiB：仅约束加载器临时保留的词项字节

#: 调用方可能使用的缓冲上限参数名，全部归一到 ``max_buffer``。
_BUFFER_ALIAS_KEYS = (
    'buffer_limit', 'max_bytes', 'buffer_size', 'max_buffer_size', 'max_size', 'limit',
)


def resolve_buffer(max_buffer: int | None = None, **kwargs: Any) -> int:
    """把 ``max_buffer`` 及其常见别名归一为一个正整数上限。

    未提供时使用 :data:`_DEFAULT_BUFFER`；``None`` 表示显式不限制
    （仅整批解析路径使用）。多个别名同时给出且不一致时抛 ``ValueError``；
    未知关键字抛 ``TypeError``，避免静默吞掉调用方意图。
    """
    unknown = set(kwargs) - set(_BUFFER_ALIAS_KEYS)
    if unknown:
        raise TypeError(f'不支持的缓冲参数：{sorted(unknown)}')
    extras = [v for k, v in kwargs.items() if k in _BUFFER_ALIAS_KEYS and v is not None]
    candidates = ([max_buffer] if max_buffer is not None else []) + extras
    if not candidates:
        return _DEFAULT_BUFFER
    if any(candidate != candidates[0] for candidate in candidates[1:]):
        raise ValueError('缓冲上限参数（max_buffer/buffer_limit 等）相互冲突')
    limit = candidates[0]
    if type(limit) is not int or limit < 1:
        raise ValueError('缓冲上限必须是正整数')
    return limit


# ---------------------------------------------------------------------------
# 语法树节点（仅为带字节位置的轻量表示）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Node:
    kind: str                       # object / array / string / number / bool / null
    value: Any = None
    start: int = 0                  # 词项首字节（引号/括号/数字首字符）的绝对偏移
    end: int = 0                    # 词项结束后的绝对偏移（半开）
    items: tuple['_Node', ...] = ()
    members: tuple[tuple[str, int, '_Node'], ...] = ()  # (键, 键起始偏移, 值节点)


class _Frame:
    """容器解析栈帧。"""

    __slots__ = ('kind', 'start', 'items', 'members', 'state', 'key', 'key_start')

    def __init__(self, kind: str, start: int):
        self.kind = kind                      # 'object' | 'array'
        self.start = start
        self.items: list[_Node] = []          # array 子节点
        self.members: list[tuple[str, int, _Node]] = []
        # object: key(刚开对象/逗号后期望键) -> colon -> value -> comma
        # array:  value -> comma
        self.state = 'key' if kind == 'object' else 'value'
        self.key: str | None = None
        self.key_start: int | None = None


# ---------------------------------------------------------------------------
# 增量 JSON 扫描器
# ---------------------------------------------------------------------------

class _IncrementalJson:
    """逐字节增量 JSON 扫描器。

    一次 :meth:`feed` 可以包含任意长度的字节块；扫描器直接遍历块内字节，
    跨块状态只包括容器栈以及当前未完成词项的原始字节缓冲。
    """

    def __init__(self, max_buffer: int | None = _DEFAULT_BUFFER):
        if max_buffer is not None and (type(max_buffer) is not int or max_buffer < 1):
            raise ValueError('缓冲上限 max_buffer 必须是正整数或 None')
        self.max_buffer = max_buffer
        self.total = 0                       # 已接收字节总数（= 下一字节的绝对偏移）
        self.stack: list[_Frame] = []
        self.root: _Node | None = None
        self.failed: ModelLoadError | None = None

        # 词法状态：normal / string / esc / u / number / literal
        self.mode = 'normal'
        self.tok = bytearray()               # 当前词项的原始字节（字符串为引号间内容）
        self.tok_start = 0                   # 当前词项首字节绝对偏移
        self.u_left = 0
        self.num_state = ''
        self.lit_target = b''

    # -- 公共喂入 ----------------------------------------------------------

    def feed(self, chunk: bytes | str | bytearray | memoryview) -> None:
        if self.failed is not None:
            raise self.failed
        if isinstance(chunk, str):
            data = chunk.encode('utf-8')
        elif isinstance(chunk, (bytearray, memoryview)):
            data = bytes(chunk)
        elif isinstance(chunk, bytes):
            data = chunk
        else:
            raise TypeError('模型块必须是 bytes 或 str')
        base = self.total
        try:
            for offset, byte in enumerate(data):
                self.total += 1
                self._byte(byte, base + offset)
        except ModelLoadError as exc:
            self.failed = exc
            raise

    def finish(self) -> _Node:
        if self.failed is not None:
            raise self.failed
        if self.root is not None:
            return self.root
        # 到达 EOF 仍未得到完整根文档。
        raise ModelLoadError(
            'unterminated_document',
            'JSON 文档在闭合前中断（数组/对象/字符串或词项未完成）',
            self.total,
        )

    # -- 小工具 ------------------------------------------------------------

    def _error(self, category: str, message: str, offset: int) -> ModelLoadError:
        return ModelLoadError(category, message, offset)

    def _append_tok(self, byte: int, pos: int) -> None:
        if self.max_buffer is not None and len(self.tok) >= self.max_buffer:
            raise BufferLimitError(
                f'单个 JSON 词项保留字节达到缓冲上限 {self.max_buffer}，'
                '过长的单项被拒绝',
                self.tok_start,
                limit=self.max_buffer,
            )
        self.tok.append(byte)

    # -- 逐字节分派 --------------------------------------------------------

    def _byte(self, b: int, pos: int) -> None:
        mode = self.mode
        if mode == 'string':
            self._string_byte(b, pos)
        elif mode == 'esc':
            self._escape_byte(b, pos)
        elif mode == 'u':
            self._unicode_escape_byte(b, pos)
        elif mode == 'number':
            self._number_byte(b, pos)
        elif mode == 'literal':
            self._literal_byte(b, pos)
        elif mode == 'special':
            self._special_byte(b, pos)
        else:
            self._dispatch(b, pos)

    def _dispatch(self, b: int, pos: int) -> None:
        if b in _WS:
            return
        if self.root is not None:
            # 根文档已经闭合：这里只可能是尾随内容（空白已在上面跳过）。
            raise self._error('trailing_content', '完整 JSON 文档之后存在额外内容', pos)
        if b == 0x7B:  # {
            self.stack.append(_Frame('object', pos))
        elif b == 0x5B:  # [
            self.stack.append(_Frame('array', pos))
        elif b == 0x22:  # "
            self.mode = 'string'
            self.tok = bytearray()
            self.tok_start = pos
        elif 0x30 <= b <= 0x39 or b == 0x2D:  # 数字或负号
            self.mode = 'number'
            self.tok = bytearray([b])
            self.tok_start = pos
            self.num_state = 'minus' if b == 0x2D else ('zero' if b == 0x30 else 'int')
        elif b in (0x74, 0x66, 0x6E):  # t / f / n
            target = {0x74: b'true', 0x66: b'false', 0x6E: b'null'}[b]
            self.mode = 'literal'
            self.lit_target = target
            self.tok = bytearray([b])
            self.tok_start = pos
        elif b == 0x4E:  # N -> NaN（兼容 json.loads 的非标准接受，随后由有限性检查拒收）
            self.mode = 'special'
            self.lit_target = b'NaN'
            self.tok = bytearray([b])
            self.tok_start = pos
        elif b == 0x49:  # I -> Infinity
            self.mode = 'special'
            self.lit_target = b'Infinity'
            self.tok = bytearray([b])
            self.tok_start = pos
        elif b == 0x3A or b == 0x2C or b == 0x7D or b == 0x5D:
            self._frame_byte(b, pos)
        else:
            raise self._error('json_syntax', f'JSON 中出现非法字节 0x{b:02x}', pos)

    # -- 容器结构 ----------------------------------------------------------

    def _frame_byte(self, b: int, pos: int) -> None:
        if not self.stack:
            raise self._error('json_syntax', '出现没有对应容器的结构分隔符', pos)
        frame = self.stack[-1]
        if b == 0x3A:  # :
            if frame.kind != 'object' or frame.state != 'colon':
                raise self._error('json_syntax', '冒号只能用于对象成员的键值之间', pos)
            frame.state = 'value'
            return
        if b == 0x2C:  # ,
            if frame.kind == 'object':
                if frame.state != 'comma':
                    raise self._error('json_syntax', '对象成员之间缺少或多了逗号', pos)
                frame.state = 'key'
            else:
                if frame.state != 'comma':
                    raise self._error('json_syntax', '数组元素之间缺少或多了逗号', pos)
                frame.state = 'value'
            return
        if b == 0x7D:  # }
            if frame.kind != 'object':
                raise self._error('json_syntax', '数组应以 ] 闭合而不是 }', pos)
            if frame.state == 'colon' or frame.state == 'value':
                raise self._error('json_syntax', '对象成员缺少键值分隔或值就遇到 }', pos)
            if frame.state == 'key' and frame.members:
                raise self._error('json_syntax', '对象存在尾随逗号或缺少键', pos)
            node = _Node('object', start=frame.start, end=pos + 1,
                         members=tuple(frame.members))
            self.stack.pop()
            self._deliver(node)
            return
        if b == 0x5D:  # ]
            if frame.kind != 'array':
                raise self._error('json_syntax', '对象应以 } 闭合而不是 ]', pos)
            if frame.state == 'value' and frame.items:
                # 逗号后期望新元素却直接遇到 ]：尾随逗号或元素未完成。
                raise self._error('json_syntax', '数组存在尾随逗号或元素未完成', pos)
            node = _Node('array', start=frame.start, end=pos + 1, items=tuple(frame.items))
            self.stack.pop()
            self._deliver(node)

    def _deliver(self, node: _Node) -> None:
        """把一个完整的值节点交给父容器，或作为根文档。"""
        if not self.stack:
            self.root = node
            return
        frame = self.stack[-1]
        if frame.kind == 'array':
            if frame.state != 'value':
                raise self._error('json_syntax', '数组在非值位置出现了元素', node.start)
            frame.items.append(node)
            frame.state = 'comma'
            return
        # 对象：值必须出现在 state == 'value' 且已有键。
        if frame.state != 'value' or frame.key is None:
            if frame.state == 'key':
                raise self._error('json_syntax', 'JSON 对象的键必须是双引号字符串', node.start)
            raise self._error('json_syntax', '对象成员的值位置非法', node.start)
        frame.members.append((frame.key, frame.key_start or node.start, node))
        frame.key = None
        frame.key_start = None
        frame.state = 'comma'

    # -- 字符串 ------------------------------------------------------------

    def _string_byte(self, b: int, pos: int) -> None:
        if b == 0x22:  # 未转义的闭合引号
            raw = bytes(self.tok)
            text = _decode_json_string(raw, self.tok_start + 1)
            node = _Node('string', value=text, start=self.tok_start, end=pos + 1)
            self.mode = 'normal'
            self.tok = bytearray()
            frame = self.stack[-1] if self.stack else None
            if frame is not None and frame.kind == 'object' and frame.state == 'key':
                frame.key = text
                frame.key_start = node.start
                frame.state = 'colon'
            else:
                self._deliver(node)
        elif b == 0x5C:  # 反斜杠：转义开始
            self._append_tok(b, pos)
            self.mode = 'esc'
        elif b < 0x20:
            raise self._error('json_syntax', 'JSON 字符串内不允许出现未转义控制字符', pos)
        else:
            self._append_tok(b, pos)

    def _escape_byte(self, b: int, pos: int) -> None:
        if b in (0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74):
            self._append_tok(b, pos)
            self.mode = 'string'
        elif b == 0x75:  # u
            self._append_tok(b, pos)
            self.mode = 'u'
            self.u_left = 4
        else:
            raise self._error('json_syntax', f'非法的字符串转义 \\x{b:02x}', pos)

    def _unicode_escape_byte(self, b: int, pos: int) -> None:
        if not (0x30 <= b <= 0x39 or 0x41 <= b <= 0x46 or 0x61 <= b <= 0x66):
            raise self._error('json_syntax', '\\u 转义后必须跟随 4 位十六进制数字', pos)
        self._append_tok(b, pos)
        self.u_left -= 1
        if self.u_left == 0:
            self.mode = 'string'

    # -- 数字 --------------------------------------------------------------

    def _number_byte(self, b: int, pos: int) -> None:
        state = self.num_state
        # 负号后遇到 I：-Infinity（兼容 json.loads 的扩展词法，稍后由有限性检查拒收）
        if state == 'minus' and b == 0x49:
            self.mode = 'special'
            self.lit_target = b'-Infinity'
            self._special_byte(b, pos)
            return
        continues = self._number_continues(b, state)
        if not continues:
            # 当前字节是分隔符：先收尾数字，再把同一字节交回结构分派。
            node = self._finish_number(pos)
            self.mode = 'normal'
            self.tok = bytearray()
            self._deliver(node)
            self._dispatch(b, pos)
            return
        self._append_tok(b, pos)
        self.num_state = self._next_number_state(b, state)

    def _special_byte(self, b: int, pos: int) -> None:
        """扫描 NaN / Infinity / -Infinity 扩展数字词项。"""
        current = bytes(self.tok)
        if current == self.lit_target:
            node = self._finish_special(pos)
            self.mode = 'normal'
            self.tok = bytearray()
            self._deliver(node)
            self._dispatch(b, pos)
            return
        self._append_tok(b, pos)
        candidate = bytes(self.tok)
        if not self.lit_target.startswith(candidate):
            raise self._error('json_syntax',
                              f'非法 JSON 数字词项 {candidate.decode("ascii", "replace")}',
                              self.tok_start)

    def _finish_special(self, terminator_pos: int) -> _Node:
        raw = bytes(self.tok)
        if raw != self.lit_target:
            raise self._error('json_syntax', '扩展数字词项不完整', self.tok_start)
        value = {b'NaN': float('nan'), b'Infinity': float('inf'),
                 b'-Infinity': float('-inf')}[raw]
        return _Node('number', value=value, start=self.tok_start, end=terminator_pos)

    @staticmethod
    def _number_continues(b: int, state: str) -> bool:
        digit = 0x30 <= b <= 0x39
        if state == 'minus':
            return digit
        if state == 'zero':
            return b == 0x2E or b in (0x65, 0x45)
        if state == 'int':
            return digit or b == 0x2E or b in (0x65, 0x45)
        if state == 'frac_dot':
            return digit
        if state == 'frac':
            return digit or b in (0x65, 0x45)
        if state == 'exp_e':
            return digit or b in (0x2B, 0x2D)
        if state == 'exp_sign':
            return digit
        if state == 'exp_digits':
            return digit
        return False

    @staticmethod
    def _next_number_state(b: int, state: str) -> str:
        digit = 0x30 <= b <= 0x39
        if state == 'minus':
            return 'zero' if b == 0x30 else 'int'
        if state == 'zero':
            if b == 0x2E:
                return 'frac_dot'
            return 'exp_e'
        if state == 'int':
            if b == 0x2E:
                return 'frac_dot'
            if b in (0x65, 0x45):
                return 'exp_e'
            return 'int'
        if state == 'frac_dot':
            return 'frac'
        if state == 'frac':
            if b in (0x65, 0x45):
                return 'exp_e'
            return 'frac'
        if state == 'exp_e':
            if b in (0x2B, 0x2D):
                return 'exp_sign'
            return 'exp_digits'
        if state == 'exp_sign':
            return 'exp_digits'
        if state == 'exp_digits':
            return 'exp_digits'
        return state

    def _finish_number(self, terminator_pos: int) -> _Node:
        raw = bytes(self.tok)
        if self.num_state not in ('zero', 'int', 'frac', 'exp_digits'):
            raise self._error('json_syntax', f'数字 {raw.decode("ascii", "replace")} 不完整',
                              self.tok_start)
        text = raw.decode('ascii')
        try:
            value = float(text) if (b'.' in raw or b'e' in raw or b'E' in raw) else int(text)
        except (ValueError, OverflowError):
            raise self._error('json_syntax', f'非法数字 {text}', self.tok_start)
        if isinstance(value, float) and not isfinite(value):
            raise self._error('non_finite_weight', 'JSON 数字超出有限范围', self.tok_start)
        return _Node('number', value=value, start=self.tok_start, end=terminator_pos)

    # -- 字面量 true / false / null ---------------------------------------

    def _literal_byte(self, b: int, pos: int) -> None:
        current = bytes(self.tok)
        if current == self.lit_target:
            # 完整字面量后的第一个字节是分隔符。
            node = self._finish_literal(pos)
            self.mode = 'normal'
            self.tok = bytearray()
            self._deliver(node)
            self._dispatch(b, pos)
            return
        self._append_tok(b, pos)
        candidate = bytes(self.tok)
        if not self.lit_target.startswith(candidate):
            raise self._error('json_syntax', f'非法 JSON 字面量 {candidate.decode("ascii", "replace")}',
                              self.tok_start)

    def _finish_literal(self, terminator_pos: int) -> _Node:
        raw = bytes(self.tok)
        if raw != self.lit_target:
            raise self._error('json_syntax', 'JSON 字面量不完整', self.tok_start)
        value = {b'true': True, b'false': False, b'null': None}[raw]
        return _Node('bool' if raw in (b'true', b'false') else 'null',
                     value=value, start=self.tok_start, end=terminator_pos)


def _decode_json_string(raw: bytes, content_offset: int) -> str:
    """解码 JSON 字符串引号之间的原始字节。

    字面字符按 UTF-8 解码（分块切断的多字节序列在词项闭合时必然已补齐；
    若仍非法则在首个坏字节处报 ``invalid_utf8``）；``\\uXXXX`` 转义
    在此还原，代理对按 UTF-16 规则组合。任何非法输入都直接抛出
    :class:`ModelLoadError`，偏移为绝对字节位置。
    """
    def fail(category: str, message: str, offset: int) -> None:
        raise ModelLoadError(category, message, offset)

    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] != 0x5C:
            j = i + 1
            while j < n and raw[j] != 0x5C:
                j += 1
            run = raw[i:j]
            try:
                out.append(run.decode('utf-8'))
            except UnicodeDecodeError as exc:
                bad = content_offset + i + exc.start
                fail('invalid_utf8',
                     '字符串中的 UTF-8 字符不完整或编码非法', bad)
            i = j
            continue
        # 转义序列
        i += 1
        if i >= n:
            fail('json_syntax', '字符串转义不完整', content_offset + i - 1)
        esc = raw[i]
        simple = {0x22: '"', 0x5C: '\\', 0x2F: '/', 0x62: '\b',
                  0x66: '\f', 0x6E: '\n', 0x72: '\r', 0x74: '\t'}
        if esc in simple:
            out.append(simple[esc])
            i += 1
        elif esc == 0x75:
            hex_start = i + 1
            if hex_start + 4 > n:
                fail('json_syntax', '\\u 转义不完整', content_offset + hex_start)
            digits = raw[hex_start:hex_start + 4]
            try:
                code = int(digits.decode('ascii'), 16)
            except ValueError:
                fail('json_syntax', '\\u 转义含非十六进制数字', content_offset + hex_start)
            i = hex_start + 4
            if 0xD800 <= code <= 0xDBFF and i + 6 <= n and raw[i] == 0x5C and raw[i + 1] == 0x75:
                low_digits = raw[i + 2:i + 6]
                try:
                    low = int(low_digits.decode('ascii'), 16)
                except ValueError:
                    fail('json_syntax', '代理对的 \\u 转义非法', content_offset + i + 2)
                if 0xDC00 <= low <= 0xDFFF:
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    i += 6
            out.append(chr(code))
        else:
            fail('json_syntax', f'非法字符串转义 \\x{esc:02x}', content_offset + i)
    return ''.join(out)


# ---------------------------------------------------------------------------
# 模型 schema 校验（标签图 + 权重），错误带字节位置
# ---------------------------------------------------------------------------

def _member_map(root: _Node) -> dict[str, _Node]:
    """顶层成员：重复键按 JSON 语义取最后一个（与 json.loads 一致）。"""
    members: dict[str, _Node] = {}
    for key, _key_start, value in root.members:
        members[key] = value
    return members


def _row_nodes(container: _Node, field: str, root_start: int) -> list[tuple[str, str, Any, int, int]]:
    """解析一个权重行数组，返回 (左, 右, 值, 行起始偏移, 左键起始偏移)。"""
    if container.kind != 'array':
        raise ModelLoadError('missing_weight_rows',
                             f'缺少权重行：{field} 必须是 JSON 数组', container.start)
    rows: list[tuple[str, str, Any, int, int]] = []
    for row in container.items:
        if row.kind != 'array' or len(row.items) != 3:
            raise ModelLoadError('invalid_weight_row',
                                 f'{field} 中的权重行必须是恰好三个字段的数组 [左, 右, 数值]',
                                 row.start)
        left_node, right_node, value_node = row.items
        if left_node.kind != 'string' or right_node.kind != 'string':
            raise ModelLoadError('invalid_weight_field',
                                 f'{field} 权重行的左右键必须是字符串',
                                 left_node.start if left_node.kind != 'string' else right_node.start)
        if value_node.kind != 'number':
            raise ModelLoadError('invalid_weight_field',
                                 f'{field} 权重值必须是 JSON 数字', value_node.start)
        value = value_node.value
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
            raise ModelLoadError('non_finite_weight',
                                 f'无效的权重字段：{field} 的权重必须是有限整数或浮点数',
                                 value_node.start)
        rows.append((left_node.value, right_node.value, float(value), row.start, left_node.start))
    return rows


def _weights_from_rows(rows, field: str) -> dict[tuple[str, str], float]:
    result: dict[tuple[str, str], float] = {}
    for left, right, value, _row_start, key_start in rows:
        key = (left, right)
        if key in result:
            raise ModelLoadError('duplicate_weight',
                                 f'{field} 存在重复权重键：({left!r}, {right!r})', key_start)
        result[key] = value
    return result


def model_from_node(root: _Node) -> SequenceModel:
    """对解析出的 JSON 树执行全部标签与权重检查，构造不可变模型。"""
    if root.kind != 'object':
        raise ModelLoadError('invalid_document', '模型根必须是 JSON 对象', root.start)
    members = _member_map(root)

    version_node = members.get('version')
    if version_node is None or version_node.kind != 'number' or version_node.value != 1:
        raise ModelLoadError('unknown_version',
                             '不支持的模型版本：当前仅支持 version=1',
                             version_node.start if version_node is not None else root.start)

    tags_node = members.get('tags')
    if tags_node is None or tags_node.kind != 'array' or not tags_node.items:
        raise ModelLoadError('invalid_tags',
                             '无效的标签字典：tags 必须是非空字符串数组，且首项为 O',
                             tags_node.start if tags_node is not None else root.start)
    tag_nodes = tags_node.items
    if any(node.kind != 'string' for node in tag_nodes):
        bad = next(node for node in tag_nodes if node.kind != 'string')
        raise ModelLoadError('invalid_tags', '标签字典中的每一项都必须是字符串', bad.start)
    tags = tuple(node.value for node in tag_nodes)
    if tags[0] != 'O':
        raise ModelLoadError('invalid_tags', '标签字典的第一个标签必须是 O', tag_nodes[0].start)

    seen: set[str] = set()
    for node, tag in zip(tag_nodes, tags):
        if tag in seen:
            raise ModelLoadError('duplicate_tag', f'标签字典存在重复标签：{tag}', node.start)
        seen.add(tag)

    for node, tag in zip(tag_nodes[1:], tags[1:]):
        kind = tag[2:] if tag[:2] in ('B-', 'I-') else ''
        if tag[:2] not in ('B-', 'I-') or not KIND.fullmatch(kind) or \
                not {'B-' + kind, 'I-' + kind} <= seen:
            raise ModelLoadError('incomplete_bio_pair',
                                 f'不完整的 BIO 标签对：标签 {tag!r} 缺少成对的 B-/I- 或类别格式非法',
                                 node.start)

    emissions_node = members.get('emissions')
    edges_node = members.get('edges')
    if emissions_node is None or edges_node is None:
        missing = 'emissions' if emissions_node is None else 'edges'
        raise ModelLoadError('missing_weight_rows',
                             f'缺少权重行字段：{missing}', root.start)

    emission_rows = _row_nodes(emissions_node, 'emissions', root.start)
    edge_rows = _row_nodes(edges_node, 'edges', root.start)
    emissions = _weights_from_rows(emission_rows, 'emissions')
    edges = _weights_from_rows(edge_rows, 'edges')

    tagset = set(tags)
    for left, _right, _value, _row_start, key_start in emission_rows:
        if left not in tagset:
            raise ModelLoadError('unknown_weight_tag',
                                 f'发射权重引用未知标签：{left!r} 不在标签字典中', key_start)

    allowed_edge_tags = tagset | {START}
    allowed_end_tags = tagset | {END}
    for left, right, _value, _row_start, key_start in edge_rows:
        if left not in allowed_edge_tags or right not in allowed_end_tags or not allowed(left, right):
            raise ModelLoadError('illegal_transition',
                                 f'转移权重引用非法边：{left!r} -> {right!r}', key_start)

    return SequenceModel(tags, emissions, edges)


def parse_model_bytes(data: bytes | str, *, max_buffer: int | None = None) -> SequenceModel:
    """整批解析一份完整模型字节/文本（错误位置为绝对字节偏移）。"""
    parser = _IncrementalJson(max_buffer=max_buffer)
    parser.feed(data)
    root = parser.finish()
    return model_from_node(root)


# ---------------------------------------------------------------------------
# 流式加载器
# ---------------------------------------------------------------------------

class StreamingModelLoader:
    """分块喂入模型字节，完整且校验通过后取得 :class:`SequenceModel`。

    典型用法::

        loader = StreamingModelLoader(max_buffer=4096)
        for chunk in connection_chunks:
            loader.feed(chunk)
        model = loader.finish()

    任意阶段抛出的 :class:`ModelLoadError` 都带 ``category`` 与
    ``offset``；失败后加载器进入失败态，不会产出模型。
    """

    def __init__(self, max_buffer: int | None = None, *,
                 buffer_limit: int | None = None, max_bytes: int | None = None,
                 buffer_size: int | None = None, max_buffer_size: int | None = None,
                 max_size: int | None = None, limit: int | None = None):
        self._buffer_limit = resolve_buffer(
            max_buffer, buffer_limit=buffer_limit, max_bytes=max_bytes,
            buffer_size=buffer_size, max_buffer_size=max_buffer_size,
            max_size=max_size, limit=limit)
        self._parser = _IncrementalJson(self._buffer_limit)
        self._model: SequenceModel | None = None
        self._aborted = False

    @property
    def max_buffer(self) -> int:
        """本次加载实际生效的临时缓冲字节上限。"""
        return self._buffer_limit

    # -- 输入 --------------------------------------------------------------

    def feed(self, chunk: bytes | str | bytearray | memoryview) -> 'StreamingModelLoader':
        if self._aborted:
            raise ModelLoadError('stream_aborted', '模型流已被中止，不能继续喂入块',
                                 self._parser.total)
        if self._model is not None:
            raise ModelLoadError('stream_incomplete', '模型已经完成，不能再喂入数据',
                                 self._parser.total)
        self._parser.feed(chunk)
        return self

    #: 面向连接/文件对象风格的别名。
    write = feed
    push = feed
    send = feed
    add = feed

    def finish(self) -> SequenceModel:
        """确认文档完整并执行全部检查；成功后返回新模型。"""
        if self._model is not None:
            return self._model
        if self._aborted:
            raise ModelLoadError('stream_aborted', '模型流已被中止', self._parser.total)
        root = self._parser.finish()
        self._model = model_from_node(root)
        return self._model

    #: 显式完成别名。
    complete = finish

    def result(self) -> SequenceModel:
        """``finish`` 的别名，语义为取出加载结果。"""
        return self.finish()

    def abort(self) -> None:
        """放弃本次加载；已喂入的临时缓冲随对象丢弃，不影响任何现役模型。"""
        self._aborted = True
        self._parser = _IncrementalJson(self._parser.max_buffer)

    cancel = abort

    # -- 状态 --------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self._model is not None

    @property
    def failed(self) -> bool:
        return self._parser.failed is not None or self._aborted

    @property
    def error(self) -> ModelLoadError | None:
        return self._parser.failed

    @property
    def bytes_received(self) -> int:
        """已接收的绝对字节数（下一字节的偏移）。"""
        return self._parser.total

    @property
    def buffered_bytes(self) -> int:
        """当前跨块保留的单个词项原始字节数（受 max_buffer 约束）。"""
        return len(self._parser.tok)

    @property
    def model(self) -> SequenceModel | None:
        return self._model

    def __enter__(self) -> 'StreamingModelLoader':
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None and self._model is None and not self._aborted \
                and self._parser.failed is None:
            self.finish()
        return False


# 可能被调用方按习惯使用的类名别名。
ModelStreamLoader = StreamingModelLoader
StreamModelLoader = StreamingModelLoader
ModelStreamReader = StreamingModelLoader
ChunkedModelLoader = StreamingModelLoader
IncrementalModelLoader = StreamingModelLoader
ModelLoader = StreamingModelLoader
ModelReader = StreamingModelLoader


def load_chunks(chunks: Iterable[bytes | str], max_buffer: int | None = None,
                **buffer_aliases: Any) -> SequenceModel:
    """遍历块可迭代对象完成流式加载并返回校验后的模型。

    缓冲上限可用 ``max_buffer`` 或别名 ``buffer_limit``/``max_bytes``/
    ``buffer_size`` 等关键字给出。
    """
    loader = StreamingModelLoader(max_buffer=resolve_buffer(max_buffer, **buffer_aliases))
    for chunk in chunks:
        loader.feed(chunk)
    return loader.finish()


def load_binary_stream(stream: BinaryIO, *, max_buffer: int | None = None,
                       chunk_size: int = 8192, **buffer_aliases: Any) -> SequenceModel:
    """从二进制文件对象/连接类流按 ``chunk_size`` 读取并加载。"""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk_size 必须是正整数')
    loader = StreamingModelLoader(max_buffer=resolve_buffer(max_buffer, **buffer_aliases))
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        loader.feed(chunk)
    return loader.finish()


def load_model_file(path: str, *, max_buffer: int | None = None,
                    chunk_size: int = 8192, **buffer_aliases: Any) -> SequenceModel:
    """从模型文件路径分块读取并加载（文件也可由连接落盘产生）。"""
    with open(path, 'rb') as handle:
        return load_binary_stream(handle, max_buffer=resolve_buffer(max_buffer, **buffer_aliases),
                                  chunk_size=chunk_size)


def load_connection(connection: Any, *, max_buffer: int | None = None,
                    chunk_size: int = 8192, **buffer_aliases: Any) -> SequenceModel:
    """从不可回读的连接对象分块读取模型。

    支持标准库 socket（有 ``recv``）或任意二进制流（有 ``read``）。
    连接只需按到达顺序提供字节块，加载器不回读、不 seek。
    """
    buffer_limit = resolve_buffer(max_buffer, **buffer_aliases)
    loader = StreamingModelLoader(max_buffer=buffer_limit)
    if hasattr(connection, 'recv'):
        while True:
            chunk = connection.recv(chunk_size)
            if not chunk:
                break
            loader.feed(chunk)
    elif hasattr(connection, 'read'):
        return load_binary_stream(connection, max_buffer=buffer_limit, chunk_size=chunk_size)
    else:
        raise TypeError('connection 必须提供 recv(n) 或 read(n)')
    return loader.finish()


# 常用函数别名，兼容不同调用习惯。
load_model_stream = load_chunks
stream_model_chunks = load_chunks
read_model_chunks = load_chunks
stream_load = load_chunks
load_incremental = load_chunks


def hot_swap(holder: Any, chunks: Iterable[bytes | str], *,
             max_buffer: int | None = None, **buffer_aliases: Any) -> SequenceModel:
    """在带原子更换能力的持有者（:class:`ModelSlot`/:class:`WellExtractor`）
    上从分块交付加载并启用新模型；失败时持有者保持原模型。"""
    method = getattr(holder, 'load_chunks', None) or getattr(holder, 'update_from_chunks', None)
    if callable(method):
        return method(chunks, max_buffer=max_buffer, **buffer_aliases)
    raise TypeError('holder 必须提供 load_chunks 或 update_from_chunks 方法')


# ---------------------------------------------------------------------------
# 原子启用：旧模型在新模型完整校验通过前持续服务
# ---------------------------------------------------------------------------

def _as_model(model: Any) -> SequenceModel:
    if isinstance(model, SequenceModel):
        return model
    # 宽容鸭子类型：测试/自定义模型只要具备 tags 与 predict 即可。
    if hasattr(model, 'tags') and callable(getattr(model, 'predict', None)):
        return model  # type: ignore[return-value]
    raise TypeError('现役模型必须是 SequenceModel 或具备 tags/predict 的模型对象')


class ModelSlot:
    """持有当前生效模型的原子槽位。

    新模型先在槽位之外完整解析与校验；只有 :meth:`install` 成功时才
    替换引用。流式接收中途、校验失败或调用 :meth:`abort` 时，
    :attr:`model` 始终是旧模型。
    """

    def __init__(self, model: SequenceModel):
        self._lock = threading.RLock()
        self._model = _as_model(model)
        self._previous: SequenceModel | None = None
        self._generation = 0
        self.last_error: ModelLoadError | None = None

    @property
    def model(self) -> SequenceModel:
        with self._lock:
            return self._model

    active_model = model

    @property
    def previous_model(self) -> SequenceModel | None:
        with self._lock:
            return self._previous

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def predict(self, text: str):
        # 延迟导入，保持模块依赖方向简单。
        from .inference import predict
        return predict(self.model, text)

    def install(self, model: SequenceModel) -> SequenceModel:
        """校验通过后原子启用新模型；返回新模型。"""
        candidate = _as_model(model)
        with self._lock:
            self._previous = self._model
            self._model = candidate
            self._generation += 1
            self.last_error = None
        return candidate

    replace = install
    activate = install
    swap = install

    def load_chunks(self, chunks: Iterable[bytes | str], *,
                    max_buffer: int | None = None, **buffer_aliases: Any) -> SequenceModel:
        """从分块交付加载新模型，成功后原子替换；失败保留旧模型。"""
        try:
            candidate = load_chunks(chunks, max_buffer=max_buffer, **buffer_aliases)
        except ModelLoadError as exc:
            with self._lock:
                self.last_error = exc
            raise
        return self.install(candidate)

    replace_from_chunks = load_chunks
    update_from_chunks = load_chunks
    load_model_chunks = load_chunks

    def begin_update(self, *, max_buffer: int | None = None,
                     **buffer_aliases: Any) -> 'ModelUpdateSession':
        """开启一次可逐块喂入的更换会话；:meth:`ModelUpdateSession.finish`
        成功才提交。"""
        return ModelUpdateSession(self, max_buffer=max_buffer, **buffer_aliases)


# 槽位/管理器风格别名。
ModelRegistry = ModelSlot
ModelManager = ModelSlot
ModelSwitch = ModelSlot
ModelHolder = ModelSlot
ActiveModelSlot = ModelSlot


class ModelUpdateSession:
    """一次模型更换的流式会话：接收块 -> 完整校验 -> 原子提交。"""

    def __init__(self, slot: ModelSlot, *, max_buffer: int | None = None,
                 **buffer_aliases: Any):
        self.slot = slot
        self.loader = StreamingModelLoader(
            max_buffer=resolve_buffer(max_buffer, **buffer_aliases))
        self._committed = False

    def feed(self, chunk: bytes | str) -> 'ModelUpdateSession':
        self.loader.feed(chunk)
        return self

    write = feed
    push = feed

    def finish(self) -> SequenceModel:
        """完成接收与全部检查；成功后把新模型提交给槽位。"""
        model = self.loader.finish()
        self.slot.install(model)
        self._committed = True
        return model

    commit = finish
    complete = finish

    def abort(self) -> None:
        self.loader.abort()

    @property
    def committed(self) -> bool:
        return self._committed

    @property
    def error(self) -> ModelLoadError | None:
        return self.loader.error


class WellExtractor:
    """井场抽取器：封装当前生效模型与“先校验后启用”的更换流程。

    原有抽取入口是 :func:`siltspan_extractor.predict`；本类的
    :meth:`predict` 与其完全等价（同样返回 ``Extraction`` 元组，
    类别/字符范围/原文一致），区别仅在于模型更换是原子的。
    """

    def __init__(self, model: SequenceModel):
        self.slot = ModelSlot(model)

    @property
    def model(self) -> SequenceModel:
        return self.slot.model

    @property
    def active_model(self) -> SequenceModel:
        return self.slot.model

    @property
    def generation(self) -> int:
        return self.slot.generation

    def predict(self, text: str):
        return self.slot.predict(text)

    def predict_batch(self, texts: Iterable[str]):
        return tuple(self.predict(text) for text in texts)

    def install_model(self, model: SequenceModel) -> SequenceModel:
        return self.slot.install(model)

    #: 显式更换现役模型对象的别名。
    replace_model = install_model
    switch_model = install_model
    activate_model = install_model

    def update_from_chunks(self, chunks: Iterable[bytes | str], *,
                           max_buffer: int | None = None, **buffer_aliases: Any) -> SequenceModel:
        return self.slot.load_chunks(chunks, max_buffer=max_buffer, **buffer_aliases)

    def load_model_chunks(self, chunks: Iterable[bytes | str], *,
                          max_buffer: int | None = None, **buffer_aliases: Any) -> SequenceModel:
        return self.slot.load_chunks(chunks, max_buffer=max_buffer, **buffer_aliases)

    def begin_update(self, *, max_buffer: int | None = None,
                     **buffer_aliases: Any) -> ModelUpdateSession:
        return self.slot.begin_update(max_buffer=max_buffer, **buffer_aliases)


# 抽取器风格别名。
FieldExtractor = WellExtractor
CoreExtractor = WellExtractor
BoreholeExtractor = WellExtractor
Extractor = WellExtractor


# ---------------------------------------------------------------------------
# 可选的进程级现役模型（便于无显式槽位的调用方使用）
# ---------------------------------------------------------------------------

_GLOBAL_LOCK = threading.RLock()
_GLOBAL_MODEL: SequenceModel | None = None


def set_active_model(model: SequenceModel) -> SequenceModel:
    global _GLOBAL_MODEL
    candidate = _as_model(model)
    with _GLOBAL_LOCK:
        _GLOBAL_MODEL = candidate
    return candidate


def get_active_model() -> SequenceModel:
    with _GLOBAL_LOCK:
        if _GLOBAL_MODEL is None:
            raise ModelLoadError('stream_incomplete',
                                 '尚未设置现役模型；请先训练或加载并启用模型', None)
        return _GLOBAL_MODEL


def extract(text: str):
    """使用进程级现役模型执行原有抽取入口。"""
    from .inference import predict
    return predict(get_active_model(), text)


def iter_byte_chunks(data: bytes, size: int = 1) -> Iterator[bytes]:
    """把完整字节串切成固定大小块的便捷工具（逐字节读取时 size=1）。"""
    if type(size) is not int or size < 1:
        raise ValueError('块大小必须是正整数')
    for start in range(0, len(data), size):
        yield data[start:start + size]
