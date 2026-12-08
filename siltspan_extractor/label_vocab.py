"""由训练跨度生成支持的标记字典。"""

def vocabulary(records):
    kinds = sorted({span.kind for record in records for span in record.spans})
    if not kinds:
        raise ValueError('训练至少需要一种标注实体')
    return ('O', *(tag + '-' + kind for kind in kinds for tag in ('B', 'I')))
