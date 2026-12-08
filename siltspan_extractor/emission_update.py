"""在路径分歧位置更新发射特征的结构感知机权重。

只有已审核位置（mask 为 True）参与更新；未审核位置的占位标签与模型解码
结果之间的分歧不产生正例或负例。
"""

from .review import UNREVIEWED


def update_emissions(params, rows, gold, decoded, step, mask=None):
    for index, (features, desired, found) in enumerate(zip(rows, gold, decoded, strict=True)):
        if mask is not None and not mask[index]:
            continue
        if desired == UNREVIEWED:
            continue
        if desired != found:
            for feature in features:
                params.update((desired, feature), 1, step)
                params.update((found, feature), -1, step)
