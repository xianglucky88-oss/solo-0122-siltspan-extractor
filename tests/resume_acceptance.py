"""跨进程续跑验收测试（标准库，独立运行）。

对照基准：固定种子、固定语料、同一配置下不间断且逐条确认进度的训练。
覆盖：轮中/轮间/连续无权重变化记录之后中断、不同批大小、已确认边界回滚、
再次中断、语料/种子/配置不匹配、旧模型拒绝恢复、留验预测完全一致。
"""

import os
import sys
import tempfile
from dataclasses import replace

sys.path.insert(0, '/workspace')

from siltspan_extractor import (  # noqa: E402
    ProgressUnavailable,
    Record,
    Span,
    TrainingMismatch,
    TrainingRun,
    checkpoint_progress,
    dumps,
    loads,
    predict,
    train,
)


def record(key, text, *entities):
    spans = tuple(Span(text.index(value), text.index(value) + len(value), kind)
                  for value, kind in entities)
    return Record(key, text, spans)


def corpus():
    return (
        record('B01', 'Depth 2.5 m contains red clay.', ('2.5 m', 'DEPTH'), ('red clay', 'MATERIAL')),
        record('B02', 'Depth 4 m contains coarse gravel.', ('4 m', 'DEPTH'), ('coarse gravel', 'MATERIAL')),
        record('B03', 'Depth 7 m contains gray silt.', ('7 m', 'DEPTH'), ('gray silt', 'MATERIAL')),
        record('B04', 'Core note: no sample recorded.'),
        record('B05', 'Depth 5 m contains wet clay.', ('5 m', 'DEPTH'), ('wet clay', 'MATERIAL')),
        record('B06', 'Core matrix contains fine gravel.', ('fine gravel', 'MATERIAL')),
        record('B07', 'Depth 9 m contains dark clay.', ('9 m', 'DEPTH'), ('dark clay', 'MATERIAL')),
        record('B08', 'Plain log line without entities here.'),
        record('B09', 'Depth 3 m contains sandy gravel.', ('3 m', 'DEPTH'), ('sandy gravel', 'MATERIAL')),
        record('B10', 'Depth 8 m contains soft silt.', ('8 m', 'DEPTH'), ('soft silt', 'MATERIAL')),
    )


HELD_OUT = (
    record('H1', 'Depth 11 m contains red clay.', ('11 m', 'DEPTH'), ('red clay', 'MATERIAL')),
    record('H2', 'No entity appears in this note.'),
    record('H3', 'Depth 6 m contains coarse gravel and gray silt.',
           ('6 m', 'DEPTH'), ('coarse gravel', 'MATERIAL'), ('gray silt', 'MATERIAL')),
)

EPOCHS = 6
SEED = 71
TOL = 1e-9


def reference_trace(records):
    """不间断、逐条确认的对照训练，记录每个边界的全部可观察量。"""
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    size = len(records)
    trace = []
    for _ in range(EPOCHS * size):
        run.advance(1)
        model = run.model()
        trace.append({
            'progress': run.progress(),
            'live_emissions': dict(run._emissions.live),
            'live_edges': dict(run._edges.live),
            'avg_emissions': dict(model.emissions),
            'avg_edges': dict(model.edges),
        })
    assert run.finished
    return run, trace


def weights_close(left, right, label):
    keys = set(left) | set(right)
    worst = 0.0
    for key in keys:
        diff = abs(left.get(key, 0.0) - right.get(key, 0.0))
        worst = max(worst, diff)
        assert diff <= TOL, f'{label} 权重 {key} 误差 {diff} 超过 {TOL}'
    return worst


def check_boundary(run, trace, tag):
    """以共同的已处理记录边界比较所有验收量。"""
    p = run.progress()
    ref = trace[p['processed'] - 1]
    rp = ref['progress']
    assert p['processed'] == rp['processed'], f'{tag}: 累计处理数不一致'
    assert p['updated_samples'] == rp['updated_samples'], f'{tag}: 权重变化计数不一致'
    assert p['confirmed_order'] == rp['confirmed_order'], f'{tag}: 已确认样本顺序不是对照前缀'
    assert p['epoch'] == rp['epoch'] and p['index'] == rp['index'], f'{tag}: 边界不一致'
    # 对照顺序必须是完整不中断顺序的前缀
    full = trace[-1]['progress']['confirmed_order']
    assert full[:p['processed']] == p['confirmed_order'], f'{tag}: 非对照前缀'
    weights_close(run._emissions.live, ref['live_emissions'], tag + '/当前发射')
    weights_close(run._edges.live, ref['live_edges'], tag + '/当前转移')
    model = run.model()
    weights_close(model.emissions, ref['avg_emissions'], tag + '/平均发射')
    weights_close(model.edges, ref['avg_edges'], tag + '/平均转移')


def run_interrupted(records, tmpdir, cuts, batch_sizes):
    """按给定切点和每段批大小，模拟多次跨进程中断与恢复。"""
    path = os.path.join(tmpdir, 'task.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    checkpoints = []
    total = EPOCHS * len(records)
    for cut, batch in zip(cuts, batch_sizes):
        while run.processed < cut and not run.finished:
            run.advance(batch)
        # 进程结束前只保留已确认边界；模拟进程内多处理但未保存的情形见单独用例
        run.save(path)
        checkpoints.append(run.progress().copy())
        # 新进程恢复
        run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
        assert checkpoint_progress(path)['processed'] == run.processed
    while not run.finished:
        run.advance(batch_sizes[-1])
    run.save(path)
    assert run.processed == total
    return run, checkpoints, path


def test_parity_at_mid_epoch(tmpdir, records, trace):
    run, _, path = run_interrupted(records, tmpdir, [7, 13, 21], [3, 5, 2])
    check_boundary(run, trace, '轮中多次中断')
    return run, path


def test_epoch_boundary(tmpdir, records, trace):
    size = len(records)
    run, _, _ = run_interrupted(records, tmpdir, [size, 3 * size, 5 * size], [4, 7, 1])
    check_boundary(run, trace, '轮间中断')


def test_no_change_streak(tmpdir, records, trace):
    # 训练后期常出现连续多条记录不改变权重；在这种记录串之后中断
    no_change_cuts = []
    ref = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    streak = 0
    for step in range(1, EPOCHS * len(records) + 1):
        before = ref.updated_samples
        ref.advance(1)
        streak = streak + 1 if ref.updated_samples == before else 0
        if streak >= 3 and len(no_change_cuts) < 3:
            no_change_cuts.append(step)
    assert len(no_change_cuts) >= 2, '语料未能形成连续无变化记录串'
    run, _, _ = run_interrupted(records, tmpdir, no_change_cuts, [2, 6, 3])
    check_boundary(run, trace, '连续无变化后中断')


def test_different_batch_sizes(tmpdir, records, trace):
    run, _, _ = run_interrupted(records, tmpdir, [4, 9, 17, 26, 40], [1, 2, 8, 3, 10])
    check_boundary(run, trace, '混合批大小')


def test_rollback_to_confirmed_boundary(tmpdir, records, trace):
    """进程内已处理若干记录，但最近一次已确认进度停在较早边界：恢复以边界为准。"""
    path = os.path.join(tmpdir, 'rollback.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    run.advance(10)
    run.save(path)
    confirmed = run.processed
    # 同一进程又处理 6 条但未保存（模拟配额到期进程死亡）
    run.advance(6)
    assert run.processed == confirmed + 6
    # 新进程只能看到已确认边界，之后的工作从头按同一顺序重做
    resumed = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
    assert resumed.processed == confirmed
    check_boundary(resumed, trace, '回滚到已确认边界')
    resumed.advance(6)
    check_boundary(resumed, trace, '回滚后重做')


def test_double_resume_continuity(tmpdir, records, trace):
    """恢复一次后再次中断，已完成样本进度仍须连续。"""
    path = os.path.join(tmpdir, 'twice.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    run.advance(5)
    run.save(path)
    run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
    run.advance(9)
    run.save(path)
    run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
    run.advance(2)
    run.save(path)
    run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
    check_boundary(run, trace, '二次恢复连续性')
    assert run.progress()['processed'] == 16
    run.finish()
    check_boundary(run, trace, '二次恢复后完成')


def test_once_per_epoch(records, trace):
    full_order = trace[-1]['progress']['confirmed_order']
    size = len(records)
    for epoch in range(EPOCHS):
        part = full_order[epoch * size:(epoch + 1) * size]
        assert sorted(part) == sorted(r.key for r in records), '每轮每个样本只出现一次'


def test_final_equivalence(records, resumed_run):
    baseline = train(records, epochs=EPOCHS, seed=SEED)
    assert set(baseline.emissions) == set(resumed_run.model().emissions)
    weights_close(baseline.emissions, resumed_run.model().emissions, '最终平均发射')
    weights_close(baseline.edges, resumed_run.model().edges, '最终平均转移')
    for item in HELD_OUT:
        assert predict(baseline, item.text) == predict(resumed_run.model(), item.text)
    # 留验记录的类别与原文跨度完全一致（显式断言内容）
    expected = [predict(baseline, item.text) for item in HELD_OUT]
    for item, want in zip(HELD_OUT, expected):
        got = predict(resumed_run.model(), item.text)
        assert tuple((e.kind, e.start, e.end, e.value) for e in got) == \
            tuple((e.kind, e.start, e.end, e.value) for e in want)


def test_mismatches(tmpdir, records):
    path = os.path.join(tmpdir, 'mm.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    run.advance(8)
    run.save(path)
    original_text = path and open(path, encoding='utf-8').read()

    # 语料顺序调换
    shuffled = (records[1], records[0], *records[2:])
    expect_mismatch(shuffled, path, EPOCHS, SEED)
    # 原文变化
    changed_text = tuple(replace(r, text=r.text + ' ') if i == 0 else r for i, r in enumerate(records))
    expect_mismatch(changed_text, path, EPOCHS, SEED)
    # 标注变化
    changed_span = tuple(replace(r, spans=(Span(0, 5, 'DEPTH'),)) if i == 0 else r
                         for i, r in enumerate(records))
    expect_mismatch(changed_span, path, EPOCHS, SEED)
    # 编号变化
    changed_key = tuple(replace(r, key='X99') if i == 0 else r for i, r in enumerate(records))
    expect_mismatch(changed_key, path, EPOCHS, SEED)
    # 种子不匹配
    expect_mismatch(records, path, EPOCHS, SEED + 1)
    # 轮次不匹配
    expect_mismatch(records, path, EPOCHS + 1, SEED)
    # 不匹配时原进度文件保持可读且内容不变
    assert open(path, encoding='utf-8').read() == original_text
    progress = checkpoint_progress(path)
    assert progress['processed'] == 8


def expect_mismatch(records, path, epochs, seed):
    try:
        TrainingRun.resume(records, path, epochs=epochs, seed=seed)
    except TrainingMismatch:
        return
    raise AssertionError('应当报告训练任务不匹配')


def test_record_count_mismatch(tmpdir, records):
    path = os.path.join(tmpdir, 'cnt.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    run.advance(4)
    run.save(path)
    try:
        TrainingRun.resume(records[:-1], path, epochs=EPOCHS, seed=SEED)
    except TrainingMismatch:
        pass
    else:
        raise AssertionError('记录数量变化应当拒绝')


def test_old_model_rejected(tmpdir, records):
    model = train(records, epochs=2, seed=SEED)
    old_path = os.path.join(tmpdir, 'old-model.json')
    with open(old_path, 'w', encoding='utf-8') as handle:
        handle.write(dumps(model))
    # 旧模型文件继续可用于抽取
    assert predict(loads(open(old_path, encoding='utf-8').read()), HELD_OUT[0].text) == \
        predict(model, HELD_OUT[0].text)
    try:
        TrainingRun.resume(records, old_path, epochs=EPOCHS, seed=SEED)
    except ProgressUnavailable as error:
        assert '进度' in str(error)
    else:
        raise AssertionError('仅提供旧模型时应明确拒绝恢复')
    try:
        checkpoint_progress(old_path)
    except ProgressUnavailable:
        pass
    else:
        raise AssertionError('旧模型无可查询进度')


def test_checkpoint_roundtrip_restart(tmpdir, records, trace):
    """每个边界都保存/恢复一次，验证检查点本身在任意边界无损。"""
    path = os.path.join(tmpdir, 'every.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    step = 0
    while not run.finished:
        run.advance(1)
        step += 1
        run.save(path)
        run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
        assert run.processed == step
        check_boundary(run, trace, f'逐边界恢复@{step}')


def test_progress_prefix_invariants(tmpdir, records):
    path = os.path.join(tmpdir, 'prefix.ckpt')
    run = TrainingRun.start(records, epochs=EPOCHS, seed=SEED)
    seen_orders = []
    for cut in (3, 10, 11, 20, len(records) * EPOCHS):
        while run.processed < cut:
            run.advance(2)
        run.save(path)
        run = TrainingRun.resume(records, path, epochs=EPOCHS, seed=SEED)
        order = run.progress()['confirmed_order']
        seen_orders.append(order)
    for earlier, later in zip(seen_orders, seen_orders[1:]):
        assert later[:len(earlier)] == earlier, '已确认顺序必须单调前缀增长'


def main():
    records = corpus()
    with tempfile.TemporaryDirectory() as tmpdir:
        _, trace = reference_trace(records)
        resumed_run, _ = test_parity_at_mid_epoch(tmpdir, records, trace)
        test_epoch_boundary(tmpdir, records, trace)
        test_no_change_streak(tmpdir, records, trace)
        test_different_batch_sizes(tmpdir, records, trace)
        test_rollback_to_confirmed_boundary(tmpdir, records, trace)
        test_double_resume_continuity(tmpdir, records, trace)
        test_once_per_epoch(records, trace)
        test_final_equivalence(records, resumed_run)
        test_mismatches(tmpdir, records)
        test_record_count_mismatch(tmpdir, records)
        test_old_model_rejected(tmpdir, records)
        test_checkpoint_roundtrip_restart(tmpdir, records, trace)
        test_progress_prefix_invariants(tmpdir, records)
    print('全部续跑验收用例通过')


if __name__ == '__main__':
    main()
