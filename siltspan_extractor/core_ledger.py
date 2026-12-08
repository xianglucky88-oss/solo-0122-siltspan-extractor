"""Reconcile model-extracted core descriptions for a measured borehole."""

from collections import defaultdict
from dataclasses import dataclass

from .inference import Extraction, predict
from .records import Record


@dataclass(frozen=True)
class CoreRun:
    record: Record
    borehole: str
    start_mm: int
    end_mm: int
    revision: int
    reviewed: bool = False

    def __post_init__(self):
        if (not self.borehole.strip() or any(type(n) is not int for n in (self.start_mm, self.end_mm, self.revision))
                or not 0 <= self.start_mm < self.end_mm or self.revision < 1):
            raise ValueError('取芯记录需要井号、毫米深度区间及正整数版本')


@dataclass(frozen=True, order=True)
class CoreSource:
    record_key: str
    revision: int


@dataclass(frozen=True)
class CoreInterval:
    start_mm: int
    end_mm: int
    disposition: str
    materials: tuple[str, ...] = ()
    sources: tuple[CoreSource, ...] = ()


@dataclass(frozen=True)
class MaterialEvidence:
    source: CoreSource
    review: str
    extracted: tuple[Extraction, ...]
    normalized: tuple[str, ...]
    unresolved: tuple[str, ...]


@dataclass(frozen=True)
class BoreholeLedger:
    borehole: str
    intervals: tuple[CoreInterval, ...]
    evidence: tuple[MaterialEvidence, ...]


def _latest_runs(runs, borehole, total_depth_mm):
    selected = {}
    revisions = set()
    for run in runs:
        if run.borehole != borehole:
            continue
        source = CoreSource(run.record.key, run.revision)
        if source in revisions:
            raise ValueError('同一井的取芯记录版本重复')
        revisions.add(source)
        previous = selected.get(run.record.key)
        if previous is None or run.revision > previous.revision:
            selected[run.record.key] = run
    if any(run.end_mm > total_depth_mm for run in selected.values()):
        raise ValueError('现行取芯记录超出井底测量深度')
    return selected


def _read_material(run: CoreRun, model, vocabulary):
    text = run.record.text
    if run.reviewed:
        spans = (Extraction(s.kind, s.start, s.end, text[s.start:s.end]) for s in run.record.spans)
    else:
        spans = predict(model, text)
    extracted = tuple(span for span in spans if span.kind == 'MATERIAL')
    known = set()
    unresolved = set()
    for span in extracted:
        material = vocabulary.get(' '.join(span.value.casefold().split()))
        if material is None:
            unresolved.add(span.value)
        else:
            known.add(material)
    return MaterialEvidence(CoreSource(run.record.key, run.revision),
                            'reviewed' if run.reviewed else 'model', extracted,
                            tuple(sorted(known)), tuple(sorted(unresolved)))


def _partition(selected, evidence, total_depth_mm):
    begins = defaultdict(set)
    ends = defaultdict(set)
    for key, run in selected.items():
        begins[run.start_mm].add(key)
        ends[run.end_mm].add(key)
    boundaries = sorted({0, total_depth_mm, *begins, *ends})
    active = set()
    intervals = []
    for start, stop in zip(boundaries, boundaries[1:]):
        active.difference_update(ends[start])
        active.update(begins[start])
        items = [evidence[key] for key in sorted(active)]
        if not items:
            intervals.append(CoreInterval(start, stop, 'unlogged'))
            continue
        materials = tuple(sorted({value for item in items for value in item.normalized}))
        sources = tuple(item.source for item in items)
        uncertain = any(item.unresolved or len(item.normalized) != 1 for item in items)
        if len(materials) > 1:
            disposition = 'conflict'
        elif uncertain:
            disposition = 'review_material'
        elif all(item.review == 'reviewed' for item in items):
            disposition = 'approved'
        else:
            disposition = 'provisional'
        intervals.append(CoreInterval(start, stop, disposition, materials, sources))
    return tuple(intervals)


def reconcile_borehole(model, runs, *, borehole: str, total_depth_mm: int, material_codes):
    """Partition the surveyed depth, preserving conflicts and source evidence."""
    if not borehole.strip() or type(total_depth_mm) is not int or total_depth_mm < 1:
        raise ValueError('汇总需要井号及正整数井底深度')
    vocabulary = {}
    for label, code in material_codes.items():
        key = ' '.join(label.casefold().split())
        if not key or not code.strip() or (key in vocabulary and vocabulary[key] != code):
            raise ValueError('岩性词表包含无效或冲突代码')
        vocabulary[key] = code
    if not vocabulary:
        raise ValueError('汇总需要岩性代码词表')
    selected = _latest_runs(runs, borehole, total_depth_mm)
    evidence = {key: _read_material(run, model, vocabulary) for key, run in selected.items()}
    return BoreholeLedger(borehole, _partition(selected, evidence, total_depth_mm),
                          tuple(evidence[key] for key in sorted(evidence)))
