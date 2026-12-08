"""随机化性质测试：随机字段划分/实体/预测与独立暴力实现完全核对。"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from siltspan_extractor.chance import Field, analyze_record, chance_report
from siltspan_extractor.span import Span
from siltspan_extractor.tokenization import tokenize
from tests.brute_reference import brute_batch, brute_force

KINDS = ('DEPTH', 'MATERIAL', 'NARR')


def _random_partition(rng, size):
    cuts = sorted(rng.sample(range(1, size + 1), rng.randint(1, min(size, 4))))
    if cuts[-1] != size:
        cuts.append(size)
    edges = [0] + cuts
    return [(edges[i], edges[i + 1], rng.choice(KINDS)) for i in range(len(edges) - 1)]


def _random_sample(rng, index):
    words = ['w' + str(i) for i in range(rng.randint(2, 14))]
    text = ' '.join(words)
    tokens = tokenize(text)
    starts = [token.start for token in tokens]
    ends = [token.end for token in tokens]
    size = len(tokens)
    partition = _random_partition(rng, size)
    fields = tuple(Field(starts[left], ends[right - 1], kind)
                   for left, right, kind in partition)
    field_kind_at = []
    for left, right, kind in partition:
        field_kind_at.extend([kind] * (right - left))

    def random_spans(count, match_field):
        spans = []
        for _ in range(count):
            start = rng.randrange(size)
            end = rng.randrange(start + 1, size + 1)
            if match_field:
                # 合规人工实体：完整位于单个字段且类别等于该字段类型
                kind = field_kind_at[start]
                end = start + 1
                while end < size and field_kind_at[end] == kind:
                    end += 1
                    if rng.random() < 0.5:
                        break
            else:
                kind = rng.choice(KINDS)
            spans.append(Span(starts[start], ends[end - 1], kind))
        return tuple(spans)

    return {
        'well': f'W{index}',
        'record_id': f'R{index}',
        'text': text,
        'fields': fields,
        'gold': tuple(set(random_spans(rng.randint(0, 3), match_field=True))),
        'predicted': tuple(set(random_spans(rng.randint(0, 4), match_field=False))),
    }


class RandomizedCrossCheck(unittest.TestCase):
    def test_many_random_batches(self):
        rng = random.Random(20261208)
        for trial in range(300):
            samples = [_random_sample(rng, i) for i in range(rng.randint(1, 5))]
            results = [
                analyze_record(s['well'], s['record_id'], s['text'],
                               s['fields'], s['gold'], s['predicted'])
                for s in samples
            ]
            for sample, result in zip(samples, results):
                legal, histogram, outcomes, actual_hits, cross_gold = brute_force(sample)
                self.assertEqual(result.legal_offsets, legal)
                self.assertEqual(result.hit_histogram, histogram)
                self.assertEqual(result.actual_hits, actual_hits)
                self.assertEqual(bool(cross_gold), not result.valid)
                if result.valid:
                    # 公理：零偏移保留原始位置，必然合法，且零偏移命中=实际命中
                    self.assertEqual(result.zero_offset_hits, actual_hits)
                    self.assertIn(0, result.legal_offsets)

            if all(result.valid for result in results):
                report = chance_report(tuple(results))
                distribution, combination_count, actual_total = brute_batch(samples)
                self.assertTrue(report.valid)
                self.assertEqual(report.total_hit_distribution, distribution)
                self.assertEqual(report.legal_combination_count, combination_count)
                self.assertEqual(report.actual_total_hits, actual_total)
                tail = sum(count for hits, count in distribution.items()
                           if hits >= actual_total)
                self.assertEqual(report.tail_count, tail)
                expected_probability = tail / combination_count
                self.assertLessEqual(
                    abs(report.tail_probability - expected_probability), 1e-9
                )
                self.assertEqual(
                    report.tail_probability_numerator / report.tail_probability_denominator,
                    expected_probability,
                )

    def test_probability_error_below_one_billionth_on_large_offsets(self):
        # 大记录：单字段、带一个实体；N 个偏移全部合法，仅零偏移命中，
        # 尾部概率 P(命中 >= 1) = 1/N，为可精确核验的有理数
        words = ['tok' + str(i) for i in range(250)]
        text = ' '.join(words)
        tokens = tokenize(text)
        field = Field(tokens[0].start, tokens[-1].end, 'NARR')
        gold = (Span(tokens[0].start, tokens[0].end, 'NARR'),)
        predicted = (Span(tokens[0].start, tokens[0].end, 'NARR'),)
        result = analyze_record('WBIG', 'RBIG', text, (field,), gold, predicted)
        report = chance_report((result,))
        n = len(tokens)
        self.assertEqual(result.legal_offset_count, n)
        self.assertEqual(result.actual_hits, 1)
        self.assertEqual(report.legal_combination_count, n)
        self.assertEqual(report.tail_count, 1)
        self.assertEqual(report.tail_probability_numerator, 1)
        self.assertEqual(report.tail_probability_denominator, n)
        self.assertLessEqual(abs(report.tail_probability - 1 / n), 1e-9)
        self.assertLessEqual(abs(report.tail_probability - 1 / n), 1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
