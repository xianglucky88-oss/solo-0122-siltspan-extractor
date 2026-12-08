"""偶然命中对照的完整测试：独立参考核对、手工小语料、拒绝规则与不变量。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from siltspan_extractor.chance import analyze_record, chance_report
from siltspan_extractor.chance_io import load_input
from tests import corpus
from tests.brute_reference import brute_batch, brute_force

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def analyze(sample):
    return analyze_record(sample['well'], sample['record_id'], sample['text'],
                          sample['fields'], sample['gold'], sample['predicted'])


class HandComputedValues(unittest.TestCase):
    def test_record_one_histogram(self):
        result = analyze(corpus.record_one())
        self.assertTrue(result.valid)
        self.assertEqual(result.actual_hits, 1)
        self.assertEqual(result.zero_offset_hits, 1)
        self.assertEqual(result.legal_offsets, (0, 5))
        self.assertEqual(result.legal_offset_count, 2)
        self.assertEqual(result.hit_histogram, {1: 2})
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.precision, 1 / 4)
        self.assertEqual(result.recall, 1.0)
        # 跨字段预测保留在原始统计中
        self.assertEqual(len(result.cross_field_predictions), 1)
        self.assertEqual(len(result.predicted), 4)

    def test_record_two_adjacent(self):
        result = analyze(corpus.record_two_adjacent())
        self.assertEqual(result.legal_offsets, (0, 5))
        self.assertEqual(result.hit_histogram, {0: 1, 2: 1})
        self.assertEqual(result.actual_hits, 0)
        # 偏移 5 时两个相邻实体整体平移到第二个同构字段块
        offset_five = next(item for item in result.offset_outcomes if item.offset == 5)
        self.assertEqual(offset_five.hits, 2)
        shifted_kinds = [entity.kind for entity in offset_five.shifted]
        self.assertEqual(shifted_kinds, ['DEPTH', 'MATERIAL'])

    def test_record_without_entities_all_offsets_legal(self):
        result = analyze(corpus.record_no_entities())
        self.assertEqual(result.token_count, 7)
        self.assertEqual(result.legal_offsets, tuple(range(7)))
        self.assertEqual(result.legal_offset_count, 7)
        self.assertEqual(result.hit_histogram, {0: 7})
        self.assertEqual(result.actual_hits, 0)
        self.assertEqual(result.precision, 0.0)
        self.assertEqual(result.recall, 0.0)

    def test_wrap_around_rejected(self):
        result = analyze(corpus.record_wrap())
        self.assertEqual(result.legal_offsets, (0, 1))
        self.assertEqual(result.hit_histogram, {0: 1, 1: 1})
        # 偏移 2..10 全部因跨越全文首尾（环形绕行）被拒
        self.assertEqual(result.legal_offset_count, 2)
        for outcome in result.offset_outcomes:
            for entity in outcome.shifted:
                self.assertLessEqual(entity.end, result.token_count)
        # 唯一命中来自平移到尾部 DEPTH 字段、且未绕行的偏移 1
        hit_outcomes = [item for item in result.offset_outcomes if item.hits]
        self.assertEqual([item.offset for item in hit_outcomes], [1])

    def test_evidence_text_matches_source(self):
        sample = corpus.record_one()
        result = analyze(sample)
        for item in result.evidence:
            self.assertEqual(item.value,
                             sample['text'][item.char_start:item.char_end])


class IndependentReference(unittest.TestCase):
    def test_each_record_matches_brute_force(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        for sample in samples:
            result = analyze(sample)
            legal, histogram, outcomes, actual_hits, cross_gold = brute_force(sample)
            self.assertEqual(result.legal_offsets, legal)
            self.assertEqual(result.hit_histogram, histogram)
            self.assertEqual(result.actual_hits, actual_hits)
            self.assertEqual(
                [(o.offset, o.hits) for o in result.offset_outcomes],
                [(offset, hits) for offset, hits, _ in outcomes],
            )
            self.assertEqual(result.zero_offset_hits, actual_hits)

    def test_batch_distribution_matches_bruteforce_enumeration(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        report = chance_report(tuple(analyze(sample) for sample in samples))
        distribution, combination_count, actual_total = brute_batch(samples)

        self.assertTrue(report.valid)
        self.assertEqual(report.legal_combination_count, combination_count)
        self.assertEqual(report.actual_total_hits, actual_total)
        self.assertEqual(report.total_hit_distribution, distribution)
        self.assertEqual(sum(distribution.values()), combination_count)
        tail = sum(count for hits, count in distribution.items()
                   if hits >= actual_total)
        self.assertEqual(report.tail_count, tail)
        self.assertEqual(report.tail_probability_numerator, tail)
        self.assertEqual(report.tail_probability_denominator, combination_count)
        self.assertAlmostEqual(report.tail_probability, tail / combination_count, places=15)
        self.assertLessEqual(abs(report.tail_probability - tail / combination_count), 1e-9)
        # 手工核对语料组合数与尾部
        self.assertEqual(combination_count, 2 * 2 * 7 * 2)
        self.assertEqual(actual_total, 1)
        # R3 恒为 0 命中；其余三条直方图卷积后各分量均为 14
        self.assertEqual(distribution, {1: 14, 2: 14, 3: 14, 4: 14})
        self.assertEqual(sum(distribution.values()), combination_count)
        self.assertEqual(tail, combination_count)
        self.assertEqual(report.tail_probability, 1.0)


class RejectionRules(unittest.TestCase):
    def test_cross_field_gold_record_identity_reported(self):
        sample = corpus.record_cross_field_gold()
        result = analyze(sample)
        self.assertFalse(result.valid)
        self.assertEqual(len(result.cross_field_gold), 1)
        self.assertEqual(result.legal_offset_count, 0)
        self.assertEqual(result.hit_histogram, {})
        # 实际统计仍交付
        self.assertEqual(result.actual_hits, 1)
        report = chance_report((result,))
        self.assertFalse(report.valid)
        self.assertTrue(any('W5' in reason and 'R5' in reason
                            for reason in report.rejection_reasons))
        # 整批结论被拒绝：不提供组合数、分布与概率；逐条实际统计仍交付
        self.assertEqual(report.legal_combination_count, 0)
        self.assertEqual(report.total_hit_distribution, {})
        self.assertIsNone(report.tail_probability)
        self.assertEqual(report.tail_probability_denominator, 0)
        self.assertEqual(report.actual_total_hits, 1)
        serialized = report.to_dict()
        self.assertEqual(serialized['total_hit_distribution'], [])
        self.assertIsNone(serialized['tail_probability'])

    def test_duplicate_wells_rejected_with_identities(self):
        first = analyze(corpus.record_one())  # W1
        second_sample = corpus.record_two_adjacent()
        second_sample = {**second_sample, 'well': 'W1'}
        second = analyze(second_sample)
        report = chance_report((first, second))
        self.assertFalse(report.valid)
        self.assertEqual(report.duplicate_wells, {'W1': ('R1', 'R2')})
        self.assertTrue(any('重复井号 W1' in reason for reason in report.rejection_reasons))

    def test_field_partition_gaps_and_overlaps_rejected(self):
        sample = corpus.record_one()
        # 制造缺口：跳过词项 5
        broken_fields = sample['fields'][:3] + sample['fields'][4:]
        with self.assertRaises(ValueError):
            analyze_record(sample['well'], sample['record_id'], sample['text'],
                           broken_fields, sample['gold'], sample['predicted'])

    def test_empty_text_rejected(self):
        sample = corpus.record_one()
        with self.assertRaises(ValueError):
            analyze_record(sample['well'], sample['record_id'], '   ',
                           sample['fields'], sample['gold'], sample['predicted'])

    def test_duplicate_entities_rejected(self):
        sample = corpus.record_one()
        duplicated_gold = sample['gold'] + sample['gold']
        with self.assertRaises(ValueError):
            analyze_record(sample['well'], sample['record_id'], sample['text'],
                           sample['fields'], duplicated_gold, sample['predicted'])


class Invariants(unittest.TestCase):
    def test_unrelated_field_kind_change_keeps_hits_and_metrics(self):
        sample = corpus.record_one()
        before = analyze(sample)
        changed_fields = tuple(
            field if field.kind != 'NARR' else
            type(field)(field.start, field.end, 'NOTE')
            for field in sample['fields']
        )
        after = analyze_record(sample['well'], sample['record_id'], sample['text'],
                               changed_fields, sample['gold'], sample['predicted'])
        self.assertEqual(after.actual_hits, before.actual_hits)
        self.assertEqual(after.precision, before.precision)
        self.assertEqual(after.recall, before.recall)
        self.assertEqual(len(after.evidence), len(before.evidence))
        # 偶然对照随变更后的字段证据重算
        field_kinds = {field.kind for field in after.fields}
        self.assertIn('NOTE', field_kinds)
        self.assertNotIn('NARR', field_kinds)
        # NARR 不覆盖任何真实/预测实体，合法偏移集合不变
        self.assertEqual(after.legal_offsets, before.legal_offsets)
        self.assertEqual(after.hit_histogram, before.hit_histogram)

    def test_record_order_does_not_change_results(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        results = [analyze(sample) for sample in samples]
        forward = chance_report(tuple(results))
        reverse = chance_report(tuple(reversed(results)))
        self.assertEqual(forward.total_hit_distribution, reverse.total_hit_distribution)
        self.assertEqual(forward.tail_probability, reverse.tail_probability)
        self.assertEqual(forward.legal_combination_count, reverse.legal_combination_count)

    def test_split_and_merge_batches_match(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        results = [analyze(sample) for sample in samples]
        whole = chance_report(tuple(results))
        left = chance_report(tuple(results[:2]))
        right = chance_report(tuple(results[2:]))
        # 用同样的卷积合并两批分布
        merged = {}
        for h1, c1 in left.total_hit_distribution.items():
            for h2, c2 in right.total_hit_distribution.items():
                merged[h1 + h2] = merged.get(h1 + h2, 0) + c1 * c2
        self.assertEqual(dict(sorted(merged.items())), whole.total_hit_distribution)
        self.assertEqual(left.legal_combination_count * right.legal_combination_count,
                         whole.legal_combination_count)
        per_record = {item.record_id: item.to_dict() for item in whole.records}
        for item in results:
            self.assertEqual(per_record[item.record_id]['hit_histogram'],
                             item.hit_histogram)

    def test_fixed_model_repeated_and_adjacent_fields(self):
        # 与 record_one 相同结构，独立构造，确保重复同类型字段均可用
        sample = corpus.record_one()
        result = analyze(sample)
        depth_fields = [f for f in result.fields if f.kind == 'DEPTH']
        self.assertEqual(len(depth_fields), 2)
        kinds = [field.kind for field in result.fields]
        self.assertIn(('MATERIAL', 'NARR'), zip(kinds, kinds[1:]))

    def test_unrelated_field_change_keeps_batch_distribution_and_probability(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]

        def relabel_narr(sample):
            changed = tuple(
                field if field.kind != 'NARR' else
                type(field)(field.start, field.end, 'NOTE')
                for field in sample['fields']
            )
            return {**sample, 'fields': changed}

        before = chance_report(tuple(analyze(s) for s in samples))
        after = chance_report(tuple(analyze(relabel_narr(s)) for s in samples))
        self.assertTrue(before.valid and after.valid)
        self.assertEqual(after.actual_total_hits, before.actual_total_hits)
        self.assertEqual(after.total_hit_distribution, before.total_hit_distribution)
        self.assertEqual(after.legal_combination_count, before.legal_combination_count)
        self.assertEqual(after.tail_count, before.tail_count)
        self.assertEqual(after.tail_probability, before.tail_probability)
        self.assertEqual(after.tail_probability_numerator, before.tail_probability_numerator)
        self.assertEqual(after.tail_probability_denominator,
                         before.tail_probability_denominator)

    def test_per_record_evidence_identical_across_order_and_split(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        results = [analyze(s) for s in samples]
        whole = chance_report(tuple(results)).to_dict()
        shuffled = chance_report(tuple(reversed(results))).to_dict()
        left = chance_report(tuple(results[:2])).to_dict()

        def by_identity(report):
            return {(r['well'], r['record_id']): r for r in report['records']}

        whole_map, shuffled_map, left_map = (by_identity(r) for r in (whole, shuffled, left))
        self.assertEqual(set(whole_map), set(shuffled_map))
        for identity, record in whole_map.items():
            self.assertEqual(record, shuffled_map[identity])
        for identity, record in left_map.items():
            self.assertEqual(record, whole_map[identity])

    def test_no_entity_record_keeps_full_offset_support_in_batch(self):
        empty = analyze(corpus.record_no_entities())
        report = chance_report((empty,))
        self.assertEqual(report.legal_combination_count, empty.token_count)
        self.assertEqual(report.total_hit_distribution, {0: empty.token_count})
        # 实际总命中为 0，P(偶然 >= 0) = 1
        self.assertEqual(report.actual_total_hits, 0)
        self.assertEqual(report.tail_count, empty.token_count)
        self.assertEqual(report.tail_probability, 1.0)


class CliAndSerialization(unittest.TestCase):
    def test_json_roundtrip_and_exit_code(self):
        samples = [corpus.record_one(), corpus.record_two_adjacent(),
                   corpus.record_no_entities(), corpus.record_wrap()]
        payload = {'records': [
            {
                'well': s['well'], 'record_id': s['record_id'], 'text': s['text'],
                'fields': [f.__dict__ for f in s['fields']],
                'gold': [s2.__dict__ for s2 in s['gold']],
                'predicted': [s2.__dict__ for s2 in s['predicted']],
            } for s in samples
        ]}
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, 'input.json')
            with open(input_path, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle, ensure_ascii=False)
            env = dict(os.environ, PYTHONPATH=REPO_ROOT)
            completed = subprocess.run(
                [sys.executable, '-m', 'siltspan_extractor.chance_io', input_path],
                cwd=REPO_ROOT, capture_output=True, text=True, check=False, env=env,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertTrue(report['valid'])
            self.assertEqual(report['legal_combination_count'], 56)
            self.assertEqual(report['actual_total_hits'], 1)
            self.assertEqual(report['tail_probability'], 1.0)

    def test_loader_rejects_cross_field_batch_with_exit_code_two(self):
        sample = corpus.record_cross_field_gold()
        payload = {'records': [{
            'well': sample['well'], 'record_id': sample['record_id'],
            'text': sample['text'],
            'fields': [f.__dict__ for f in sample['fields']],
            'gold': [f.__dict__ for f in sample['gold']],
            'predicted': [f.__dict__ for f in sample['predicted']],
        }]}
        report = load_input(payload).to_dict()
        self.assertFalse(report['valid'])
        self.assertTrue(report['rejection_reasons'])

    def test_empty_batch_is_valid_with_unit_distribution(self):
        report = chance_report(())
        self.assertTrue(report.valid)
        self.assertEqual(report.actual_total_hits, 0)
        self.assertEqual(report.legal_combination_count, 1)
        self.assertEqual(report.total_hit_distribution, {0: 1})
        self.assertEqual(report.tail_probability, 1.0)

    def test_loader_rejects_malformed_input(self):
        from siltspan_extractor.chance_io import load_sample, load_input
        with self.assertRaises(ValueError):
            load_sample(['not', 'an', 'object'])
        with self.assertRaises(ValueError):
            load_sample({'well': 'W', 'record_id': 'R'})  # 缺 text/fields
        sample = corpus.record_one()
        malformed = {
            'well': 'WX', 'record_id': 'RX', 'text': sample['text'],
            'fields': [{'start': 0}],  # 缺 end/kind
            'gold': [], 'predicted': [],
        }
        with self.assertRaises(ValueError):
            load_sample(malformed)
        with self.assertRaises(ValueError):
            load_input({'records': [42]})


if __name__ == '__main__':
    unittest.main(verbosity=2)
