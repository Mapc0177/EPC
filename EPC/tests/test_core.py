"""Synthetic contracts; no model, dataset, tokenizer download or neural import."""
import copy
import math
import unittest

import numpy as np

from epc import aggregation, evidence, ranking, source, windows


class ByteTokenizer:
    """Reversible one-byte pieces exercise mapping without pretrained assets."""
    byte_decoder = {chr(256 + byte): byte for byte in range(256)}
    special_tokens_map_extended = {}
    cls_token, sep_token, pad_token_id = "[CLS]", "[SEP]", 1

    def tokenize(self, code):
        return [chr(256 + byte) for byte in code.encode("utf-8")]

    def convert_tokens_to_ids(self, tokens):
        special = {self.cls_token: 0, self.sep_token: 2, "<encoder-only>": 3}
        return [special[token] if token in special else ord(token) - 252 for token in tokens]


def records():
    return [dict(sample_id="synthetic", row=0, source_sha256="0" * 64,
                 status="OK", probability_vulnerable=probability, threshold=.5,
                 features=[0., 1., 2., 3., 4., 5.],
                 native_raw_line_scores=[[2, 1.], [4, 0.], [6, -1.]])
            for probability in (.6, .7, .8)]


class SourceTests(unittest.TestCase):
    def test_byte_exact_utf8_and_physical_lines(self):
        code = '/* ignored\n * comment */\nint f() {\n // ignored\n const char *x = "// café";\n return 0;\n}\n'
        tokenizer = ByteTokenizer()
        tokens, mapping, events = source.official_token_map(code, tokenizer)
        rebuilt = b"".join(bytes(tokenizer.byte_decoder[c] for c in token) for token in tokens)
        self.assertEqual(rebuilt, code.encode("utf-8"))
        self.assertEqual(len(mapping), len(tokens))
        self.assertEqual(source.code_lines(code), [3, 5, 6, 7])
        self.assertEqual(events, [])
        self.assertEqual(source.uncomment(code).count("\n"), code.count("\n"))
        self.assertIn('"// café"', source.c_tokens(code))

    def test_mapping_refuses_byte_changes_or_missing_source(self):
        class Broken(ByteTokenizer):
            def tokenize(self, code):
                return super().tokenize("Y")
        with self.assertRaisesRegex(ValueError, "BYTE_MISMATCH"):
            source.official_token_map("X", Broken())
        class Truncated(ByteTokenizer):
            def tokenize(self, code):
                return super().tokenize(code[:-1])
        with self.assertRaisesRegex(ValueError, "COVERAGE_MISMATCH"):
            source.official_token_map("XY", Truncated())

    def test_only_declared_special_whitespace_is_consumed(self):
        class Added:
            lstrip, rstrip = True, False
            def __str__(self):
                return "X"
        class Declared:
            byte_decoder = {"X": ord("X")}
            special_tokens_map_extended = {"special": Added()}
            def tokenize(self, code):
                return ["X"]
        tokens, mapping, events = source.official_token_map(" \nX", Declared())
        self.assertEqual(tokens, ["X"])
        self.assertEqual(mapping, [[1]])
        self.assertEqual(events[0]["whitespace_hex"], "200a")
        self.assertEqual(events[0]["declared_behavior"], "lstrip")


class WindowTests(unittest.TestCase):
    def test_fixed_stride_and_last_window(self):
        self.assertEqual(windows.token_windows(0), [])
        self.assertEqual(windows.token_windows(508), [(0, 508)])
        self.assertEqual(windows.token_windows(509), [(0, 508), (254, 509)])
        self.assertEqual(windows.token_windows(1017),
                         [(0, 508), (254, 762), (508, 1016), (762, 1017)])
        for kwargs in ({"n": -1}, {"n": 10, "size": 510}, {"n": 10, "stride": 508}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                windows.token_windows(**kwargs)

    def test_owner_prefers_more_tokens_then_distance_then_earlier(self):
        choices, witness = windows.line_window_owners(
            [[], [0], [0], [1], [1]], {1, 2}, [(0, 4), (1, 5)])
        self.assertEqual(choices, {1: 0, 2: 1})
        self.assertEqual(witness[1]["token_count"], 2)
        choices, _ = windows.line_window_owners([[0]], {1}, [(0, 1), (0, 1)])
        self.assertEqual(choices, {1: 0})
        with self.assertRaisesRegex(ValueError, "NOT_COVERED"):
            windows.line_window_owners([[0]], {1}, [])

    def test_collapse_requires_owned_finite_scores_and_physical_ties(self):
        plan = dict(choices={7: 0, 3: 1}, witness={7: {}, 3: {}})
        result = windows.collapse_windows(plan, {0: {7: 1.}, 1: {3: 1.}})
        self.assertEqual(result["native_line_ranking"], [3, 7])
        self.assertEqual(result["native_raw_line_scores"], [[3, 1.], [7, 1.]])
        for scores in ({0: {7: 1.}}, {0: {7: float("nan")}, 1: {3: 1.}}):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                windows.collapse_windows(plan, scores)

    def test_detection_cap_does_not_truncate_localization_plan(self):
        native = windows.NativeWindows(ByteTokenizer())
        plan = native.source_plan("x;\n" * 2000)
        before = copy.deepcopy(plan)
        capped = aggregation.detection_plan(plan)
        self.assertGreater(len(plan["windows"]), 16)
        self.assertEqual(len(capped["windows"]), 16)
        self.assertEqual(capped["windows"], plan["windows"][:15] + plan["windows"][-1:])
        self.assertEqual(plan, before)
        self.assertLess(len(capped["choices"]), len(plan["choices"]))
        self.assertTrue(set(capped["choices"]).issubset(plan["choices"]))

    def test_arrays_have_512_tokens_and_unmapped_special_positions(self):
        native = windows.NativeWindows(ByteTokenizer())
        plan = native.source_plan("int x;\n")
        ids, lines = native.window_arrays(plan, 0)
        self.assertEqual(len(ids), 512)
        self.assertEqual(len(lines), 512)
        self.assertEqual(lines[:3], [-1, -1, -1])
        self.assertEqual(ids[:3], [0, 3, 2])
        self.assertTrue(all(line in (-1, 0) for line in lines))

    def test_six_detection_window_features(self):
        values = aggregation.window_summary([-1., 0., 2., 1.])
        expected = [-1., 2., .5, np.logaddexp.reduce([0., 1., 2.]),
                    math.sqrt(1.25), math.log1p(4)]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)
        for invalid in ([], [float("nan")], [[1.]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                aggregation.window_summary(invalid)


class EvidenceTests(unittest.TestCase):
    def test_three_replica_evidence_is_finite_and_30_dimensional(self):
        x, base = evidence.features(records())
        expected = float(np.mean([math.log(p / (1 - p)) for p in (.6, .7, .8)]))
        self.assertEqual(evidence.SEEDS, (20261122, 20261123, 20261124))
        self.assertEqual(x.shape, (30,))
        self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(base, expected, places=14)

    def test_replica_identity_count_and_status_must_agree(self):
        with self.assertRaises(ValueError):
            evidence.features(records()[:2])
        for field, value in (("sample_id", "other"), ("row", 1),
                             ("source_sha256", "1" * 64), ("status", "UNKNOWN")):
            mismatched = records()
            mismatched[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.features(mismatched)
        nonfinite = records()
        nonfinite[1]["features"][0] = float("nan")
        with self.assertRaises(ValueError):
            evidence.features(nonfinite)

    def test_detector_uses_strict_logit_threshold(self):
        _, base = evidence.features(records())
        frozen = dict(name="line_evidence", threshold=base,
                      head=dict(mu=[0.] * 30, sd=[1.] * 30, w=[0.] * 31))
        probability, prediction = evidence.F1Detector(frozen).predict(records())
        self.assertEqual(prediction, 0)
        self.assertAlmostEqual(probability, 1 / (1 + math.exp(-base)), places=14)
        frozen["threshold"] = float(np.nextafter(base, -np.inf))
        self.assertEqual(evidence.F1Detector(frozen).predict(records())[1], 1)

    def test_single_window_ranker_preserves_native_order_without_a_head(self):
        data = dict(lines=[9, 3, 7], x=[], prefix=[3], windows=1)
        # None fails immediately if a neural head or tensor interface is touched.
        result = ranking.orders(data, None, None, None)
        self.assertEqual(set(result), set(ranking.MODES))
        self.assertTrue(all(order == [9, 3, 7] for order in result.values()))


if __name__ == "__main__":
    unittest.main()
