"""Offline Chapter 12 regression tests. No third-party packages required."""
from copy import deepcopy
from itertools import combinations
from math import nan
import unittest
from unittest.mock import patch

from decoder import Decoder
from source import ABC, BIAS, C, E, SEEDS, T, Trial, checkpoint, prompts
from step_01_generate import Cache, generate
from step_02_batch import combine, group, profile
from step_03_cost import counts, macs, memory
from step_04_traffic import exchange, placement, simulate
from step_06_benchmark import measure
from torch_check import check_event, frontier


class RoutingLimits(unittest.TestCase):
    def test_placement_consumes_input_once(self):
        for pair in combinations(range(E), 2):
            self.assertEqual(placement(iter(pair)), placement(pair))
        with self.assertRaises(ValueError):
            placement(iter([0, 0]))

    def test_extreme_score_and_unbiased_weights(self):
        # The last two scores round to zero. Ranking still uses the bias.
        used = [[0]*E]
        _, routes = group([[-709., -710., -800., -810.]], [.2, .1, 0., 0.], used)
        self.assertEqual(routes[0]["ids"], [0, 1])
        self.assertAlmostEqual(routes[0]["gates"][0], .7310585786300049)
        self.assertEqual(used, [[1, 1, 0, 0]])
        with self.assertRaisesRegex(ValueError, "mass"):
            group([[-800.]*E], [0.]*E, used)
        self.assertEqual(used, [[1, 1, 0, 0]])
        _, rows = group([[0., 1., 2., -800.]], [0.]*E, [[0]*E])
        self.assertEqual(rows[0]["ids"], [2, 1])


class Generation(unittest.TestCase):
    def setUp(self):
        self.state = checkpoint()
        self.model = Decoder(self.state)

    def test_input_checks(self):
        for texts, steps in [([], 1), ([""], 1), (["a"]*2, 0), (["a", "bb"], 1),
                             (["a"*(T+1)], 1), (["?"], 1)]:
            with self.subTest(texts=texts, steps=steps), self.assertRaises(ValueError):
                generate(self.model, texts, steps)
        for size in (0, 17):
            with self.assertRaises(ValueError):
                prompts(size)
        with self.assertRaises(ValueError):
            checkpoint(999)

    def test_counter_and_cache_isolation(self):
        s = Cache(2)
        self.model.push([0, 1], s)
        self.assertEqual(s.n, 1)
        self.assertEqual([sum(row) for row in s.used], [2, 2])
        self.assertIsNot(s.used[0], s.used[1])
        self.assertEqual(len({id(seq) for layer in s.kv for seq in layer}), 4)
        with self.assertRaises(ValueError):
            self.model.push([0], s)
        for _ in range(T-1):
            self.model.push([0, 1], s)
        with self.assertRaises(ValueError):
            self.model.push([0, 1], s)
        self.assertEqual(s.n, T)
        self.assertTrue(all(len(seq) == T for layer in s.kv for seq in layer))

    def test_prompt_order_and_duplicates(self):
        before = deepcopy(self.state)
        a, b, c = prompts(3)
        reference = profile(self.model, 3)
        mixed = []
        generate(self.model, [c, b, b, a], 4, trace=mixed)
        for x, y in zip(reference, mixed, strict=True):
            for k in ("chosen", "routes", "logits"):
                self.assertEqual(y[k], [x[k][i] for i in (2, 1, 1, 0)])
        self.assertEqual(before, self.state)

    def test_overlapping_full_windows(self):
        # Include one extension which starts at full context without any short-cache step.
        for n in (1, T-1, T):
            texts = ["abcabcabcabc"[:n]]
            left, right = [], []
            a = generate(self.model, texts, 4, True, left)
            b = generate(self.model, texts, 4, False, right)
            self.assertEqual(a, b)
            for j, (x, y) in enumerate(zip(left, right, strict=True)):
                self.assertEqual(x["work"], n if not j else T if n+j >= T+1 else 1)
                for k in ("n", "routes", "logits", "chosen"):
                    self.assertEqual(x[k], y[k])

    def test_cache_and_full_decoder_all_seeds(self):
        # Exercise the same frontier conversion used by the optional tensor check
        # with an independent full-window scalar pass as the source of its data.
        decisions = 0
        for seed in SEEDS:
            state = checkpoint(seed)
            texts = prompts(16)
            for event in profile(Decoder(state), 16, 6):
                x = [[ABC.index(c) for c in s[-T:]] for s in texts]
                n = len(x[0])
                ref = Trial(BIAS, *state).run(x)
                m = ref.metrics[1]
                ids = m["ids"]
                gates = [[g[e] for e in row] for g, row in zip(m["gates"], ids, strict=True)]
                keep = [[e in s for e in row] for s, row in zip(m["served"], ids, strict=True)]
                candidate = frontier(ref.logits[n-1::n], ids, gates, keep, n)
                d, g = check_event(event, candidate)
                self.assertLessEqual(max(d, g), 1e-12)
                decisions += len(x)
                texts = [s+ABC[i] for s, i in zip(texts, candidate["chosen"], strict=True)]
        self.assertEqual(decisions, 480)

    def test_detect_trace_corruption(self):
        event = profile(self.model, 1, 1)[0]
        for field in ("ids", "served", "used", "gates", "logits", "chosen", "n"):
            changed = deepcopy(event)
            if field == "n":
                changed["n"] -= 1
            elif field == "logits":
                changed["logits"][0][0] += 1e-5
            elif field == "chosen":
                changed["chosen"][0] = -1
            elif field == "gates":
                changed["routes"][0][field][0] = nan
            else:
                changed["routes"][0][field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_event(event, changed)
        with self.assertRaises(ValueError):
            frontier([[0]], [], [], [], 2)


class Routing(unittest.TestCase):
    def test_stable_tie_and_unbiased_gates(self):
        used = [[0]*E, [C]*E]
        bins, rows = group([[0.]*E]*2, [0., 0., .5, 0.], used)
        self.assertEqual(rows[0]["ids"], [2, 0])
        self.assertEqual(rows[0]["gates"], [.5, .5])
        self.assertEqual(rows[0]["served"], [2, 0])
        self.assertEqual(rows[1]["served"], [])
        self.assertEqual(bins, [[(0, .5)], [], [(0, .5)], []])
        used[0][0] = 0
        self.assertEqual(rows[0]["used"][0], 1)

    def test_no_gate_redistribution(self):
        bins, rows = group([[0.]*E], [0.]*E, [[C, 0, 0, 0]])
        calls = []

        def expert(e, z):
            calls.append((e, z))
            return [[6.]]

        shared = [[2.]]
        self.assertEqual(rows[0]["served"], [1])
        self.assertEqual(combine([[1.]], bins, shared, expert), [[5.]])
        self.assertEqual(calls, [(1, [[1.]])])
        self.assertEqual(shared, [[2.]])

    def test_all_placements_return_identical_tokens_and_routes(self):
        state = checkpoint()
        original = profile(Decoder(state), 4, 6)
        for local in combinations(range(4), 2):
            simulated = profile(Decoder(state, dispatch=simulate(local)), 4, 6)
            self.assertEqual(original, simulated)
            matrix, work, size = exchange(original, local)
            self.assertEqual(sum(work), sum(len(row["served"]) for ev in original
                                            for row in ev["routes"]))
            self.assertEqual(size, 64*(matrix[0][1]+matrix[1][0]))

    def test_invalid_placements(self):
        for local in ((3,), (2, 2), (0, 4), (0, 1, 2)):
            with self.assertRaises(ValueError):
                placement(local)


class Accounting(unittest.TestCase):
    def test_capacity_and_context_bounds(self):
        for bad in (-1, 3, 1.5, True):
            with self.assertRaises(ValueError):
                counts(bad)
        for bad in (0, T+1, 2.5, False):
            with self.assertRaises(ValueError):
                macs(bad, 2)
        for args in ((0, 5, 2), (1, T+1, 2), (5, 1, 0)):
            with self.assertRaises(ValueError):
                memory(*args)

    def test_cost_differences(self):
        for n in range(1, T):
            for m in range(3):
                self.assertEqual(macs(n+1, m)-macs(n, m), 64)
                self.assertEqual(macs(n, m)-macs(n, 0), 768*m)
                self.assertEqual(counts(m)[2]-counts(0)[2], 768*m)
        self.assertEqual(memory(3, T, 4), tuple(2*x for x in memory(3, T, 2)))

    def test_alternating_timing_and_warmup(self):
        order = []

        def echo(model, texts, steps, reuse):
            order.append(reuse)
            return list(texts)

        # Each pair has two independent elapsed values. Drop the first pair.
        ticks = [0, 8, 8, 17, 17, 19, 19, 24, 24, 30, 30, 34]
        with patch("step_06_benchmark.generate", echo), \
                patch("step_06_benchmark.perf_counter_ns", side_effect=ticks):
            result = measure(None, ["a"], 1, repeats=2, warmups=1)
        self.assertEqual(order, [True, False, False, True, True, False])
        self.assertEqual(result, [dict(replay=2, cache=5), dict(replay=4, cache=6)])


if __name__ == "__main__":
    unittest.main()
