"""Run the reader's scalar quota function in isolation on a machine without torch."""
import ast
from fractions import Fraction
import math
from pathlib import Path
import unittest

SRC = Path(__file__).resolve().parents[1] / "ch04/01_main-chapter-code/step_04_capacity.py"
tree = ast.parse(SRC.read_text())
tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "capacity"]
namespace = {"math": math, "Fraction": Fraction}
exec(compile(tree, str(SRC), "exec"), namespace)
capacity = namespace["capacity"]


class DecimalCapacity(unittest.TestCase):
    def test_exact_boundary(self):
        self.assertEqual(capacity(25, 4, 1.12), 7)
        self.assertEqual(capacity(25, 4, 1.12001), 8)
        self.assertEqual(capacity(25, 4, 1.11999), 7)

    def test_integer_oracle(self):
        for n in (1, 6, 16, 25, 63, 128):
            for experts in (1, 3, 4, 8):
                for hundredths in range(1, 201):
                    denominator = 100 * experts
                    expected = (hundredths * n + denominator - 1) // denominator
                    self.assertEqual(capacity(n, experts, hundredths / 100), expected)

    def test_invalid_settings(self):
        for value in (True, 0, -1, float('nan'), float('inf'), '2'):
            with self.assertRaises(ValueError):
                capacity(25, 4, value)


if __name__ == "__main__":
    unittest.main()
