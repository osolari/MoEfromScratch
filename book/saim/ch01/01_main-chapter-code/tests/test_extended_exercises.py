"""Each additional reader exercise must execute its numerical checks."""
import pytest
from extended_exercises import EXERCISES


@pytest.mark.parametrize('solution', EXERCISES, ids=lambda fn: fn.__name__)
def test_exercise(solution):
    solution()
