"""Use one CPU thread for the short matrix operations in the chapter tests."""
import pytest
import torch

from config import MiniDeepSeekMoEConfig
from step_03_decoder import example


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def tiny():
    return MiniDeepSeekMoEConfig(context=8, width=8, heads=2, hidden=16,
                                layers=3, routed=4, shared=2, shared_width=4,
                                capacity=2)


@pytest.fixture
def xy():
    return example()
