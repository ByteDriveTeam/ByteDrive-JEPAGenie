"""让小规模 CPU 物理测试使用可重复的单线程设置。

模块: tests/conftest.py
依赖: pytest, torch
读取配置: —
对外接口: cpu_threads
"""

import pytest
import torch


@pytest.fixture(scope='session', autouse=True)
def cpu_threads():
    """隔离测试对 PyTorch 线程数的临时调整。"""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
