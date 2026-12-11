"""Notebook 的快速冒烟配置；默认保留完整教学实验参数。"""
import os
from pathlib import Path


QUICK_RUN = os.environ.get("NNDL_QUICK_RUN") == "1"


def run_value(full, quick):
    """选择完整实验或快速检查的参数。"""
    return quick if QUICK_RUN else full


def output_path(path):
    """快速检查产物保存在当前章节的 .outputs/quick/，与正式实验隔离。"""
    path = Path(path)
    if QUICK_RUN:
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("快速运行产物须使用当前章节内的相对路径")
        path = Path(".outputs/quick") / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
