"""在独立工作副本中顺序执行 Notebook，验证快速模式而不覆盖原实验产物。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager


PYTORCH_ROOT = Path(__file__).resolve().parents[1]


def chapter_number(path):
    return int(re.match(r"chap(\d+)", path.name).group(1))


def prepare_workspace(folders, target):
    """只复制实现和所需输入缓存；所有训练输出留在新工作副本中。"""
    shutil.copytree(PYTORCH_ROOT / "nndl", target / "nndl",
                    ignore=shutil.ignore_patterns("__pycache__"))
    numbers = {chapter_number(folder) for folder in folders}
    datasets = []
    if numbers & {6, 8}:
        datasets.append("imdb")
    if 8 in numbers:
        datasets += ["lcqmc", "bert-base-chinese"]
    for name in datasets:
        source = PYTORCH_ROOT / "datasets" / name
        if source.exists():
            shutil.copytree(source, target / "datasets" / name)
    notebooks = []
    for folder in folders:
        work = target / folder.name
        work.mkdir(parents=True)
        for source in sorted(folder.glob("*.ipynb")):
            destination = work / source.name
            shutil.copy2(source, destination)
            notebooks.append(destination)
        # Cora / PROTEINS缓存和预训练原始文本可以复用；不复制已有模型权重。
        for name in ("data", "tinyshakespeare.txt"):
            source = folder / name
            if source.is_dir():
                shutil.copytree(source, work / name)
            elif source.is_file():
                shutil.copy2(source, work / name)
    return notebooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapters", default="1", help="逗号分隔章号，或 all；默认1")
    parser.add_argument("--timeout", type=int, default=300, help="每个代码单元的超时秒数")
    parser.add_argument("--output-dir", type=Path,
                        default=PYTORCH_ROOT.parent / ".outputs" / "smoke")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout 必须为正数")
    try:
        wanted = set(range(1, 11)) if args.chapters == "all" else {
            int(value) for value in args.chapters.split(",")
        }
    except ValueError:
        parser.error("--chapters 应为逗号分隔的1至10，或 all")
    if not wanted or not wanted <= set(range(1, 11)):
        parser.error("章号须在1至10之间")
    folders = sorted((p for p in PYTORCH_ROOT.glob("chap*")
                      if p.is_dir() and chapter_number(p) in wanted), key=chapter_number)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.output_dir.resolve()))
    work_root = run_dir / "work" / "pytorch"
    notebooks = prepare_workspace(folders, work_root)
    kernel_root = run_dir / "kernels"
    kernel_dir = kernel_root / "nndl-smoke"
    kernel_dir.mkdir(parents=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "NNDL smoke", "language": "python",
    }), encoding="utf-8")
    env = dict(os.environ, NNDL_QUICK_RUN="1", MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(work_root) + os.pathsep + env.get("PYTHONPATH", "")
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "quick_run": True, "notebooks": [],
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "numpy", "nbclient", "ipykernel")},
    }
    print(f"Results: {run_dir}", flush=True)
    failed = False
    for path in notebooks:
        relative = path.relative_to(work_root)
        print(f"RUN {relative}", flush=True)
        nb = nbformat.read(path, as_version=4)
        manager = AsyncKernelManager(kernel_name="nndl-smoke",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
        client = NotebookClient(nb, km=manager, timeout=args.timeout, allow_errors=False)
        entry = {"notebook": relative.as_posix()}
        started = time.monotonic()
        try:
            client.execute(cwd=str(path.parent), env=env, cleanup_kc=True)
            entry["status"] = "passed"
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            failed = True
        finally:
            entry["seconds"] = round(time.monotonic() - started, 2)
            entry["executed_cells"] = client.code_cells_executed
            output = run_dir / "executed" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, output)
            report["notebooks"].append(entry)
            (run_dir / "summary.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{entry['status'].upper()} {relative} ({entry['seconds']}s)", flush=True)
        if failed:
            print(entry["error"], file=sys.stderr)
            break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
