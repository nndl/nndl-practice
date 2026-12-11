"""从 Notebook 读取实际定义；不执行下载、绘图或完整训练单元。"""
import ast
import json
from pathlib import Path


def load_notebook_definitions(relative_path, names, namespace=None):
    """按原顺序加载指定顶层函数/类；同名定义保留 Notebook 最后一次定义。"""
    path = Path(__file__).resolve().parents[1] / relative_path
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = dict(namespace or {})
    found = set()
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        definitions = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ]
        if definitions:
            module = ast.Module(body=definitions, type_ignores=[])
            exec(compile(module, f"{path}:cell-{index}", "exec"), namespace)
            found.update(node.name for node in definitions)
    missing = set(names) - found
    if missing:
        raise ValueError(f"{path} 缺少定义：{sorted(missing)}")
    return namespace
