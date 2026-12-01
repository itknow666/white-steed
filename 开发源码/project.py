"""根目录兼容入口：真正的实现在 tools/project.py。

这样在 开发源码 根目录直接 `python project.py check-env`（或 VS Code 里点运行）
都能用；两种写法等价。
"""
import runpy
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent / "tools"
sys.path.insert(0, str(TOOLS))
runpy.run_path(str(TOOLS / "project.py"), run_name="__main__")
