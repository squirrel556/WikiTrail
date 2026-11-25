# -*- coding: utf-8 -*-
# pytest 的项目根锚点。
# 作用：让 `python -m pytest` 无论从哪个目录启动，都能 `from kb_ingest.schema import ...`。
# 没有这个文件时，pytest 只会把 tests/ 加进 sys.path，包导入会失败。
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
