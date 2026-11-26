# -*- coding: utf-8 -*-
# ============== 测试环境：把临时目录挪进工作区 ==============
# 本机（DSH 沙箱）有三个坑，pytest 默认的 tmp_path 全部不可用：
#   1. 默认基目录 %TEMP%\dsh-xxxx\pytest-of-<user> 直接拒绝访问（WinError 5）；
#   2. --basetemp 指到仓库根会被 ACL 改坏，那个目录之后连 ls 都打不开（别再试）；
#   3. tempfile.mkdtemp 建出来的目录，再往里写文件是 PermissionError——用 os.makedirs 建就正常；
#   4. 工作区根带 Everyone:(CI)(DENY)(DC)，**目录删不掉**（文件可以）。
#
# 所以这里覆盖内置 tmp_path：每个用例在 .pytest_tmp2/ 下拿一个"本次运行唯一"的空目录。
# 目录用完不删（删不掉），下次运行换新的，因此不会出现"上次留下的子目录让 mkdir 报 FileExistsError"。
# 用法与内置 tmp_path 一致（返回一个空目录的 Path），测试代码不用改。

import os
import re
import time
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent / ".pytest_tmp2"
# 一次 pytest 会话一个运行标识：同一用例在不同运行之间不共享目录
RUN_ID = "%d-%d" % (int(time.time()), os.getpid())


@pytest.fixture
def tmp_path(request):
    BASE.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]", "_", request.node.name)[:50]
    path = BASE / (name + "-" + RUN_ID)
    os.makedirs(path, exist_ok=True)
    return path


# ============== W10 · 测试分账 marker（V2 §W10） ==============
# wiki_line：kb_ingest / kb_retrieval / kb_wiki 生态的测试；
# rag_line：kb_search 包 / kb_answer / kb_agent 的测试；
# kb_llm / kb_core / 建库底座（kb_parser/kb_chunker/kb_indexer/kb_vector）两边都算，
# 对应文件同时打两个 marker。验收命令分开跑：pytest -m wiki_line -q / pytest -m rag_line -q。


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "wiki_line: Wiki 线测试（kb_ingest / kb_retrieval / kb_wiki 生态）")
    config.addinivalue_line(
        "markers", "rag_line: RAG 线测试（kb_search 包 / kb_answer / kb_agent）")
