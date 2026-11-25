# -*- coding: utf-8 -*-
# ============== 模块名称：router（两级路由：先选库，再选路径）==============
# 模块名由来：router = 路由器。用户一句话进来，先决定"去哪个库"，再决定"怎么找"。
#
# 两级分别做什么（SPEC 第 9 节）：
#   第一级 选库：读注册表 → 0 个库报错 / 1 个库直接用 / 2 个以上才调决策模型。
#   第二级 选路径：决定走 rag（原文证据）、wiki（枢纽页摘要）还是 hybrid（两路都走）。
#
# 两个关键决定（用户 2026-11-21 拍板，别改回去）：
#   1. 只有 1 个库时**跳过选库**，不花钱调模型——本机当前就 1 个小小红书库，
#      为它调一次模型纯属浪费。只有 2 个库以上才值得让模型挑。
#   2. 第二级**默认 hybrid、不调模型**。调研过 Karpathy LLM Wiki 生态：智能体
#      判断的是"读哪几页"（那是 T8 决策层干的活），不是"走哪条检索路"。
#      默认两路都召回、交给 T8 挑页，既不新增费用，也不会像"模型选路径"那样
#      在两层决策叠加后放大 T8 已暴露的"换说法判错"风险。
#      select_path 留成独立函数，将来要接模型选路只改这一处。
#
# 空注册表怎么处理（SPEC 第 9 节写了两条，看似矛盾其实各有场景）：
#   - auto_register=True（默认）：空表时自动登记 default 库，对应"首次拖入文件夹"。
#   - auto_register=False：空表直接报错，对应"路由时库列表为空不静默失败"。
#   测试用后者验证错误分支，避免造数据时误写真实注册表。

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from kb_core.config import try_build_provider
from kb_core.decision.provider import (
    CHOICE, DecisionError, check_request, validate_answers,
)

# 注册表位置与 SPEC 第 9 节一致（项目内 data 目录，不是 kb_library 用的 AppData 那份）。
DEFAULT_REGISTRY = Path("data/knowledge_bases/registry.json")

# 路径枚举（SPEC 第 9 节）。rag=原文证据，wiki=枢纽页摘要，hybrid=两路都走。
PathKind = Literal["rag", "wiki", "hybrid"]
VALID_PATHS = ("rag", "wiki", "hybrid")
DEFAULT_PATH: PathKind = "hybrid"

# 决策答案不合规时的重试次数（SPEC 第 9 节：≤3 次）。
MAX_RETRIES = 3


# ---------------- 数据契约 ----------------

class LibraryRecord(BaseModel):
    """注册表里一条知识库记录。

    只要求 id 必填——注册表是给人维护的 JSON，name/description 可能缺；
    它们只用于给模型渲染选项说明，缺了不影响选库。
    """
    id: str = Field(min_length=1)
    name: str = ""
    description: str = ""

    @field_validator("id", "name", "description")
    @classmethod
    def _strip(cls, v: str) -> str:
        return (v or "").strip()


class LibrarySelection(BaseModel):
    """第一级输出（SPEC 第 9 节第一段 JSON）。"""
    library: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class PathSelection(BaseModel):
    """第二级输出（SPEC 第 9 节第二段 JSON）。"""
    path: PathKind
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


@dataclass
class RouteResult:
    """路由最终结果。字段可直接写进日志与前端响应。

    used_model 用来标示这次有没有花钱调决策模型——单库跳过与默认 hybrid 都是 False。
    degraded 为 True 时表示模型没给出合规答案，已退回"第一个库 + hybrid"兜底。
    """
    library: str
    path: PathKind
    confidence: float
    reason: str
    used_model: bool = False
    degraded: bool = False
    degradation_reason: str = ""


# ---------------- 注册表 ----------------

def load_registry(
    path=DEFAULT_REGISTRY,
    *,
    auto_register: bool = True,
) -> list[LibraryRecord]:
    """读注册表并校验。坏条目跳过（不让一条脏数据卡死整个路由）。

    空表处理：
      auto_register=True  → 写入一条 id=default 的记录并返回它（首次使用）；
      auto_register=False → 抛 ValueError（明确报错，不静默失败）。
    """
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = []
    if not isinstance(raw, list):
        raise ValueError(f"知识库注册表格式错误（应为数组）：{p}")

    records: list[LibraryRecord] = []
    for item in raw:
        try:
            rec = LibraryRecord.model_validate(item)
        except Exception:
            continue                      # 脏条目跳过，不让单条坏数据卡死路由
        if rec.id and all(r.id != rec.id for r in records):
            records.append(rec)

    if records:
        return records

    if not auto_register:
        raise ValueError(f"知识库注册表为空：{p}。请先拖入一个文件夹建立知识库。")

    default = LibraryRecord(id="default", name="默认知识库", description="用户导入的主知识库")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([default.model_dump()], ensure_ascii=False, indent=2),
                     encoding="utf-8")
    except OSError:
        pass                              # 只读环境下写不进去也无妨，内存里仍可用它路由
    return [default]


# ---------------- 第一级：选库 ----------------

def select_library(
    query: str,
    records: list[LibraryRecord],
    provider=None,
    *,
    max_retries: int = MAX_RETRIES,
) -> tuple[LibrarySelection, bool, bool, str]:
    """选库。返回 (选择, 是否调了模型, 是否降级, 降级原因)。

    0 个库由调用方（load_registry）保证不会出现，这里只处理 1 与 2+：
      1 个库 → 直接选中，零成本；
      2+ 个库 → 用 CHOICE 题型让模型从 id 里选一个，答案不合规就重试，
                仍失败则降级到第一个库并标注原因。
    """
    if not records:
        raise ValueError("选库时注册表为空（调用方应先处理空状态）")

    if len(records) == 1:
        only = records[0]
        return (LibrarySelection(library=only.id, confidence=1.0,
                                 reason="只有一个知识库，跳过选库"),
                False, False, "")

    # provider 由调用方注入；没注入时现场构造（构造失败=没配密钥，走降级）
    if provider is None:
        provider, err = try_build_provider()
        if provider is None:
            return (LibrarySelection(library=records[0].id, confidence=0.0,
                                     reason="决策模型不可用，降级到第一个知识库"),
                    False, True, err or "决策模型不可用")

    criteria = {
        r.id: "、".join(filter(None, [r.name, r.description])) or r.id
        for r in records
    }
    questions = {
        "library": {
            "type": CHOICE,
            "instructions": "用户这句话应该去哪个知识库里找资料？只选一个。",
            "criteria": criteria,
        }
    }
    state = {"situation": query, "libraries": [r.id for r in records]}

    problems: list[str] = []
    for _ in range(max(1, max_retries)):
        try:
            check_request(state, questions)
            resp = provider.decide(state, questions, None)
        except Exception as exc:   # 决策不可用时统一降级，不中断问答
            problems.append(str(exc))
            break
        valid, issues = validate_answers(questions, resp.get("answers") or {})
        if "library" in valid:
            ans = valid["library"]
            try:
                conf = float(ans.get("confidence", 1.0))
            except (TypeError, ValueError):
                conf = 1.0
            return (LibrarySelection(library=str(ans["choice"]),
                                     confidence=max(0.0, min(1.0, conf)),
                                     reason="决策模型选择的库"),
                    True, False, "")
        problems.extend(issues)

    fallback = records[0].id
    detail = "；".join(dict.fromkeys(problems))[:200] or "答案不合规"
    return (LibrarySelection(library=fallback, confidence=0.0,
                             reason="决策失败，降级到第一个知识库"),
            True, True, detail)


# ---------------- 第二级：选路径 ----------------

def select_path(
    query: str,
    library: str,
    path: PathKind = DEFAULT_PATH,
) -> PathSelection:
    """选检索路径。默认 hybrid，不调模型（理由见文件头）。

    固定值可显式传入；传了枚举外的值直接报错——这类配置错误不该静默吞掉。
    query / library 暂不参与判断，保留参数是为了将来接模型选路时调用方不用改签名。
    """
    if path not in VALID_PATHS:
        raise ValueError(f"未知检索路径 {path!r}，只接受 {VALID_PATHS}")
    return PathSelection(
        path=path,
        confidence=1.0,
        reason="默认两路都召回，选页交给 T8 决策层",
    )


# ---------------- 公开入口 ----------------

def route(
    query: str,
    *,
    registry_path=DEFAULT_REGISTRY,
    provider=None,
    path: PathKind = DEFAULT_PATH,
    auto_register: bool = True,
) -> RouteResult:
    """两级路由公开入口。

    参数 provider：显式注入决策提供者（测试与本地部署用）；None 时按配置现场构造。
    参数 path：第二级路径，默认 hybrid；显式指定 rag/wiki 时跳过判断直接用。
    参数 auto_register：空注册表时是否自动登记 default（见 load_registry）。
    """
    records = load_registry(registry_path, auto_register=auto_register)
    lib, used_model, degraded, deg_reason = select_library(
        query, records, provider)
    psel = select_path(query, lib.library, path)
    return RouteResult(
        library=lib.library,
        path=psel.path,
        confidence=min(lib.confidence, psel.confidence),
        reason=f"{lib.reason}；{psel.reason}",
        used_model=used_model,
        degraded=degraded,
        degradation_reason=deg_reason,
    )
