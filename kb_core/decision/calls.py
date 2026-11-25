# -*- coding: utf-8 -*-
# ============== 决策模型一次性调用入口（kb_core/decision/calls）==============
# 2026-11-25 从 kb_agent.py 迁出（检测报告 docs/notes/wiki-rag-coupling-audit.md 发现①）：
# load_dt_config / lingdt_decide 原是 kb_agent 里「为不改 kb_wiki.py 既有调用点而保留」的薄转发，
# 迁移后 kb_wiki.py 与 kb_agent.py 都从这里 import，kb_agent 不再给 Wiki 线转发任何东西。
# 函数名与签名保持不变：lingdt_decide(state, questions, edges, cfg) -> {"answers","usage","layers"}。

from kb_core.config import dt_config as _dt_config
from kb_core.decision.systemone import SystemOneProvider

def load_dt_config() -> dict:
    """读取决策服务配置（薄转发，真实实现在 kb_core.config.dt_config）。

    返回值形状保持不变（api_key / base_url / model / timeout），因为 kb_wiki.py 里有
    三处调用直接读 cfg["model"] 做展示与记录。改形状会连带动到检索流程，不值得。
    缺任何一项都直接报错，而不是带着半套配置发请求——403/404 排查成本远高于这里报错。
    """
    cfg = _dt_config()
    missing = [name for name in ("api_key", "base_url", "model") if not cfg.get(name)]
    if missing:
        raise RuntimeError(
            "未配置决策服务：" + "、".join(missing) + " 为空。"
            "请设置环境变量 KB_DT_API_KEY / KB_DT_BASE_URL / KB_DT_MODEL，"
            "或在 kb_settings.json 填写 dt_api_key / dt_base_url / dt_model"
            "（决策服务的地址与模型名没有内置默认值，必须由你填写）"
        )
    return cfg


def lingdt_decide(state: dict, questions: dict, edges: dict, cfg: dict) -> dict:
    """调用决策服务完成一组结构化决策（薄转发，真实实现在 kb_core/decision/systemone.py）。

    保留这个函数名的原因：kb_wiki.py 里有两处调用（选页、目录下钻）与这里一处（选检索方向），
    三处共用同一份实现正是这次重构的目的；改函数名会让 diff 变大而收益为零。

    参数 state / questions / edges / cfg 的含义见 kb_core/decision/provider.py 的接口文档。
    返回：{"answers", "usage", "layers"}，其中 answers 会被 kb_wiki.validate_dt_answers 再校验一遍。
    """
    provider = SystemOneProvider(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        model=cfg["model"],
        timeout=cfg.get("timeout", 30),
    )
    return provider.decide(state, questions, edges)
