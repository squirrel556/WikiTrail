# -*- coding: utf-8 -*-
# ============== 模块名称：openai_compat（决策降级 adapter）==============
# 模块名由来：openai_compat = OpenAI compatible（兼容 OpenAI 的 chat/completions 协议）。
#
# 它存在的唯一理由：用户只配了一个大模型 key（DeepSeek / 通义 / 本地 vLLM 都行），
# 没有决策模型。这时候系统不能直接瘫掉——「选页」这件事还能用普通大模型勉强做，
# 只是慢、贵、且准确率低（实测见 docs/BASELINE.md：纯 LLM 方案的引用正确率明显更差）。
#
# 定位要写清楚，否则会误导使用者：
#   这是**降级路径**，不是等价替代。它把结构化决策退化成「让大模型按格式输出 JSON」，
#   靠提示词 + JSON mode + Pydantic 三层约束尽量贴近协议，但：
#     - 一次决策要几百到上千 token（决策模型只要几十）
#     - 多选题会漏选/多选，需要程序侧再过一遍 validate_answers
#     - 同样的请求两次结果可能不同（决策模型的分层打分相对稳定）
#   所以 build_provider() 的优先级永远是：有决策 key 走 systemone，没有才走这里。
#
# 为什么自带一个极简 chat 客户端（不 import kb_agent.chat_completion）：
#   kb_agent 是上层的智能体编排模块，决策层反过来 import 它会造成循环依赖
#   （kb_agent → 决策层 → kb_agent），也让「决策层可独立测试」这件事失效。
#   kb_agent.chat_completion 还会顺手写全局 LAST_LLM_USAGE 快照，那个副作用是给
#   评测统计作答 token 用的，不该混进决策调用。所以这里只放 30 行必要代码。

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .provider import (
    CHOICE,
    MULTI_CHOICE,
    NOUL,
    SCORE,
    DecisionError,
    check_request,
    describe_request,
    validate_answers,
)

# 重试上限：与 SPEC 7.5 一致（带错重试 ≤3 次）。再多就是在烧钱赌运气，
# 校验不过说明提示词或模型能力有问题，应该暴露出来而不是无限重试。
MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """你是一个结构化决策器。你的任务不是写文章，而是对给定的问题逐条给出取值。

规则：
1. 只输出一个 JSON 对象，不要输出任何解释文字，不要用 Markdown 代码块包裹。
2. 顶层只有 answers 一个字段，形状为 {"answers": {"<问题id>": {"type": "<题型>", ...}}}。
3. 每一条答案都必须带 type 字段，值必须与题面给出的题型完全一致。
4. 各题型要给的字段：
   - choice        → "choice": "<候选 id>"
   - multi-choice  → "choices": ["<候选 id>", ...]（可以多选，也可以为空数组）
   - noul          → "noul": 0 到 1 之间的小数（不是百分数，不要写 85，要写 0.85）
   - score         → "score": 整数，取值在题面量表的编号范围内
5. 候选 id 只能从题面列出的候选里挑，不许自己编。
6. 每条答案可以附一个 "reason" 字段写一句理由，中文，不超过 40 字。

判断依据只有题面给出的场景事实。不要引入外部知识，不要猜测未给出的信息。"""


class OpenAICompatProvider:
    """把 /v1/systemone 的请求翻译成一次 chat/completions 调用。"""

    name = "openai-compat"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 60,
                 temperature: float = 0.0):
        """
        参数 temperature：默认 0（尽量确定）。决策要的是可复现的选择，
        温度高了同一批候选两次选出不同页，评测就没法做对比。
        """
        if not base_url or not api_key or not model:
            raise DecisionError("降级决策路径需要完整的 llm_base_url / llm_api_key / llm_model")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    # ---------- 内部：一次最简 chat 调用 ----------

    def _chat(self, messages: list[dict]) -> tuple[str, dict]:
        """返回 (模型输出的正文, usage)。失败抛 DecisionError。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            # JSON 输出模式：保证是合法 JSON（不保证字段对，字段由 validate_answers 兜）
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # noqa: BLE001
                pass
            raise DecisionError(f"作答模型 HTTP {exc.code}：{body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise DecisionError(f"作答模型连接失败（{self.base_url}）：{exc.reason}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise DecisionError(f"作答模型响应缺少 choices[0].message.content：{exc}") from exc
        usage = data.get("usage") or {}
        return content, {"input_tokens": int(usage.get("prompt_tokens") or 0),
                         "output_tokens": int(usage.get("completion_tokens") or 0)}

    # ---------- 对外：与 systemone adapter 同签名 ----------

    def decide(self, state: dict, questions: dict, edges: dict | None = None) -> dict:
        check_request(state, questions)
        user_prompt = self._build_prompt(state, questions, edges)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}]

        total_usage = {"input_tokens": 0, "output_tokens": 0}
        last_problems: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            content, usage = self._chat(messages)
            total_usage["input_tokens"] += usage["input_tokens"]
            total_usage["output_tokens"] += usage["output_tokens"]

            answers, problems = self._parse(content, questions)
            if answers is not None and not problems:
                return {"answers": answers, "usage": total_usage,
                        "layers": [{"attempt": attempt, "degraded": True,
                                    "note": "openai-compat 降级路径：答案由普通大模型给出"}]}
            last_problems = problems or ["输出无法解析为 JSON 对象"]

            # 带错重试：把具体问题回灌给模型，比「请重新输出」有效得多。
            # 实测最有效的三种纠错提示是「缺字段」「候选 id 不存在」「概率写成了百分数」，
            # 所以校验器给出的 problems 要原样贴进去，不能只留一句概括。
            if attempt < MAX_ATTEMPTS:
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": (
                        "你上一轮的输出有以下问题：\n- " + "\n- ".join(last_problems)
                        + "\n请重新输出完整 JSON，只输出 JSON。")},
                ]

        raise DecisionError("降级决策路径连续 " + str(MAX_ATTEMPTS) + " 次输出不合规："
                            + "；".join(last_problems))

    # ---------- 内部：提示词与解析 ----------

    def _build_prompt(self, state: dict, questions: dict, edges: dict | None) -> str:
        """把决策请求渲染成提示词。

        复用 provider.describe_request 是刻意的：降级前后「问的是什么」必须字面一致，
        否则一旦效果变差，就分不清是「模型不行」还是「提示词漏了信息」。
        """
        return describe_request(state, questions, edges) + (
            "\n请按下面的形状输出（问题 id 必须与上面完全一致）：\n"
            + self._shape_hint(questions)
        )

    def _shape_hint(self, questions: dict) -> str:
        """给出一份与当前问题集对应的空壳示例，比抽象描述更容易照抄。"""
        sample = {}
        for qid, q in questions.items():
            qtype = q.get("type")
            if qtype == CHOICE:
                sample[qid] = {"type": qtype, "choice": "<候选 id>", "reason": ""}
            elif qtype == MULTI_CHOICE:
                sample[qid] = {"type": qtype, "choices": ["<候选 id>"], "reason": ""}
            elif qtype == NOUL:
                sample[qid] = {"type": qtype, "noul": 0.0, "reason": ""}
            else:  # SCORE
                sample[qid] = {"type": qtype, "score": 0, "reason": ""}
        return json.dumps({"answers": sample}, ensure_ascii=False, indent=2)

    def _parse(self, content: str, questions: dict) -> tuple[dict | None, list[str]]:
        """解析 + 校验。返回 (answers, problems)；answers 为 None 表示连 JSON 都不是。"""
        text = (content or "").strip()
        # 有些模型即使开了 json_object 也会裹一层 ```json，这里兜一下
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[1] if "\n" in text else text
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None, ["输出不是合法 JSON"]
        if not isinstance(data, dict):
            return None, ["顶层必须是 JSON 对象"]

        raw_answers = data.get("answers")
        if not isinstance(raw_answers, dict):
            # 有的模型会把 answers 直接摊平在顶层，这种情况按顶层处理，别浪费一次重试
            raw_answers = {k: v for k, v in data.items() if k in questions}

        valid, problems = validate_answers(questions, raw_answers)
        missing = [qid for qid in questions if qid not in valid]
        if missing:
            problems.append(f"缺少或不合规的答案：{missing}")
        # 多选题允许空数组（模型判断这批候选都不值得读），这是合法答案，不是缺失
        return (valid if not problems else None), problems
