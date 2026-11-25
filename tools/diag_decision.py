"""决策取证工具：把 LingDT 每层实际收到的 state / questions 原样打印出来。

名称由来：diag = diagnostic（诊断）；decision = 决策模型的调用。

存在理由：当出现「决策模型选错页、漏选同名实体、过早停止扩展」时，
只看一个概率数字（例如「不值得继续扩展 0.40」）无法判断病因——
是模型能力不够？还是我们喂给它的候选描述里根本没写清楚？
本工具直接dump接口返回的 layers[].request，让「模型当时看到了什么」可查。

用法：
  python tools/diag_decision.py --case A01
  python tools/diag_decision.py --query "「docker」是什么？如果知识库里有多个同名实体，请分别列出。"

输出：
  - 终端打印每层的问题、注入键、重试次数、耗时，以及每个 choice/multi-choice 的候选描述
  - data/baseline/decision_dump.json 保存完整 layers（含 request 原文），可用编辑器细看
"""

import argparse
import json
import sys
from pathlib import Path

# 把项目根目录加入 import 路径（本脚本在 tools/ 下，模块都在上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kb_answer import KBAnswer      # noqa: E402
from kb_wiki import KBWikiAgent     # noqa: E402


def load_case_query(case_id: str) -> str:
    """从企业评测题库里按 id 取问题原文。"""
    cases_path = PROJECT_ROOT / "data" / "eval_cases_enterprise.json"
    for case in json.loads(cases_path.read_text(encoding="utf-8")):
        if case.get("id") == case_id:
            return case["query"]
    raise SystemExit(f"题库里没有 {case_id} 这个题号")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 LingDT 每层决策的完整请求与答案")
    parser.add_argument("--case", help="评测题库里的题号，如 A01")
    parser.add_argument("--query", help="直接给问题原文（与 --case 二选一）")
    parser.add_argument("--db", default=str(PROJECT_ROOT / "data" / "eval_lib" / "kb_index.db"))
    parser.add_argument("--qdrant", default=str(PROJECT_ROOT / "data" / "eval_lib" / "qdrant"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "baseline" / "decision_dump.json"))
    args = parser.parse_args()

    query = args.query or (load_case_query(args.case) if args.case else None)
    if not query:
        raise SystemExit("必须给 --case 或 --query")

    engine = KBAnswer(db_path=Path(args.db), qdrant_path=Path(args.qdrant))
    agent = KBWikiAgent(engine)

    # run_events 是生成器，最后一条 type='result' 的事件才带完整结果
    result = None
    for event in agent.run_events(query):
        if event.get("type") == "result":
            result = event.get("data")
    if not result:
        raise SystemExit("检索流程没有产出结果")

    api = result.get("decision_api") or {}
    calls = api.get("call_log") or []

    print(f"问题：{query}")
    print(f"停止原因：{result.get('stop_reason')}")
    print(f"证据页数：{len(result.get('evidence') or [])}　决策调用：{len(calls)} 次")
    print()
    print("最终读到的正文页：")
    for path in (result.get("evidence_paths") or [e.get("rel_path") for e in (result.get("evidence") or [])]):
        print(f"  - {path}")
    print()

    if not calls:
        print("⚠ 本次问答没有发生任何决策调用（走了目录回退路径），无可取证内容")
        return

    for call in calls:
        print("=" * 78)
        print(f"第 {call.get('round')} 轮　status={call.get('status')}　"
              f"usage={call.get('usage')}　总耗时 {call.get('latency_ms')} ms")
        if call.get("error"):
            print(f"错误：{call['error']}")
            continue

        # answers = 模型选了什么（含 confidence / probabilities）
        answers = call.get("answers") or {}
        for qid, answer in answers.items():
            print(f"  ↳ {qid} = {json.dumps(answer, ensure_ascii=False)}")
        if call.get("problems"):
            print(f"  ⚠ 校验问题：{call['problems']}")
        print()

        for layer in call.get("layers") or []:
            print(f"\n--- layer {layer.get('index')} ---")
            print(f"本层问题：{layer.get('questions')}　"
                  f"注入上游键：{layer.get('new_state_keys')}　"
                  f"attempts={layer.get('attempts')}　{layer.get('latency_ms')} ms")
            request = layer.get("request") or {}
            state = request.get("state") or {}
            print("收到的 state：")
            for key, value in state.items():
                text = str(value)
                print(f"  {key} = {text[:400]}{'…' if len(text) > 400 else ''}")

            questions = request.get("questions") or {}
            for qid, question in questions.items():
                criteria = question.get("criteria")
                if isinstance(criteria, dict):
                    print(f"  问题 {qid}（{question.get('type')}）候选 {len(criteria)} 项：")
                    for key, desc in criteria.items():
                        print(f"      [{key}] {str(desc)[:200]}")
                elif isinstance(criteria, list):
                    print(f"  问题 {qid}（{question.get('type')}）量表：{criteria}")

    # 完整结果落盘，含 answers / probabilities / layers.request 原文，便于逐字段核对
    evidence_pages = result.get("evidence") or []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({
            "query": query,
            "stop_reason": result.get("stop_reason"),
            "evidence_paths": [e.get("rel_path") for e in evidence_pages],
            "rounds": result.get("rounds"),
            "call_log": calls,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"\n完整取证已写入：{args.out}")


if __name__ == "__main__":
    main()
