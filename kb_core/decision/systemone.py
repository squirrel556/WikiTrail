# -*- coding: utf-8 -*-
# ============== 模块名称：systemone（/v1/systemone 协议客户端）==============
# 模块名由来：systemone 是接口路径里的名字，含义是「一次系统级整体决策」——
#   把一组互相有依赖的问题一次性提交，服务端按 DAG 分层执行后统一返回。
#
# 这个 adapter 同时服务两种部署：
#   1. 云端托管服务（地址与模型名由使用者填写，本仓库不内置任何厂商默认值）
#   2. 本地自托管（同一份 /v1/systemone 协议的开源实现）
# 两者差异只有 base_url 和 model 两个构造参数，代码一行都不用改——这正是
# SPEC 第 11 节「key 与协议分开」的落点：协议是一份，地址是配置。
#
# 所以本文件里**不允许**出现任何厂商域名或模型名的默认值。谁想用云端，
# 就在 kb_settings.json 或环境变量里填地址；代码层面保持中立。

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .provider import DecisionError, check_request

# 接口路径是协议的一部分（不是厂商信息），所以可以写在代码里：
# 只要对端实现了这个协议，路径就是这一个。
ENDPOINT_PATH = "/v1/systemone"


class SystemOneProvider:
    """走 /v1/systemone 协议的决策提供者。云端与本地共用。"""

    name = "systemone"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 30):
        """
        参数 base_url：服务根地址（如 https://your-host），不带 /v1/systemone 后缀。
        参数 api_key：Bearer 令牌。本地自托管常常不校验，可以填任意非空字符串，
                      但这里仍要求非空——留空多半意味着配置漏了，早点报错比 401 好排查。
        参数 model：模型标识。云端是平台上的模型名，本地是服务加载的权重名。
        参数 timeout：超时秒数。决策模型不生成文本，响应比大模型快约 10 倍，默认 30 秒足够。
        """
        if not base_url:
            raise DecisionError("未配置决策服务地址（dt_base_url / KB_DT_BASE_URL）")
        if not api_key:
            raise DecisionError("未配置决策服务密钥（dt_api_key / KB_DT_API_KEY）")
        if not model:
            raise DecisionError("未配置决策模型名（dt_model / KB_DT_MODEL）")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def decide(self, state: dict, questions: dict, edges: dict | None = None) -> dict:
        check_request(state, questions)
        # 请求体只有这三件套（对齐官方文档）。options.dag.edges 是本仓库早期
        # 自创字段：实测 2026-11-26 真实接口对非空 edges 直接返回业务错误
        # errorCode=1 invalid_request:dag_invalid；questions 之间相互独立评估
        # （官方口径），edges 形参仅为兼容 decide() 签名保留，不进请求体。
        payload = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        req = urllib.request.Request(
            self.base_url + ENDPOINT_PATH,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # HTTP 错误必须把响应体带出来。踩过的坑：模型名过期返回 403
            # {"error":{"type":"model_not_allowed"}}，如果不看响应体，很容易误判成密钥失效。
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:  # noqa: BLE001 —— 读响应体失败不该覆盖掉原始错误
                pass
            raise DecisionError(f"决策接口 HTTP {exc.code}：{body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise DecisionError(f"决策接口连接失败（{self.base_url}）：{exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise DecisionError(f"决策接口返回的不是合法 JSON：{exc}") from exc

        # 业务错误码：HTTP 200 也可能带错误，必须单独判一次
        if data.get("errorCode", 0) != 0:
            raise DecisionError(f"决策接口返回业务错误（errorCode={data.get('errorCode')}）："
                                f"{json.dumps(data, ensure_ascii=False)[:800]}")
        if not isinstance(data.get("answers"), dict):
            raise DecisionError(f"决策接口响应缺少 answers 字段："
                                f"{json.dumps(data, ensure_ascii=False)[:800]}")
        return data
