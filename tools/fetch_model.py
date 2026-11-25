# -*- coding: utf-8 -*-
# ============== 模块名称：fetch_model（模型获取脚本）==============
# 模块名由来：fetch = 拉取，model = embedding 向量模型。
# 用途：把 fastembed 需要的 embedding 权重下载到项目内缓存目录（models/fastembed），
#      让「首次运行」和「离线部署」都不依赖 huggingface.co 的连通性。
#
# 为什么需要这个脚本（三个坑，都是实测踩出来的）：
#   1. fastembed 默认把模型放在系统临时目录（Windows 下形如 %TEMP%\fastembed_cache），
#      而 Windows 磁盘清理会整目录删除，删掉后下次启动要重新下载约 90MB。
#   2. huggingface.co 在国内直连经常超时（ProxyError），官方下载路径走不通。
#      ModelScope 上存在同一份权重（仓库 Qdrant/bge-small-zh-v1.5），可直接拉取。
#   3. fastembed 的文档声称支持 FASTEMBED_CACHE_PATH 环境变量，但 0.9.1 实际没有实现，
#      因此缓存位置只能由代码显式传 cache_dir（见 kb_config.MODEL_CACHE_DIR）。
#
# 缓存结构（huggingface_hub 的本地缓存布局，fastembed 依赖它做离线加载）：
#   <dest>/models--Qdrant--bge-small-zh-v1.5/
#       ├── refs/main                          # 文本文件，内容就是下面 snapshots 的子目录名
#       └── snapshots/<revision>/              # 真正的模型文件
#               config.json  tokenizer.json  tokenizer_config.json
#               special_tokens_map.json  model_optimized.onnx
#
# 用法（在项目根目录执行）：
#   python tools/fetch_model.py                      # 默认从 ModelScope 下载
#   python tools/fetch_model.py --source hf-mirror   # 改走 HuggingFace 镜像
#   python tools/fetch_model.py --dest D:\shared\models   # 指定其它缓存目录
#   python tools/fetch_model.py --check              # 只做自检，不下载

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import requests

from kb_config import EMBED_MODEL_NAME, MODEL_CACHE_DIR

# 仓库坐标：fastembed 实际使用的是 Qdrant 整理过的 ONNX 版，不是 BAAI 原仓（原仓只有 PyTorch 权重）
HF_REPO = "Qdrant/bge-small-zh-v1.5"
# 需要下载的文件清单：模型本体 + 分词器 + 配置，缺任何一个都加载不了
MODEL_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model_optimized.onnx",
]
# snapshots 下的子目录名；用固定名字而非 commit sha，便于人看懂缓存里是什么
REVISION = "modelscope"

SOURCES = {
    "modelscope": "https://modelscope.cn/models/{repo}/resolve/master/{file}",
    "hf-mirror": "https://hf-mirror.com/{repo}/resolve/main/{file}",
}


def repo_dir(dest: Path) -> Path:
    """fastembed 的仓库缓存目录名规则：models--<owner>--<name>。"""
    return dest / ("models--" + HF_REPO.replace("/", "--"))


def snapshot_dir(dest: Path) -> Path:
    return repo_dir(dest) / "snapshots" / REVISION


def download_file(url: str, target: Path, expected_size: int | None = None) -> None:
    """流式下载到临时文件再改名，避免中断留下半个文件被误判为可用。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, timeout=60, stream=True) as r:
        r.raise_for_status()
        total = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
    if expected_size is not None and total != expected_size:
        tmp.unlink(missing_ok=True)
        raise IOError(f"大小不符：期望 {expected_size} 实得 {total}（{target.name}）")
    tmp.replace(target)


def fetch(dest: Path, source: str, force: bool = False) -> bool:
    """下载缺失的文件。返回 True 表示全部就绪。"""
    assert source in SOURCES, f"未知来源 {source}"
    url_tpl = SOURCES[source]
    snap = snapshot_dir(dest)

    # ModelScope 的 repo 文件列表接口能给出权威大小，用于校验下载完整性
    expected = {}
    if source == "modelscope":
        api = f"https://modelscope.cn/api/v1/models/{HF_REPO}/repo/files?Revision=master&Recursive=true"
        try:
            files = (requests.get(api, timeout=30).json().get("Data") or {}).get("Files") or []
            expected = {f["Path"]: f.get("Size") for f in files if f.get("Path")}
        except Exception as exc:
            print(f"[warn] 取文件清单失败，跳过大小预校验：{exc}")

    ok = True
    for name in MODEL_FILES:
        target = snap / name
        if target.exists() and not force:
            size = target.stat().st_size
            exp = expected.get(name)
            if exp is None or size == exp:
                print(f"[skip] {name} 已存在（{size:,} 字节）")
                continue
            print(f"[redo] {name} 大小异常（{size:,} != {exp:,}），重新下载")
        url = url_tpl.format(repo=HF_REPO, file=name)
        print(f"[get ] {name}  <- {url}")
        try:
            download_file(url, target, expected.get(name))
        except Exception as exc:
            print(f"[fail] {name}: {exc}")
            ok = False
    if not ok:
        return False

    # refs/main 决定 huggingface_hub 去哪个 snapshots 子目录找文件
    ref = repo_dir(dest) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION, encoding="utf-8")

    # files_metadata.json 是 fastembed 校验文件大小的依据；缺了它只是不做校验，仍可加载
    meta = {}
    for name in MODEL_FILES:
        p = snap / name
        if p.exists():
            meta[str(Path("snapshots") / REVISION / name)] = {"size": p.stat().st_size}
    (repo_dir(dest) / "files_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return True


def self_check(dest: Path) -> bool:
    """真正把模型加载起来并算一条向量，确认不是「文件在但加载不了」。"""
    try:
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name=EMBED_MODEL_NAME, cache_dir=str(dest), local_files_only=True)
        vec = list(model.embed(["模型自检"]))[0]
        print(f"[ ok ] 加载成功，维度 {len(vec)}")
        return True
    except Exception as exc:
        print(f"[fail] 自检未通过：{type(exc).__name__}: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 embedding 模型到项目内缓存目录")
    ap.add_argument("--source", default="modelscope", choices=sorted(SOURCES), help="下载源")
    ap.add_argument("--dest", default=str(MODEL_CACHE_DIR), help="缓存目录（默认取 kb_config.MODEL_CACHE_DIR）")
    ap.add_argument("--force", action="store_true", help="无视已有文件，全部重下")
    ap.add_argument("--check", action="store_true", help="只做加载自检，不下载")
    args = ap.parse_args()

    dest = Path(args.dest)
    print(f"模型   : {EMBED_MODEL_NAME}")
    print(f"来源   : {args.source}")
    print(f"目标   : {dest}")
    print()

    if not args.check:
        if not fetch(dest, args.source, args.force):
            print("\n下载未全部成功；可换源重试：python tools/fetch_model.py --source hf-mirror")
            return 1

    return 0 if self_check(dest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
