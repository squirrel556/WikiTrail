"""把路径送进 Windows 回收站（可恢复），不直接抹掉。

为什么不用 PowerShell 的 Remove-Item：那是真删除，不进回收站。
为什么不用 send2trash：本机实测走 legacy 后端，在中文/混合斜杠路径上报
ProcessLookupError [Errno 3]。
这里直接调 shell32.SHFileOperationW，参数 FO_DELETE + FOF_ALLOWUNDO 等价于
在资源管理器里按 Delete。

用法：python tools/_recycle.py <路径> [<路径> ...]
"""
import ctypes
import os
import sys
from ctypes import wintypes

FO_DELETE = 3
FOF_ALLOWUNDO = 0x0040
FOF_NOCONFIRMATION = 0x0010
FOF_NOERRORUI = 0x0400


class SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", wintypes.WORD),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def recycle(paths: list[str]) -> int:
    """把 paths 里的每一项送进回收站，返回 SHFileOperationW 的原始返回码。

    注意：返回码非 0 **不代表失败**，本机实测成功时也返回 2。
    判断是否成功必须用 os.path.exists 复验（见 __main__）。
    """
    abspaths = [os.path.abspath(p) for p in paths]
    # 多重字符串：每项以 \0 结尾，整体再补一个 \0
    pfrom = ctypes.create_unicode_buffer("\0".join(abspaths) + "\0")
    op = SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = ctypes.cast(pfrom, wintypes.LPCWSTR)
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI
    return ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))


if __name__ == "__main__":
    targets = sys.argv[1:]
    if not targets:
        print("用法: python tools/_recycle.py <路径> [<路径> ...]")
        sys.exit(2)
    for t in targets:
        if not os.path.exists(t):
            print(f"跳过（不存在）: {t}")
            continue
        code = recycle([t])
        gone = not os.path.exists(t)
        print(f"{'已进回收站' if gone else '仍存在'}  ret={code}  {t}")
