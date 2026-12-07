"""Read the controller program catalog without the native SDK JSON parser.

Protocol: https://develop.realman-robotics.com/robot/json/onlineProgram/
Only get_program_trajectory_list is sent by this module.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Callable


PROGRAM_PAGE_SIZE = 10
MAX_PROGRAMS = 100
MAX_RESPONSE_BYTES = 256 * 1024
RESPONSE_TIMEOUT_S = 5.0


class ProgramCatalogError(RuntimeError):
    pass


def query_program_catalog(
    host: str,
    port: int,
    *,
    should_stop: Callable[[], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Read one complete snapshot in small pages, handling fragmented TCP data.

    Python owns the response buffer, so long generated names and catalogs larger
    than the vendor DLL's receive buffer never enter its C parser.  An incomplete,
    repeated or malformed page fails closed: an unknown ID must not be treated
    as a free slot and overwritten.
    """
    programs: dict[int, dict[str, Any]] = {}
    expected_total: int | None = None
    try:
        with socket.create_connection((host, int(port)), timeout=RESPONSE_TIMEOUT_S) as connection:
            with connection.makefile("rb") as stream:
                # Some firmware returns fewer entries than requested.  At most
                # 100 one-entry pages plus an empty final page are possible.
                for page in range(1, MAX_PROGRAMS + 2):
                    if should_stop is not None and should_stop():
                        raise ProgramCatalogError("轨迹预载已取消")
                    if progress is not None:
                        progress(f"查询程序列表第 {page} 页（每页 {PROGRAM_PAGE_SIZE} 条，Python JSON）")
                    connection.sendall(
                        (json.dumps({
                            "command": "get_program_trajectory_list",
                            "page_num": page,
                            "page_size": PROGRAM_PAGE_SIZE,
                            "vague_search": "",
                        }) + "\r\n").encode("utf-8")
                    )
                    deadline = time.monotonic() + RESPONSE_TIMEOUT_S
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ProgramCatalogError("读取控制器程序列表超时")
                        connection.settimeout(remaining)
                        line = stream.readline(MAX_RESPONSE_BYTES + 1)
                        if not line:
                            raise ProgramCatalogError("控制器在程序列表返回完整前断开连接")
                        if len(line) > MAX_RESPONSE_BYTES or not line.endswith(b"\n"):
                            raise ProgramCatalogError("控制器程序列表响应过长或不完整")
                        try:
                            response = json.loads(line)
                        except (ValueError, UnicodeError) as exc:
                            raise ProgramCatalogError("控制器程序列表不是完整 JSON") from exc
                        if not isinstance(response, dict):
                            raise ProgramCatalogError("控制器程序列表格式错误")
                        if response.get("command") == "get_program_trajectory_list":
                            break

                    entries = response.get("list")
                    if not isinstance(entries, list):
                        raise ProgramCatalogError("控制器程序列表缺少 list 数组")
                    if "total_size" in response:
                        total = response["total_size"]
                        if type(total) is not int or not 0 <= total <= MAX_PROGRAMS:
                            raise ProgramCatalogError("控制器程序总数无效")
                        if expected_total is not None and total != expected_total:
                            raise ProgramCatalogError("查询期间控制器程序列表发生变化，请重试")
                        expected_total = total
                    if "page_num" in response and response["page_num"] != page:
                        raise ProgramCatalogError("控制器程序列表页码不匹配")
                    if not entries:
                        if expected_total is not None and len(programs) != expected_total:
                            raise ProgramCatalogError("控制器程序列表不完整，已停止预载以保护已有程序")
                        return list(programs.values())
                    for entry in entries:
                        if not isinstance(entry, dict):
                            raise ProgramCatalogError("控制器程序条目格式错误")
                        program_id = entry.get("id")
                        name = entry.get("trajectory_name")
                        if type(program_id) is not int or not 1 <= program_id <= MAX_PROGRAMS:
                            raise ProgramCatalogError("控制器程序 ID 无效")
                        if not isinstance(name, str) or not name:
                            raise ProgramCatalogError("控制器程序名称无效")
                        if program_id in programs:
                            raise ProgramCatalogError("控制器程序列表出现重复 ID/重复页，已停止预载")
                        programs[program_id] = dict(entry)
                    if progress is not None:
                        progress(f"已读取 {len(programs)} 个控制器程序")
                    if expected_total is not None:
                        if len(programs) > expected_total:
                            raise ProgramCatalogError("控制器程序数量与 total_size 不一致")
                        if len(programs) == expected_total:
                            return list(programs.values())
                    # Without total_size, keep requesting until an empty page;
                    # a short page alone is not proof the catalog is complete.
    except OSError as exc:
        raise ProgramCatalogError(f"读取控制器程序列表失败：{exc}") from exc
    raise ProgramCatalogError("控制器程序列表分页未正常结束")
