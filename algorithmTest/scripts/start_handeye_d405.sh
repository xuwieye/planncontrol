#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/xwy/cleanBot/tools/handeye_realsense
APP_DIR="$ROOT/d405_handeye"
WORKFLOW_CONFIG="$APP_DIR/workflow_config.json"
WORKFLOW_SCRIPT="$ROOT/scripts/run_algorithm_workflow.py"

MODE="${1:-}"
if [[ $# -gt 1 ]]; then
    echo "用法：$0 [1|9]" >&2
    exit 2
fi
if [[ -z "$MODE" && -t 0 ]]; then
    echo "D405 手眼工具"
    echo "  1  打开手眼 GUI（默认）"
    echo "  9  执行 ④采图 → ⑤配准 → ⑥逆解审核 → ⑧CANFD"
    read -r -p "请选择 [1/9，回车打开 GUI]：" MODE
fi
MODE="${MODE:-1}"
case "$MODE" in
    1|gui) MODE=gui ;;
    9|workflow) MODE=workflow ;;
    -h|--help)
        echo "用法：$0 [1|9]"
        echo "无参数时显示菜单，非交互启动默认打开 GUI。"
        exit 0
        ;;
    *)
        echo "无效选项：$MODE。请使用 1（GUI）或 9（四阶段流程）。" >&2
        exit 2
        ;;
esac

source /home/hw01/miniconda3/etc/profile.d/conda.sh
conda activate work

if [[ -z "${DISPLAY:-}" ]]; then
    echo "错误：DISPLAY 未设置。请在启用 X11 Forwarding 的 MobaXterm SSH 会话中运行。" >&2
    exit 2
fi
if ! xdpyinfo >/dev/null 2>&1; then
    echo "错误：当前 DISPLAY=${DISPLAY} 不可用。MobaXterm 应类似 localhost:10.0。" >&2
    exit 2
fi
if docker ps --format '{{.Names}}' | grep -qx 'cleanbot-xwy-d405-1'; then
    echo "错误：cleanbot-xwy-d405-1 正在占用 D405。先执行：docker stop cleanbot-xwy-d405-1" >&2
    exit 4
fi

exec 9>/tmp/cleanbot-handeye-gui.lock
if ! flock -n 9; then
    echo "错误：已有另一个手眼或流程程序运行。请先正常关闭它。" >&2
    exit 3
fi

export QT_X11_NO_MITSHM=1
export LIBGL_ALWAYS_SOFTWARE=1
export MPLCONFIGDIR=/mnt/data/xwy/cleanBot/.cache/matplotlib
mkdir -p "$MPLCONFIGDIR"

if [[ "$MODE" == workflow ]]; then
    if [[ ! -f "$WORKFLOW_CONFIG" || ! -f "$WORKFLOW_SCRIPT" ]]; then
        echo "错误：四阶段流程入口或配置文件不存在。" >&2
        echo "入口：$WORKFLOW_SCRIPT" >&2
        echo "配置：$WORKFLOW_CONFIG" >&2
        exit 2
    fi
    for process_dir in /proc/[0-9]*; do
        process_id="${process_dir##*/}"
        [[ "$process_id" == "$$" || "$process_id" == "$PPID" ]] && continue
        process_cwd="$(readlink "$process_dir/cwd" 2>/dev/null || true)"
        process_cmd="$(tr '\0' ' ' <"$process_dir/cmdline" 2>/dev/null || true)"
        if [[ "$process_cwd" == "$APP_DIR" && "$process_cmd" == *"main.py"* ]]; then
            echo "错误：检测到手眼 GUI 仍在运行（PID $process_id）。请先保存并正常关闭窗口。" >&2
            exit 3
        fi
    done

    robot_target="$(python - "$WORKFLOW_CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
print(f"{config.get('robot_ip', '192.168.200.1')}:{int(config.get('robot_port', 8080))}")
PY
)"
    echo "第 9 项将执行真实采图、点云配准、逆解/路径审核和 CANFD 运动。"
    echo "配置中的机械臂地址：$robot_target"
    read -r -p "确认本次允许机械臂逐点移动采图？输入 RUN_REAL_CAPTURE：" capture_confirmation
    if [[ "$capture_confirmation" != RUN_REAL_CAPTURE ]]; then
        echo "已取消，未启动流程。"
        exit 1
    fi
    read -r -p "确认本次允许审核通过后的 CANFD 真机执行？输入 RUN_REAL_HARDWARE：" operator_confirmation
    if [[ "$operator_confirmation" != RUN_REAL_HARDWARE ]]; then
        echo "已取消，未启动流程。"
        exit 1
    fi
    read -r -p "确认现场控制器身份与地址 $robot_target 一致？输入 CONTROLLER_ID_CONFIRMED：" controller_confirmation
    if [[ "$controller_confirmation" != CONTROLLER_ID_CONFIRMED ]]; then
        echo "已取消，未启动流程。"
        exit 1
    fi

    cd "$ROOT"
    exec python scripts/run_algorithm_workflow.py \
        --config d405_handeye/workflow_config.json all \
        --confirm-capture "$capture_confirmation" \
        --confirm-operator "$operator_confirmation" \
        --confirm-controller "$controller_confirmation"
fi

cd "$APP_DIR"
exec python main.py
