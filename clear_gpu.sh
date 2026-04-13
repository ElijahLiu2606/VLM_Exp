#!/bin/bash
# clear_my_gpu.sh
# 作用：清理当前用户占用的 GPU 显存（僵尸进程）

USER_NAME=$(whoami)

echo "=== 检查 $USER_NAME 占用 GPU 的进程 ==="
nvidia-smi | grep $USER_NAME

# 获取占用 GPU 的 PID
PIDS=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | awk '{print $1}')

for pid in $PIDS; do
    # 检查 PID 是否属于当前用户
    if [ $(ps -o user= -p $pid) == "$USER_NAME" ]; then
        echo "杀掉进程 PID=$pid (用户 $USER_NAME) ..."
        kill -9 $pid
    fi
done

echo "完成，当前 $USER_NAME 占用的 GPU:"
nvidia-smi | grep $USER_NAME
