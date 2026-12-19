#!/usr/bin/env bash
# Một lệnh để theo dõi lượt chạy trên pod: kéo log nền (pull_pod_logs.sh) + bảng theo dõi (pod_dashboard.py).
# Chạy ở máy nhà (Git Bash), từ thư mục gốc repo:
#   bash scripts/pod_watch.sh <IP> <CỔNG> [--run pot_cloud_t0]
# Biến tùy chọn: KEY, REMOTE, INTERVAL (như pull_pod_logs.sh), DEST=pod_logs, PY=python.
# Ctrl+C dừng cả hai; log đã kéo về vẫn ở <DEST>/latest. Chỉ đọc trên pod.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -d /workspace ] && [ -z "${ALLOW_ON_POD:-}" ]; then
  echo "pod_watch.sh chạy ở MÁY NHÀ (Git Bash), không chạy trên pod."; exit 2
fi
IP=${1:?thiếu IP}; PORT=${2:?thiếu CỔNG}; shift 2
DEST=${DEST:-pod_logs}
PY=${PY:-python}
mkdir -p "$DEST"
RUN=""; prev=""
for a in "$@"; do [ "$prev" = "--run" ] && RUN=$a; prev=$a; done
RUN="$RUN" bash scripts/pull_pod_logs.sh "$IP" "$PORT" "$DEST" > "$DEST/pull.log" 2>&1 &
PULL=$!
trap 'kill $PULL 2>/dev/null; echo; echo "Đã dừng kéo log. Log ở $DEST/latest, nhật ký kéo ở $DEST/pull.log"' EXIT
echo "Đang kéo log lần đầu (PID $PULL)..."; sleep 8
"$PY" scripts/pod_dashboard.py "$DEST" "$@"
