#!/usr/bin/env bash
# Kéo log và kết quả từ pod Runpod về máy nhà, lặp lại mỗi INTERVAL giây (chạy ở máy nhà, Git Bash/Linux).
#
#   bash scripts/pull_pod_logs.sh <IP> <CỔNG> [thư_mục_đích]
# Biến tùy chọn:
#   KEY=~/.ssh/runpod_ed25519        khóa riêng SSH
#   REMOTE=/workspace/sciver_pilot_x1 repo trên pod
#   INTERVAL=60                      giây giữa hai lần kéo
#   ONCE=1                           chỉ kéo một lần rồi thoát
#   RUN=pot_cloud_t0                 chỉ kéo lượt chạy có tên chứa chuỗi này (pod_watch.sh tự đặt theo --run)
#
# Mỗi lần kéo: nén trên pod (logs/, outputs/runs/ trừ verifier_requests.jsonl và eval/compare/images, các file đếm trong data/processed_tables)
# rồi giải nén vào <thư_mục_đích>/latest (ghi đè bản trước), và giữ một bản theo giờ trong <thư_mục_đích>/snapshots
# mỗi 10 lần kéo. Chỉ ĐỌC trên pod, không xóa hay sửa gì ở đó. Mất kết nối thì thử lại ở lần sau.
# Ảnh của bộ so sánh (eval/compare/images, khoảng 200 MB) không kéo mỗi phút: tải một lần theo dòng nhắc in lúc dừng.
# Dừng: Ctrl+C.
set -uo pipefail
if [ -d /workspace ] && [ -z "${ALLOW_ON_POD:-}" ]; then
  echo "Script này chạy ở MÁY NHÀ (Git Bash), không chạy trên pod. Trên pod chỉ chạy job trong tmux."; exit 2
fi
IP=${1:?thiếu IP}; PORT=${2:?thiếu CỔNG}; DEST=${3:-pod_logs}
KEY=${KEY:-$HOME/.ssh/runpod_ed25519}
REMOTE=${REMOTE:-/workspace/sciver_pilot_x1}
INTERVAL=${INTERVAL:-60}
SSH=(ssh -p "$PORT" -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15
     -o StrictHostKeyChecking=accept-new "root@$IP")
mkdir -p "$DEST/latest" "$DEST/snapshots"
rm -f "$DEST"/.pull_*.tgz                      # bản dở của lần chạy trước
remind() {
  echo "[pull] TRƯỚC KHI XÓA POD: chạy STEP=report trên pod (ghi chú đã đưa verifier được lưu vào eval/compare/), rồi tải thư mục ảnh một lần:"
  echo "  scp -P $PORT -i $KEY -r root@$IP:$REMOTE/outputs/runs/<run_id>/eval/compare/images $DEST/latest/outputs/runs/<run_id>/eval/compare/"
}
trap remind EXIT
n=0
while true; do
  n=$((n + 1))
  ts=$(date '+%Y%m%d_%H%M%S')
  tmp="$DEST/.pull_$ts.tgz"
  # chỉ các đường dẫn đang có; tar đọc từ thư mục repo trên pod
  # chỉ lượt chạy khớp RUN (mặc định mọi lượt), bỏ verifier_requests.jsonl (prompt đầy đủ, rất nặng) và ảnh so sánh
  if "${SSH[@]}" "cd '$REMOTE' && tar -czf - --ignore-failed-read --exclude='*verifier_requests.jsonl' --exclude='*/eval/compare/images' \
        \$(ls -d logs outputs/runs/*${RUN:-}* data/processed_tables/validation/pot_coverage.json \
        data/processed_tables/validation/transparent_images.json 2>/dev/null)" > "$tmp" 2>"$DEST/.pull_err.txt" \
        && [ -s "$tmp" ]; then
    tar --force-local -xzf "$tmp" -C "$DEST/latest" && echo "[pull $ts] ok ($(du -h "$tmp" | cut -f1))" \
      && date '+%F %T' > "$DEST/latest/.last_pull" && rm -f "$DEST/latest/.pull_error"
    if [ $((n % 10)) -eq 1 ]; then mv "$tmp" "$DEST/snapshots/$ts.tgz"; else rm -f "$tmp"; fi
    last=$(ls -t "$DEST"/latest/logs/*.log 2>/dev/null | head -1)
    [ -n "$last" ] && echo "  log mới nhất: $last" && tail -n 3 "$last" | sed 's/^/    /'
  else
    rm -f "$tmp"
    echo "[pull $ts] LỖI: $(tail -n 2 "$DEST/.pull_err.txt" | tr '\n' ' ')  (thử lại sau ${INTERVAL}s)"
    { echo "$ts"; tail -n 2 "$DEST/.pull_err.txt"; } > "$DEST/latest/.pull_error"
  fi
  # trạng thái pod (chỉ đọc): GPU, RAM của container, tiến trình đang chạy, ổ /workspace
  "${SSH[@]}" 'echo "time $(date "+%F %T")"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed "s/^/gpu /"
    m=$(cat /sys/fs/cgroup/memory.current 2>/dev/null); x=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
    [ -n "$m" ] && echo "ram $((m / 1000000)) MB / $([ "$x" = max ] && echo max || echo $((x / 1000000))) MB"
    df -h /workspace 2>/dev/null | tail -1 | awk "{print \"disk \" \$3 \" / \" \$2 \" (\" \$5 \")\"}"
    ps -eo pid,etime,args | grep -E "sciverx|b0_run|run_x1|vllm" | grep -v grep | cut -c1-170 | sed "s/^/proc /"' \
    > "$DEST/latest/pod_status.txt.tmp" 2>/dev/null && mv "$DEST/latest/pod_status.txt.tmp" "$DEST/latest/pod_status.txt"
  [ "${ONCE:-0}" = "1" ] && break
  sleep "$INTERVAL"
done
