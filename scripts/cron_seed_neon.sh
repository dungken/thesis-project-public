#!/usr/bin/env bash
# Auto-push wrapper cho seed_neon.sh — đẩy "market data" từ local lên Neon theo lịch.
#
# Cùng pattern với crawler/scripts/cron_crawl.sh: dùng stamp file để tự throttle,
# nên cron có thể gọi mỗi ngày mà nó chỉ thật sự đẩy mỗi N ngày (mặc định 2).
# An toàn khi máy không chạy 24/7 (cron daily + @reboot đều gọi được, nó tự bỏ
# qua nếu chưa tới hạn). Idempotent — seed_neon.sh TRUNCATE+reload.
#
# Lịch chạy nên ĐẶT SAU đợt crawl trong ngày để cloud phản ánh dữ liệu mới nhất.
#
# Chỉnh khoảng cách đẩy:  SEED_INTERVAL_DAYS=3 ./scripts/cron_seed_neon.sh
# Ép đẩy ngay (bỏ throttle):  FORCE=1 ./scripts/cron_seed_neon.sh

set -euo pipefail

# Cron có PATH tối thiểu — đảm bảo thấy pg_dump/psql + python nếu cần.
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP_FILE="/tmp/cv_mvp_seed_neon_last_run"   # lưu epoch lần đẩy thành công gần nhất
LOG_FILE="/tmp/cv_mvp_seed_neon.log"
INTERVAL_DAYS="${SEED_INTERVAL_DAYS:-2}"

now=$(date +%s)
last=$(cat "$STAMP_FILE" 2>/dev/null || echo 0)
age_days=$(( (now - last) / 86400 ))

if [ "${FORCE:-0}" != "1" ] && [ "$last" != "0" ] && [ "$age_days" -lt "$INTERVAL_DAYS" ]; then
  echo "[$(date '+%F %T')] Mới đẩy ${age_days} ngày trước (< ${INTERVAL_DAYS}). Bỏ qua." >> "$LOG_FILE"
  exit 0
fi

echo "===== Seed Neon start: $(date) =====" >> "$LOG_FILE"
if bash "$ROOT_DIR/scripts/seed_neon.sh" >> "$LOG_FILE" 2>&1; then
  echo "$now" > "$STAMP_FILE"
  echo "===== Seed Neon OK: $(date) =====" >> "$LOG_FILE"
else
  echo "===== Seed Neon FAILED: $(date) =====" >> "$LOG_FILE"
  exit 1
fi
