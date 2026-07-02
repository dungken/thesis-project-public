#!/usr/bin/env bash
# Mirror the "market data" tables from the LOCAL Postgres up to Neon (production).
#
# Flow:  crawler → local Postgres → (this script) → Neon → backend (Render) → web
#
# The app on Render reads these tables from Neon; the crawler writes to your
# LOCAL db. Run this weekly AFTER crawling locally to refresh production.
#
# It TRUNCATEs then reloads each table, so it's idempotent (safe to re-run).
# Tables: jd_raw (market intel + job search), skill_ontology + skill_alias
# (skill matching for CV Health), skill_jd_extraction + skill_candidate
# (the skill-learning progress the admin dashboard counts — "Corpus JD đã xử
# lý" reads skill_jd_extraction; without it the online dashboard shows 0/N).
# User accounts / CVs are intentionally NOT touched — production keeps its own
# real signups.
#
# Usage — chỉ cần chạy:
#   ./scripts/seed_neon.sh
#
# NEON_URL (và LOCAL_URL nếu muốn) được đọc tự động từ .env ở repo root:
#   NEON_URL='postgresql://neondb_owner:PASS@ep-xxx.aws.neon.tech/neondb?sslmode=require'
# Biến đã export sẵn trong shell vẫn được ưu tiên hơn .env.

set -euo pipefail

# ── Đọc 1 key từ các file .env một cách an toàn (không `source` để tránh URL
#    có ký tự '&', '?' làm hỏng shell). Tìm lần lượt root .env rồi backend/.env;
#    match đầu tiên thắng. Bỏ quote bao quanh nếu có. ──
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILES=("$ROOT_DIR/.env" "$ROOT_DIR/backend/.env")
read_env() {  # $1 = key
  local f val
  for f in "${ENV_FILES[@]}"; do
    [[ -f "$f" ]] || continue
    val="$(sed -nE "s/^[[:space:]]*$1=//p" "$f" | tail -1 | sed -E "s/^[\"']//; s/[\"']$//")"
    if [[ -n "$val" ]]; then echo "$val"; return 0; fi
  done
}

# Shell env > .env. LOCAL_URL fallback: .env LOCAL_URL → .env DATABASE_URL → default.
NEON_URL="${NEON_URL:-$(read_env NEON_URL)}"
LOCAL_URL="${LOCAL_URL:-$(read_env LOCAL_URL)}"
LOCAL_URL="${LOCAL_URL:-$(read_env DATABASE_URL)}"
LOCAL_URL="${LOCAL_URL:-postgresql://postgres:postgres@localhost:5432/cv_assistant}"

if [[ -z "${NEON_URL:-}" ]]; then
  echo "✗ Không tìm thấy NEON_URL. Thêm dòng sau vào ${ROOT_DIR}/.env (hoặc backend/.env):" >&2
  echo "    NEON_URL='postgresql://...neon.tech/neondb?sslmode=require'" >&2
  echo "  (hoặc export NEON_URL=... trước khi chạy)." >&2
  exit 1
fi

# Dependency order: ontology before alias (FK). The rest are independent
# (jd_key / canonical are plain columns, no FK), so order is free.
# skill_trends MUST be included: the CV-Health Freshness engine reads it for the
# Skill `trend` + ideal-skill-set; without it production Freshness degrades
# ("no skill_trends for role"). The crawler only writes it locally.
TABLES=(skill_ontology skill_alias jd_raw skill_trends skill_jd_extraction skill_candidate)

echo "→ Nguồn:  $LOCAL_URL"
echo "→ Đích:   Neon"
for t in "${TABLES[@]}"; do
  echo "→ [$t] truncate + reload ..."
  psql "$NEON_URL" -v ON_ERROR_STOP=1 -q -c "TRUNCATE TABLE public.$t CASCADE;"
  pg_dump "$LOCAL_URL" --data-only --no-owner -t "public.$t" \
    | psql "$NEON_URL" -v ON_ERROR_STOP=1 -q
done

echo "=== Counts trên Neon ==="
psql "$NEON_URL" -tAc \
  "select 'jd_raw='||count(*) from jd_raw
   union all select 'skill_trends='||count(*) from skill_trends
   union all select 'skill_ontology='||count(*) from skill_ontology
   union all select 'skill_alias='||count(*) from skill_alias
   union all select 'skill_jd_extraction='||count(*) from skill_jd_extraction
   union all select 'skill_jd_done='||count(distinct jd_key) from skill_jd_extraction
   union all select 'skill_candidate='||count(*) from skill_candidate"
echo "✓ Done."
