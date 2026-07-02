#!/bin/bash
# dev_native.sh — CV Assistant MVP dev runner
# Kiến trúc modulith: 1 Backend (FastAPI) + 1 Frontend (Vite) + 1 Postgres.
# Routes: /cv-upload, /cv-health, /opportunities, /market-intel
#
# DB cho local dev: mặc định tái dùng DB skill_data (:5434) của repo cv_assistant
# vì đã có sẵn data thật (1919 JD, 56 CV). Muốn dùng DB rỗng riêng của MVP thì
# bấm option 1 (docker compose db :5432) rồi sửa DEV_DATABASE_URL bên dưới.

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

# Paths
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$SCRIPT_DIR/.."
cd "$PROJECT_ROOT"

BACKEND_VENV="$PROJECT_ROOT/backend/.venv"

# Load root .env (cung cấp CHAT_GROQ_API_KEY, JWT_SECRET, ... cho backend)
if [ -f ".env" ]; then
    echo -e "${YELLOW}Loading configuration from .env...${NC}"
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

# DB connection cho native backend.
# Ưu tiên DATABASE_URL từ .env; mặc định là DB MVP riêng (docker compose db, :5435)
# đã được migrate đầy đủ data từ skill_data cũ.
DEV_DATABASE_URL="${DATABASE_URL:-postgresql://postgres:postgres@localhost:5435/cv_assistant}"

# Python exec
SYSTEM_PYTHON="python3"
command -v python3 &> /dev/null || SYSTEM_PYTHON="python"
if [ -d "$BACKEND_VENV" ]; then
    PYTHON_EXEC="$BACKEND_VENV/bin/python"
    PIP_EXEC="$BACKEND_VENV/bin/pip"
else
    PYTHON_EXEC="$SYSTEM_PYTHON"
    PIP_EXEC="$SYSTEM_PYTHON -m pip"
fi

show_banner() {
    clear
    echo -e "${PURPLE}${BOLD}=========================================================${NC}"
    echo -e "${PURPLE}${BOLD}    CV ASSISTANT MVP — DEV RUNNER (modulith)             ${NC}"
    echo -e "${PURPLE}${BOLD}=========================================================${NC}"
    echo -e "${CYAN}Stack: FastAPI backend + Vite frontend + Postgres${NC}"
    if [ -d "$BACKEND_VENV" ]; then
        echo -e "${GREEN}Backend env: backend/.venv ACTIVE${NC}"
    else
        echo -e "${YELLOW}Backend env: chưa có venv (chạy option 'i' để setup)${NC}"
    fi
    echo -e "${CYAN}DATABASE_URL: ${DEV_DATABASE_URL}${NC}"
}

check_container() {
    if docker ps --format '{{.Names}}' | grep -q "$1"; then
        echo -e "${GREEN}ONLINE${NC}"
    else
        echo -e "${RED}OFFLINE${NC}"
    fi
}

check_http() {
    if curl -sf -o /dev/null "$1" 2>/dev/null; then
        echo -e "${GREEN}ONLINE${NC}"
    else
        echo -e "${RED}OFFLINE${NC}"
    fi
}

show_status() {
    echo -e "\n${BOLD}Status:${NC}"
    echo -e "  MVP Postgres   (5435):             $(check_container "cv_mvp_db")"
    echo -e "  Backend  (http://localhost:5002):  $(check_http "http://localhost:5002/health")"
    echo -e "  Frontend (http://localhost:5173):  $(check_http "http://localhost:5173")"
}

show_menu() {
    echo -e "\n${BOLD}Management Options:${NC}"
    echo -e "  ${YELLOW}1)${NC} Start MVP Postgres (docker compose db)   — port 5435 (đã có data)"
    echo -e "  ${YELLOW}2)${NC} Stop MVP Postgres"
    echo -e "  ------------------------------------------------"
    echo -e "  ${YELLOW}3)${NC} Run Backend (FastAPI, --reload)          — port 5002"
    echo -e "  ${YELLOW}4)${NC} Run Frontend (React/Vite)               — port 5173"
    echo -e "  ------------------------------------------------"
    echo -e "  ${YELLOW}i)${NC} Setup backend venv + install requirements"
    echo -e "  ${YELLOW}n)${NC} Install frontend dependencies (npm install)"
    echo -e "  ${YELLOW}h)${NC} Health check (curl backend endpoints)"
    echo -e "  ${YELLOW}q)${NC} Quit"
    echo -ne "\n${BOLD}Select option [1-4, i, n, h, q]: ${NC}"
}

# Main loop
while true; do
    show_banner
    show_status
    show_menu
    read opt

    case $opt in
        1)
            echo -e "${BLUE}Starting MVP Postgres (docker compose db) on :5432...${NC}"
            docker compose up -d db
            echo -e "${GREEN}DB online (:5435). Đợi 5-10s cho Postgres ready.${NC}"
            echo -e "${CYAN}DB này là DB chính của MVP, đã migrate data từ skill_data cũ.${NC}"
            sleep 2
            ;;
        2)
            echo -e "${RED}Stopping MVP Postgres...${NC}"
            docker compose stop db
            ;;
        3)
            echo -e "${GREEN}Starting Backend on :5002 (modulith FastAPI)...${NC}"
            if [ ! -d "$BACKEND_VENV" ]; then
                echo -e "${RED}Chưa có backend/.venv — chạy option 'i' trước.${NC}"
            else
                export DATABASE_URL="$DEV_DATABASE_URL"
                export JWT_SECRET="${JWT_SECRET:-dev-insecure-secret-change-me}"
                export ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-http://localhost:5173,http://localhost:4173}"
                export CHAT_GROQ_API_KEY="${CHAT_GROQ_API_KEY:-}"
                export CHAT_GROQ_MODEL="${CHAT_GROQ_MODEL:-llama-3.3-70b-versatile}"
                export CHAT_USE_GROQ="${CHAT_USE_GROQ:-True}"
                if [ -z "$CHAT_GROQ_API_KEY" ]; then
                    echo -e "${YELLOW}⚠ CHAT_GROQ_API_KEY trống — CV extract sẽ trả rỗng, tips LLM bị tắt.${NC}"
                fi
                cd backend && "$PYTHON_EXEC" -m uvicorn main:app --host 0.0.0.0 --port 5002 --reload
                cd ..
            fi
            ;;
        4)
            echo -e "${GREEN}Starting Frontend on :5173...${NC}"
            if [ ! -d "frontend/node_modules" ]; then
                echo -e "${RED}Chưa cài deps — chạy option 'n' trước.${NC}"
            else
                cd frontend && npm run dev
                cd ..
            fi
            ;;
        i)
            echo -e "${BLUE}Setting up backend venv...${NC}"
            "$SYSTEM_PYTHON" -m venv "$BACKEND_VENV"
            if [ $? -ne 0 ]; then
                echo -e "${RED}Tạo venv thất bại. Cài: sudo apt install python3-venv${NC}"
            else
                PYTHON_EXEC="$BACKEND_VENV/bin/python"
                PIP_EXEC="$BACKEND_VENV/bin/pip"
                echo -e "${BLUE}Installing backend/requirements.txt...${NC}"
                $PIP_EXEC install --upgrade pip
                $PIP_EXEC install -r backend/requirements.txt
                echo -e "${GREEN}Backend venv sẵn sàng.${NC}"
            fi
            ;;
        n)
            echo -e "${BLUE}Installing frontend dependencies...${NC}"
            cd frontend && npm install
            cd ..
            echo -e "${GREEN}Frontend deps đã cài.${NC}"
            ;;
        h)
            echo -e "${BLUE}Health check backend (:5002)...${NC}"
            echo -ne "  /health: "; curl -s http://localhost:5002/health; echo
            echo -ne "  /api/skills/market-intel/dashboard (public): "
            curl -s -o /dev/null -w "%{http_code}\n" "http://localhost:5002/api/skills/market-intel/dashboard"
            echo -ne "  login → token: "
            curl -s -X POST http://localhost:5002/api/auth/login \
                -H "Content-Type: application/json" -d '{"email":"demo@example.com"}' \
                | head -c 120; echo
            ;;
        q)
            echo -e "${PURPLE}Goodbye.${NC}"
            exit 0
            ;;
        *)
            echo -e "${RED}Invalid option!${NC}"
            ;;
    esac

    echo -ne "\n${YELLOW}Press ENTER để quay lại menu...${NC}"
    read
done
