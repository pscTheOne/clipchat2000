#!/usr/bin/env bash
set -euo pipefail

# ClipChat2000 — Full Setup
# Convenience wrapper that runs both deploy scripts.
#
# Usage:
#   bash scripts/setup.sh              # deploy server + pi
#   bash scripts/setup.sh server       # server only
#   bash scripts/setup.sh pi           # pi only

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

case "${1:-all}" in
    --uninstall)
        bash "$SCRIPT_DIR/deploy-server.sh" --uninstall
        echo
        echo "=========================================="
        echo
        bash "$SCRIPT_DIR/deploy-pi.sh" --uninstall
        ;;
    server)
        bash "$SCRIPT_DIR/deploy-server.sh"
        ;;
    pi)
        bash "$SCRIPT_DIR/deploy-pi.sh"
        ;;
    all)
        bash "$SCRIPT_DIR/deploy-server.sh"
        echo
        echo "=========================================="
        echo
        bash "$SCRIPT_DIR/deploy-pi.sh"
        ;;
    *)
        echo "Usage: $0 [server|pi|all|--uninstall]"
        exit 1
        ;;
esac
