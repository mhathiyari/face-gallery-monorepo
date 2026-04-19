#!/usr/bin/env bash

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

APP_ROOT=${APP_ROOT:-/opt/face-gallery}
REPO_DIR="${APP_ROOT}/face-gallery-monorepo"
BUNDLE_DIR=${BUNDLE_DIR:-${APP_ROOT}/bundle}
PORTAL_SERVICE=${PORTAL_SERVICE:-face-gallery-portal}
PORTAL_PORT=${PORTAL_PORT:-5060}

echo
print_info "Checking nginx configuration..."
sudo nginx -t

echo
print_info "Checking systemd service..."
systemctl status "${PORTAL_SERVICE}" --no-pager || true

echo
print_info "Checking local portal health endpoint..."
curl -s "http://127.0.0.1:${PORTAL_PORT}/api/health" || true

echo
print_info "Checking bundle contents..."
for path in \
    "${BUNDLE_DIR}/portal_config.json" \
    "${BUNDLE_DIR}/index.faiss" \
    "${BUNDLE_DIR}/metadata.db" \
    "${BUNDLE_DIR}/thumbnails"
do
    if [[ -e "${path}" ]]; then
        print_success "Found ${path}"
    else
        print_warning "Missing ${path}"
    fi
done

echo
print_info "Checking public endpoint..."
if command -v curl >/dev/null 2>&1; then
    curl -I "http://127.0.0.1/" || true
fi

echo
print_success "Verification complete."
