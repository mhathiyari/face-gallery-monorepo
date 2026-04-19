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
REPO_URL=${REPO_URL:-https://github.com/mhathiyari/face-gallery-monorepo.git}
REPO_DIR="${APP_ROOT}/face-gallery-monorepo"
BUNDLE_DIR=${BUNDLE_DIR:-${APP_ROOT}/bundle}
ENV_DIR=${ENV_DIR:-${APP_ROOT}/run}
ENV_FILE="${ENV_DIR}/portal.env"
PORTAL_SERVICE=${PORTAL_SERVICE:-face-gallery-portal}
PORTAL_PORT=${PORTAL_PORT:-5060}
PUBLIC_PORT=${PUBLIC_PORT:-80}
ADMIN_TOKEN=${ADMIN_TOKEN:-change-me-now}
PYTHON_BIN=${PYTHON_BIN:-python3}
INSTALL_MODELS=${INSTALL_MODELS:-0}

if [[ "${EUID}" -eq 0 ]]; then
    print_error "Run this script as your normal sudo-capable user, not root."
    exit 1
fi

if ! command -v sudo >/dev/null 2>&1; then
    print_error "sudo is required."
    exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    print_error "Python binary not found: ${PYTHON_BIN}"
    exit 1
fi

print_info "Installing base system packages..."
sudo apt update
sudo apt install -y git "${PYTHON_BIN}" python3-venv python3-pip nginx

print_info "Preparing application directories..."
sudo mkdir -p "${APP_ROOT}" "${BUNDLE_DIR}" "${ENV_DIR}"
sudo chown -R "${USER}:${USER}" "${APP_ROOT}"

cd "${APP_ROOT}"

if [[ ! -d "${REPO_DIR}" ]]; then
    print_info "Cloning repository..."
    git clone "${REPO_URL}" "${REPO_DIR}"
else
    print_info "Repository already exists, pulling latest changes..."
    git -C "${REPO_DIR}" pull --ff-only
fi

cd "${REPO_DIR}"

if [[ ! -d ".venv" ]]; then
    print_info "Creating virtual environment..."
    "${PYTHON_BIN}" -m venv .venv
fi

print_info "Installing Python dependencies..."
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install flask sqlalchemy onnxruntime faiss-cpu numpy pillow google-api-python-client google-auth-httplib2 google-auth-oauthlib insightface gunicorn

if [[ "${INSTALL_MODELS}" == "1" ]]; then
    print_info "Downloading InsightFace buffalo_l model pack..."
    mkdir -p portal/models
    if [[ ! -f portal/models/buffalo_l.zip ]]; then
        curl -L https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip -o portal/models/buffalo_l.zip
    fi
    unzip -o portal/models/buffalo_l.zip -d portal/models >/dev/null
    mkdir -p portal/models/buffalo_l
    cp -f portal/models/det_10g.onnx portal/models/w600k_r50.onnx portal/models/2d106det.onnx portal/models/1k3d68.onnx portal/models/genderage.onnx portal/models/buffalo_l/
fi

print_info "Writing portal environment file..."
cat > "${ENV_FILE}" <<EOF
FACE_GALLERY_PORTAL_BUNDLE=${BUNDLE_DIR}
PYTHONPATH=${REPO_DIR}:${REPO_DIR}/backend/src
MPLCONFIGDIR=/tmp/mpl
XDG_CACHE_HOME=/tmp/cache
FACE_GALLERY_PORTAL_ADMIN_TOKEN=${ADMIN_TOKEN}
EOF

print_info "Writing systemd service..."
sudo tee "/etc/systemd/system/${PORTAL_SERVICE}.service" >/dev/null <<EOF
[Unit]
Description=Face Gallery Portal
After=network.target

[Service]
Type=simple
User=${USER}
WorkingDirectory=${REPO_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${REPO_DIR}/.venv/bin/gunicorn --workers 1 --bind 127.0.0.1:${PORTAL_PORT} portal.app:app
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

print_info "Writing nginx site config..."
sudo tee /etc/nginx/sites-available/face-gallery-portal >/dev/null <<EOF
server {
    listen ${PUBLIC_PORT};
    server_name _;

    client_max_body_size 10M;

    location / {
        proxy_pass http://127.0.0.1:${PORTAL_PORT};
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }
}
EOF

sudo rm -f /etc/nginx/sites-enabled/default
sudo ln -sf /etc/nginx/sites-available/face-gallery-portal /etc/nginx/sites-enabled/face-gallery-portal

print_info "Reloading services..."
sudo nginx -t
sudo systemctl daemon-reload
sudo systemctl enable "${PORTAL_SERVICE}"
sudo systemctl restart nginx
sudo systemctl restart "${PORTAL_SERVICE}" || true

print_success "Portal VPS setup complete."
echo
echo "Next steps:"
echo "1. Upload your published bundle into: ${BUNDLE_DIR}"
echo "2. Run: ${REPO_DIR}/scripts/verify_portal_vps.sh"
echo "3. Update admin token in: ${ENV_FILE}"
echo
print_warning "Current admin token is a placeholder: ${ADMIN_TOKEN}"
