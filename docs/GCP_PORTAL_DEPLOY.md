# Google Cloud Portal Deploy

## Goal

This guide deploys the standalone Face Gallery portal on a Google Compute Engine VM.

It assumes:

- the VM already exists
- Ubuntu is installed
- you can SSH into it
- you already have a published bundle from:

```bash
face-gallery publish <sorted_folder> <bundle_output> --event-name "..."
```

## Quick Deploy

Copy the repo setup script onto the VM or clone the repo first, then run:

```bash
cd /opt/face-gallery/face-gallery-monorepo
chmod +x scripts/setup_portal_vps.sh scripts/verify_portal_vps.sh
ADMIN_TOKEN='replace-this-now' bash scripts/setup_portal_vps.sh
```

Optional:

```bash
INSTALL_MODELS=1 ADMIN_TOKEN='replace-this-now' bash scripts/setup_portal_vps.sh
```

`INSTALL_MODELS=1` downloads the InsightFace `buffalo_l` model pack directly on the VM.

## Upload the Bundle

The server expects the published bundle at:

```bash
/opt/face-gallery/bundle
```

After uploading the bundle, run:

```bash
bash /opt/face-gallery/face-gallery-monorepo/scripts/verify_portal_vps.sh
```

## Runtime Paths

- app root: `/opt/face-gallery`
- repo: `/opt/face-gallery/face-gallery-monorepo`
- bundle: `/opt/face-gallery/bundle`
- env file: `/opt/face-gallery/run/portal.env`
- systemd service: `face-gallery-portal`
- nginx site: `/etc/nginx/sites-available/face-gallery-portal`

## Common Commands

Restart the service:

```bash
sudo systemctl restart face-gallery-portal
```

Check service logs:

```bash
journalctl -u face-gallery-portal -n 200 --no-pager
```

Check health:

```bash
curl http://127.0.0.1:5060/api/health
```

Check nginx:

```bash
sudo nginx -t
```

## After Base Deploy

Next recommended steps:

1. replace the placeholder admin token
2. upload a real published bundle
3. configure Gmail SMTP in `portal_config.json`
4. configure Google Drive folder mappings and credentials
5. add a domain and HTTPS
