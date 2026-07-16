from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, request, send_from_directory

from portal.config import PortalConfig, load_portal_config
from portal.drive_sharing import DriveSharingService, build_drive_sharing_service
from portal.email_service import EmailService, build_email_service
from portal.models import ClaimStore
from portal.search import BundleSearchEngine, EmbeddingProvider, get_default_embedding_provider


STATIC_DIR = Path(__file__).with_name("static")


def create_app(
    bundle_dir: str | Path | None = None,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    email_service: EmailService | None = None,
    drive_sharing_service: DriveSharingService | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
    portal_config = load_portal_config(bundle_dir)
    app.config["PORTAL_CONFIG"] = portal_config
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    app.config["CLAIM_STORE"] = ClaimStore(portal_config.bundle_dir / "claims.db")
    app.config["EMAIL_SERVICE"] = email_service or build_email_service(portal_config.portal_config)
    app.config["DRIVE_SHARING_SERVICE"] = (
        drive_sharing_service or build_drive_sharing_service(portal_config.portal_config)
    )
    search_engine, search_error = _build_search_engine(
        portal_config,
        embedding_provider=embedding_provider,
    )
    app.config["SEARCH_ENGINE"] = search_engine
    app.config["SEARCH_ERROR"] = search_error

    @app.get("/")
    def index() -> Any:
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/admin")
    def admin_index() -> Any:
        return send_from_directory(app.static_folder, "admin.html")

    @app.get("/api/health")
    def health() -> Any:
        config: PortalConfig = app.config["PORTAL_CONFIG"]
        return jsonify(
            {
                "bundle_dir": str(config.bundle_dir),
                "collection_id": config.portal_config.get("collection_id"),
                "event_name": config.event_name,
                "claims_db": str(config.bundle_dir / "claims.db"),
                "drive_configured": _drive_is_configured(config.portal_config),
                "search_error": app.config["SEARCH_ERROR"],
                "search_ready": app.config["SEARCH_ENGINE"] is not None,
                "smtp_configured": _smtp_is_configured(config.portal_config),
                "status": "ok",
            }
        )

    @app.get("/api/config")
    def config_summary() -> Any:
        config: PortalConfig = app.config["PORTAL_CONFIG"]
        payload = {
            "collection_id": config.portal_config.get("collection_id"),
            "event_date": config.event_date,
            "event_name": config.event_name,
            "has_labels": (config.bundle_dir / "labels.json").is_file(),
            "thumbnails_dir": str(config.bundle_dir / "thumbnails"),
            "admin_configured": bool(config.admin_token),
            "smtp_configured": _smtp_is_configured(config.portal_config),
            "drive_configured": _drive_is_configured(config.portal_config),
        }
        return jsonify(payload)

    @app.get("/api/event")
    def event_summary() -> Any:
        config: PortalConfig = app.config["PORTAL_CONFIG"]
        people = _load_people_summary(config)
        payload = {
            "collection_id": config.portal_config.get("collection_id"),
            "event_date": config.event_date,
            "event_name": config.event_name,
            "people": people,
            "published_people_count": len(people),
        }
        return jsonify(payload)

    @app.get("/api/thumbnails/<person_id>")
    def thumbnail(person_id: str) -> Any:
        config: PortalConfig = app.config["PORTAL_CONFIG"]
        thumbnail_name = f"{person_id}.webp"
        thumbnail_path = config.bundle_dir / "thumbnails" / thumbnail_name
        if not thumbnail_path.is_file():
            abort(404)
        return send_from_directory(thumbnail_path.parent, thumbnail_name)

    @app.post("/api/search")
    def search() -> Any:
        search_engine: BundleSearchEngine | None = app.config["SEARCH_ENGINE"]
        if search_engine is None:
            return (
                jsonify(
                    {
                        "error": app.config["SEARCH_ERROR"] or "Portal search is unavailable",
                    }
                ),
                503,
            )

        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "Upload a selfie in the 'file' field"}), 400

        image_bytes = upload.read()
        if not image_bytes:
            return jsonify({"error": "Uploaded file is empty"}), 400

        try:
            matches = search_engine.search_bytes(image_bytes)
        except (RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(
            {
                "matches": [
                    {
                        "distance": match.distance,
                        "hit_count": match.hit_count,
                        "label": match.label,
                        "person_id": match.person_id,
                        "score": match.score,
                        "thumbnail_url": match.thumbnail_url,
                    }
                    for match in matches
                ],
                "match_count": len(matches),
            }
        )

    @app.post("/api/claims")
    def submit_claim() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Expected a JSON body"}), 400

        person_id = str(payload.get("person_id", "")).strip()
        name = str(payload.get("name", "")).strip()
        email = str(payload.get("email", "")).strip()
        message = str(payload.get("message", "")).strip() or None

        valid_people = {person["id"] for person in _load_people_summary(app.config["PORTAL_CONFIG"])}
        if person_id not in valid_people:
            return jsonify({"error": "Unknown person_id"}), 400
        if not name:
            return jsonify({"error": "name is required"}), 400
        if "@" not in email or "." not in email.split("@")[-1]:
            return jsonify({"error": "email must be valid"}), 400

        claim_store: ClaimStore = app.config["CLAIM_STORE"]
        claim = claim_store.submit_claim(
            person_id=person_id,
            name=name,
            email=email,
            message=message,
        )
        _notify_owner_of_claim(app.config["PORTAL_CONFIG"], app.config["EMAIL_SERVICE"], claim)
        return jsonify({"claim": claim.to_dict()}), 201

    @app.get("/api/admin/claims")
    def list_claims() -> Any:
        error_response = _require_admin(app.config["PORTAL_CONFIG"])
        if error_response is not None:
            return error_response

        status = request.args.get("status")
        claim_store: ClaimStore = app.config["CLAIM_STORE"]
        claims = claim_store.list_claims(status=status)
        return jsonify({"claims": [claim.to_dict() for claim in claims]})

    @app.post("/api/admin/claims/<int:claim_id>/approve")
    def approve_claim(claim_id: int) -> Any:
        error_response = _require_admin(app.config["PORTAL_CONFIG"])
        if error_response is not None:
            return error_response

        payload = request.get_json(silent=True) or {}
        claim_store: ClaimStore = app.config["CLAIM_STORE"]
        try:
            existing_claim = claim_store.get_claim(claim_id)
            share_url = str(payload.get("share_url", "")).strip() or None
            if not share_url:
                share_url = app.config["DRIVE_SHARING_SERVICE"].share_person_folder(
                    existing_claim.person_id,
                    existing_claim.email,
                )
            claim = claim_store.decide_claim(
                claim_id,
                status="approved",
                share_url=share_url,
                decision_note=str(payload.get("decision_note", "")).strip() or None,
            )
        except KeyError:
            return jsonify({"error": "Claim not found"}), 404
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 400

        _notify_guest_of_approval(app.config["PORTAL_CONFIG"], app.config["EMAIL_SERVICE"], claim)
        return jsonify({"claim": claim.to_dict()})

    @app.post("/api/admin/claims/<int:claim_id>/reject")
    def reject_claim(claim_id: int) -> Any:
        error_response = _require_admin(app.config["PORTAL_CONFIG"])
        if error_response is not None:
            return error_response

        payload = request.get_json(silent=True) or {}
        claim_store: ClaimStore = app.config["CLAIM_STORE"]
        try:
            claim = claim_store.decide_claim(
                claim_id,
                status="rejected",
                decision_note=str(payload.get("decision_note", "")).strip() or None,
            )
        except KeyError:
            return jsonify({"error": "Claim not found"}), 404

        _notify_guest_of_rejection(app.config["PORTAL_CONFIG"], app.config["EMAIL_SERVICE"], claim)
        return jsonify({"claim": claim.to_dict()})

    return app


def _load_people_summary(config: PortalConfig) -> list[dict[str, Any]]:
    labels_path = config.bundle_dir / "labels.json"
    labels: dict[str, str] = {}
    if labels_path.is_file():
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            labels = {str(key): str(value) for key, value in payload.items()}

    thumbnails_dir = config.bundle_dir / "thumbnails"
    people: list[dict[str, Any]] = []
    for thumbnail_path in sorted(thumbnails_dir.glob("person_*.webp")):
        person_id = thumbnail_path.stem
        people.append(
            {
                "id": person_id,
                "label": labels.get(person_id) or person_id,
                "thumbnail_url": f"/api/thumbnails/{person_id}",
            }
        )

    return people


def _build_search_engine(
    config: PortalConfig,
    *,
    embedding_provider: EmbeddingProvider | None,
) -> tuple[BundleSearchEngine | None, str | None]:
    try:
        engine = BundleSearchEngine(
            config.bundle_dir,
            embedding_provider=embedding_provider or get_default_embedding_provider(),
            collection_id=str(config.portal_config.get("collection_id", "image_sorter")),
        )
    except Exception as exc:
        return None, str(exc)

    return engine, None


def _require_admin(config: PortalConfig) -> Any | None:
    expected_token = config.admin_token
    if not expected_token:
        return jsonify({"error": "Admin token is not configured"}), 503

    provided_token = request.headers.get("X-Admin-Token", "").strip()
    if provided_token != expected_token:
        return jsonify({"error": "Admin authorization failed"}), 401

    return None


def _smtp_is_configured(portal_config: dict[str, Any]) -> bool:
    smtp = portal_config.get("smtp")
    return isinstance(smtp, dict) and bool(str(smtp.get("host", "")).strip())


def _drive_is_configured(portal_config: dict[str, Any]) -> bool:
    drive = portal_config.get("drive")
    mappings = drive.get("folder_mapping") if isinstance(drive, dict) else None
    return isinstance(mappings, dict) and bool(mappings)


def _notify_owner_of_claim(config: PortalConfig, email_service: EmailService, claim: Any) -> None:
    admin_email = str(config.portal_config.get("admin_email", "")).strip()
    if not admin_email:
        return
    email_service.send(
        to_address=admin_email,
        subject=f"New claim request for {config.event_name}",
        text_body=(
            f"New claim submitted for {claim.person_id}\n"
            f"Name: {claim.name}\n"
            f"Email: {claim.email}\n"
            f"Message: {claim.message or '(none)'}\n"
            f"Claim ID: {claim.claim_id}\n"
        ),
    )


def _notify_guest_of_approval(config: PortalConfig, email_service: EmailService, claim: Any) -> None:
    email_service.send(
        to_address=claim.email,
        subject=f"Your {config.event_name} photos are ready",
        text_body=(
            f"Hi {claim.name},\n\n"
            f"Your request for {claim.person_id} was approved.\n"
            f"Share link: {claim.share_url or '(not set)'}\n"
            f"Note: {claim.decision_note or '(none)'}\n"
        ),
    )


def _notify_guest_of_rejection(config: PortalConfig, email_service: EmailService, claim: Any) -> None:
    email_service.send(
        to_address=claim.email,
        subject=f"Update on your {config.event_name} photo request",
        text_body=(
            f"Hi {claim.name},\n\n"
            f"Your request for {claim.person_id} was declined.\n"
            f"Note: {claim.decision_note or '(none)'}\n"
        ),
    )



try:
    app = create_app()
except Exception:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5060, debug=True)
