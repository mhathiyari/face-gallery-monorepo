from __future__ import annotations

from typing import Any

from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build


DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]


class DriveSharingService:
    def share_person_folder(self, person_id: str, guest_email: str) -> str:
        raise NotImplementedError


class NullDriveSharingService(DriveSharingService):
    def share_person_folder(self, person_id: str, guest_email: str) -> str:
        raise RuntimeError("Drive sharing is not configured")


class GoogleDriveSharingService(DriveSharingService):
    def __init__(self, drive_config: dict[str, Any]) -> None:
        self.drive_config = drive_config

    def share_person_folder(self, person_id: str, guest_email: str) -> str:
        folder_mapping = self.drive_config.get("folder_mapping", {})
        if not isinstance(folder_mapping, dict) or person_id not in folder_mapping:
            raise RuntimeError(f"No Drive folder mapping configured for {person_id}")

        folder_id = str(folder_mapping[person_id])
        service = self._build_service()
        service.permissions().create(
            fileId=folder_id,
            body={
                "type": "user",
                "role": "reader",
                "emailAddress": guest_email,
            },
            fields="id",
            sendNotificationEmail=True,
        ).execute()
        return f"https://drive.google.com/drive/folders/{folder_id}"

    def _build_service(self) -> Any:
        token_path = self.drive_config.get("token_path")
        credentials_path = self.drive_config.get("credentials_path")
        if not token_path or not credentials_path:
            raise RuntimeError("Drive credentials_path and token_path are required")

        creds = None
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), DRIVE_SCOPES)
        except FileNotFoundError:
            creds = None

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(GoogleRequest())
        elif not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), DRIVE_SCOPES)
            creds = flow.run_local_server(port=0)
            with open(token_path, "w", encoding="utf-8") as handle:
                handle.write(creds.to_json())

        return build("drive", "v3", credentials=creds)


def build_drive_sharing_service(portal_config: dict[str, Any]) -> DriveSharingService:
    drive = portal_config.get("drive")
    if not isinstance(drive, dict):
        return NullDriveSharingService()
    if not drive.get("folder_mapping"):
        return NullDriveSharingService()
    return GoogleDriveSharingService(drive)
