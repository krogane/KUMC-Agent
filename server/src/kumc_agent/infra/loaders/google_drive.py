from __future__ import annotations

from pathlib import Path


class GoogleDriveLoader:
    def __init__(
        self,
        *,
        folder_id: str,
        credentials_path: str,
        raw_dir: Path,
        max_files: int,
        batch_size: int,
        download_max_retries: int,
        download_retry_initial_delay_seconds: float,
        download_retry_max_delay_seconds: float,
        download_retry_backoff_multiplier: float,
        pdf_ocr_model_path: str,
        metadata_cards_enabled: bool = False,
    ) -> None:
        self._folder_id = folder_id
        self._credentials_path = credentials_path
        self._raw_dir = raw_dir
        self._max_files = max_files
        self._batch_size = batch_size
        self._download_max_retries = download_max_retries
        self._download_retry_initial_delay_seconds = (
            download_retry_initial_delay_seconds
        )
        self._download_retry_max_delay_seconds = download_retry_max_delay_seconds
        self._download_retry_backoff_multiplier = (
            download_retry_backoff_multiplier
        )
        self._pdf_ocr_model_path = pdf_ocr_model_path
        self._metadata_cards_enabled = metadata_cards_enabled

    def load(self) -> int:
        if not self._folder_id:
            return 0
        from kumc_agent.infra.loaders.google_drive_impl import (
            download_drive_markdown,
        )

        docs_dir = self._raw_dir / "docs"
        sheets_dir = self._raw_dir / "sheets"
        docs_dir.mkdir(parents=True, exist_ok=True)
        sheets_dir.mkdir(parents=True, exist_ok=True)
        docs_count, sheets_count = download_drive_markdown(
            metadata_cards_enabled=self._metadata_cards_enabled,
            drive_folder_id=self._folder_id,
            docs_dir=docs_dir,
            sheets_dir=sheets_dir,
            google_application_credentials=self._credentials_path,
            pdf_ocr_model_path=self._pdf_ocr_model_path,
            drive_max_files=self._max_files,
            drive_batch_size=self._batch_size,
            drive_download_max_retries=self._download_max_retries,
            drive_download_retry_initial_delay_seconds=(
                self._download_retry_initial_delay_seconds
            ),
            drive_download_retry_max_delay_seconds=(
                self._download_retry_max_delay_seconds
            ),
            drive_download_retry_backoff_multiplier=(
                self._download_retry_backoff_multiplier
            ),
            skip_existing=True,
            update_existing=True,
            sync_deleted=True,
        )
        return int(docs_count) + int(sheets_count)
