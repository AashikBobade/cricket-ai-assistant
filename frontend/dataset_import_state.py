"""Small, testable Streamlit import-form state transitions."""

from __future__ import annotations

from typing import MutableMapping, Any

EPOCH_KEY = "dataset_import_epoch_v131"
FEEDBACK_KEY = "dataset_import_feedback_v131"


def import_widget_keys(epoch: int) -> tuple[str, str]:
    """Return fresh widget keys for an import-form generation."""
    suffix = int(epoch)
    return f"dataset_name_v131_{suffix}", f"cricsheet_zip_v131_{suffix}"


def queue_import_success(state: MutableMapping[str, Any], message: str, epoch: int) -> None:
    """Queue visible success feedback and rotate widget keys on the next rerun."""
    state[FEEDBACK_KEY] = str(message)
    state[EPOCH_KEY] = int(epoch) + 1
