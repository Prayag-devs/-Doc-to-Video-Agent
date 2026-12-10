"""Add AI audio selection and comparison report JSON columns to video_edits.

Revision ID: 0004_vedit_cmp_aud
Revises: 0003_video_edit_sync_music
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_vedit_cmp_aud"
down_revision: str | Sequence[str] | None = "0003_video_edit_sync_music"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("video_edits", sa.Column("ai_audio_selection_json", sa.JSON(), nullable=True))
    op.add_column("video_edits", sa.Column("comparison_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("video_edits", "comparison_json")
    op.drop_column("video_edits", "ai_audio_selection_json")
