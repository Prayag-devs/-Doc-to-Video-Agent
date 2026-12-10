"""Add transcript sync, gap issues, progress log, proposals, and music columns to video_edits.

Revision ID: 0003_video_edit_sync_music
Revises: 0002_video_edits
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_video_edit_sync_music"
down_revision: str | Sequence[str] | None = "0002_video_edits"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("video_edits", sa.Column("original_segments_json", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("video_edits", sa.Column("timeline_issues_json", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("video_edits", sa.Column("activity_log_json", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("video_edits", sa.Column("proposals_json", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("video_edits", sa.Column("progress_pct", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("video_edits", sa.Column("current_operation", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("video_edits", "current_operation")
    op.drop_column("video_edits", "progress_pct")
    op.drop_column("video_edits", "proposals_json")
    op.drop_column("video_edits", "activity_log_json")
    op.drop_column("video_edits", "timeline_issues_json")
    op.drop_column("video_edits", "original_segments_json")
