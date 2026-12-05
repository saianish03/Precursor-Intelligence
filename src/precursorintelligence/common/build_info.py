"""The commit an image was built from, baked in by the build (docker/*.Dockerfile), since images carry no .git.

``PI_GIT_SHA`` is the full commit; ``PI_GIT_DIRTY`` says whether the working tree had uncommitted changes
(``true``/``false``; CI and CD build clean checkouts and pass ``false``). Both are unset outside an image.
"""

from __future__ import annotations

import os

GIT_SHA_ENV = "PI_GIT_SHA"
GIT_DIRTY_ENV = "PI_GIT_DIRTY"
# The old name gold read; still honoured when it is the only one set.
LEGACY_GIT_COMMIT_ENV = "PI_GIT_COMMIT"


def image_git_sha() -> str | None:
    """The commit baked into the image, or None outside one."""
    return os.environ.get(GIT_SHA_ENV) or os.environ.get(LEGACY_GIT_COMMIT_ENV) or None


def image_git_dirty() -> bool | None:
    """True/False as the build recorded it; None when the build did not say (unset or not true/false)."""
    return {"true": True, "false": False}.get(os.environ.get(GIT_DIRTY_ENV, "").strip().lower())
