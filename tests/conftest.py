import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from vesti.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings.model_validate(
        {
            "memory": {"db_path": str(tmp_path / "test.db")},
            # Routing is exercised in test_router.py; elsewhere tests pin the
            # model on purpose, so keep the router out of the way.
            "router": {"enabled": False},
            "tools": {
                "workspace": str(tmp_path / "workspace"),
                "allow_shell": True,
                "search_backend": "none",
            },
        }
    )
