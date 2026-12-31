"""Keep the tests away from Gemini, the real database and the real reports.

This runs before app is imported. Variables that are already set win over .env.
"""
import os
import shutil
import tempfile

TEST_DATABASE = "lendwise_test"
os.environ["MONGODB_DATABASE"] = TEST_DATABASE
os.environ["GEMINI_API_KEY"] = ""    # building a real Gemini client fails without a key
os.environ["REPORT_DIR"] = tempfile.mkdtemp(prefix="lendwise_reports_")

import pytest
from pymongo.errors import PyMongoError

from app.main import get_storage


@pytest.fixture
def storage():
    """The app's storage on an empty test database. Needs the MongoDB container."""
    storage = get_storage()
    assert storage.database.name == TEST_DATABASE
    try:
        storage.database.client.drop_database(TEST_DATABASE)
    except PyMongoError:
        pytest.skip("MongoDB is not running")
    yield storage
    storage.database.client.drop_database(TEST_DATABASE)


def pytest_sessionfinish():
    shutil.rmtree(os.environ["REPORT_DIR"], ignore_errors=True)
    try:
        get_storage().database.client.drop_database(TEST_DATABASE)
    except PyMongoError:
        pass
