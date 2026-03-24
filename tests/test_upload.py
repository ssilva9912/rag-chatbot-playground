import io
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from retrieval.main import app


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_upload_txt_file_returns_indexed(client, tmp_path):
    import retrieval.main as main_module

    mock_retriever = MagicMock()
    mock_retriever.index_file.return_value = 1

    original_retriever = getattr(main_module, "retriever", None)
    main_module.retriever = mock_retriever

    try:
        with patch("retrieval.main.DOCS_DIR", tmp_path):
            response = client.post(
                "/documents/upload",
                files=[
                    (
                        "files",
                        ("test.txt", io.BytesIO(b"hello world"), "text/plain"),
                    )
                ],
            )
    finally:
        main_module.retriever = original_retriever

    assert response.status_code == 200
    data = response.json()
    assert data["uploaded"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["filename"] == "test.txt"
    assert data["results"][0]["status"] == "indexed"
    assert data["results"][0]["chunks"] == 1


def test_upload_multiple_txt_files_returns_indexed(client, tmp_path):
    import retrieval.main as main_module

    mock_retriever = MagicMock()
    mock_retriever.index_file.return_value = 2

    original_retriever = getattr(main_module, "retriever", None)
    main_module.retriever = mock_retriever

    try:
        with patch("retrieval.main.DOCS_DIR", tmp_path):
            response = client.post(
                "/documents/upload",
                files=[
                    ("files", ("a.txt", io.BytesIO(b"file a"), "text/plain")),
                    ("files", ("b.txt", io.BytesIO(b"file b"), "text/plain")),
                ],
            )
    finally:
        main_module.retriever = original_retriever

    assert response.status_code == 200
    data = response.json()
    assert data["uploaded"] == 2
    assert len(data["results"]) == 2
    assert {r["filename"] for r in data["results"]} == {"a.txt", "b.txt"}
    assert all(r["status"] == "indexed" for r in data["results"])
    assert all(r["chunks"] == 2 for r in data["results"])


def test_upload_returns_503_when_retriever_not_initialized(client):
    import retrieval.main as main_module

    original_retriever = getattr(main_module, "retriever", None)
    main_module.retriever = None

    try:
        response = client.post(
            "/documents/upload",
            files=[
                (
                    "files",
                    ("test.txt", io.BytesIO(b"hello world"), "text/plain"),
                )
            ],
        )
    finally:
        main_module.retriever = original_retriever

    assert response.status_code == 503
