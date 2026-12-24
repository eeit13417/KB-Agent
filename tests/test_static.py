"""Tests for app/static.py: HTML is revalidated, hashed assets keep default caching."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.static import FrontendStaticFiles


def make_client(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1);", encoding="utf-8")
    app = FastAPI()
    app.mount("/", FrontendStaticFiles(directory=tmp_path, html=True), name="frontend")
    return TestClient(app)


def test_root_page_is_no_cache(tmp_path):
    response = make_client(tmp_path).get("/")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_index_html_is_no_cache(tmp_path):
    response = make_client(tmp_path).get("/index.html")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_hashed_asset_keeps_default_caching(tmp_path):
    response = make_client(tmp_path).get("/assets/index-abc123.js")
    assert response.status_code == 200
    assert "cache-control" not in response.headers


def test_revalidation_returns_304(tmp_path):
    client = make_client(tmp_path)
    etag = client.get("/").headers["etag"]
    response = client.get("/", headers={"If-None-Match": etag})
    assert response.status_code == 304
