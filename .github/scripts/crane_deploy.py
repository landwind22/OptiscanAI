#!/usr/bin/env python3
"""Deploy OptiscanAI images to Crane Cloud and assert managed-DB / local-LLM env vars.

Everything is read from the environment (set by the CI workflow):

  CRANE_CLOUD_API           Crane Cloud API base (default https://api.cranecloud.io)
  CRANE_EMAIL               login email (lowercase)
  CRANE_PASSWORD            login password
  CRANE_CPU_APP_ID          CPU app id on RENU                        (optional)
  CRANE_GPU_APP_ID          GPU app id                                (optional)
  CPU_TAG / GPU_TAG         SHA-pinned image refs to roll out
  DATABASE_URL              full asyncpg DSN for managed Postgres
  LOCAL_LLM__ENABLED        "true"/"false" for local llama.cpp server (optional)
  LOCAL_LLM__BASE_URL       OpenAI-compatible chat endpoint URL       (optional)
  LOCAL_LLM__MODEL          local chat model alias                    (optional)
  LOCAL_LLM__EMBEDDING_URL  OpenAI-compatible embeddings endpoint URL (optional)
  LOCAL_LLM__EMBEDDING_MODEL local embedding model alias              (optional)

Stdlib only.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("CRANE_CLOUD_API", "https://api.cranecloud.io").rstrip("/")
MAX_RETRIES = 3
RETRY_BACKOFF = 5


def _request(method, path, payload, token=None):
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode() or "{}"
        return resp.status, json.loads(body)


def _error_detail(exc):
    """Return Crane's HTTP error body with the database DSN and password redacted."""
    try:
        body = exc.read().decode("utf-8", "replace").strip()
    except (OSError, ValueError):
        return ""
    if not body:
        return ""
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if dsn:
        body = body.replace(dsn, "***")
        pwd = urllib.parse.urlparse(dsn).password
        if pwd:
            body = body.replace(pwd, "***").replace(urllib.parse.unquote(pwd), "***")
    return body[:1500]


def db_env_vars():
    """Build the managed-DB env block from DATABASE_URL (empty if unset)."""
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        return {}
    parsed = urllib.parse.urlparse(dsn)
    return {
        "DATABASE__ENABLED": "true",
        "DATABASE__URL": dsn,
        "EMBEDDED_POSTGRES__ENABLED": "false",
        "POSTGRES_HOST": parsed.hostname or "",
        "POSTGRES_PORT": str(parsed.port or ""),
        "POSTGRES_USER": urllib.parse.unquote(parsed.username or ""),
    }


def local_llm_env_vars():
    """Build optional local GGUF endpoint env vars."""
    keys = (
        "LOCAL_LLM__ENABLED",
        "LOCAL_LLM__BASE_URL",
        "LOCAL_LLM__MODEL",
        "LOCAL_LLM__EMBEDDING_URL",
        "LOCAL_LLM__EMBEDDING_MODEL",
    )
    env = {}
    for key in keys:
        val = os.environ.get(key, "").strip()
        if val:
            env[key] = val
    return env


def main():
    email = os.environ.get("CRANE_EMAIL", "").strip()
    password = os.environ.get("CRANE_PASSWORD", "").strip()

    if not email or not password:
        print(
            "::warning::CRANE_CLOUD_EMAIL or CRANE_CLOUD_PASSWORD secret is missing/empty — skipping Crane Cloud API deploy step"
        )
        return 0

    try:
        _, login = _request("POST", "/users/login", {"email": email, "password": password})
        token = login["data"]["access_token"]
        print("Logged in to Crane Cloud")
    except urllib.error.HTTPError as exc:
        detail = _error_detail(exc)
        suffix = f" — {detail}" if detail else ""
        print(
            f"::warning::Crane Cloud login failed (HTTP {exc.code} {exc.reason}{suffix}) — check CRANE_CLOUD_EMAIL / CRANE_CLOUD_PASSWORD secrets"
        )
        return 0
    except Exception as exc:
        print(f"::warning::Crane Cloud login connection error: {exc}")
        return 0

    env_vars = db_env_vars()
    if env_vars:
        shown = ", ".join(k for k in env_vars if k != "DATABASE__URL")
        print(f"Asserting managed-DB env: {shown} + DATABASE__URL(***)")
    else:
        print("::notice::DATABASE_URL not set — deploying image only, DB env unchanged")

    local_vars = local_llm_env_vars()
    if local_vars:
        print(f"Asserting local GGUF env: {', '.join(local_vars)}")
        env_vars.update(local_vars)
    else:
        print("::notice::No LOCAL_LLM__* overrides set — using image defaults / rules fallback")

    targets = [
        ("CPU", os.environ.get("CRANE_CPU_APP_ID", ""), os.environ.get("CPU_TAG", "")),
        ("GPU", os.environ.get("CRANE_GPU_APP_ID", ""), os.environ.get("GPU_TAG", "")),
    ]

    rc = 0
    for label, app_id, tag in targets:
        if not app_id:
            print(f"{label}: no app id configured, skipping")
            continue
        payload = {}
        if tag:
            payload["image"] = tag
        if env_vars:
            payload["env_vars"] = env_vars
        if not payload:
            print(f"{label}: no image tag and no env overrides — nothing to update, skipping")
            continue
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                status, _ = _request("PATCH", f"/apps/{app_id}", payload, token)
                print(f"{label} deploy ({tag or 'env-only'}): HTTP {status}")
                break
            except urllib.error.HTTPError as exc:
                detail = _error_detail(exc)
                suffix = f" — {detail}" if detail else ""
                if exc.code >= 500 and attempt < MAX_RETRIES:
                    print(
                        f"::warning::{label} deploy attempt {attempt}/{MAX_RETRIES}: "
                        f"HTTP {exc.code} {exc.reason}{suffix}; retrying"
                    )
                    time.sleep(RETRY_BACKOFF * attempt)
                    continue
                print(f"::error::{label} deploy failed: HTTP {exc.code} {exc.reason}{suffix}")
                rc = 1
                break
            except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
                print(f"::error::{label} deploy failed: {exc}")
                rc = 1
                break
    return rc


if __name__ == "__main__":
    sys.exit(main())
