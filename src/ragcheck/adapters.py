"""Ways to call the system under test.

A target returns a Response. Two kinds are supported:
  * an HTTP endpoint that accepts {"question": "..."} and returns
    {"answer": "...", "citations": [{"source": "...", "text": "..."}], "refused": false}
  * a Python callable with the signature fn(question) -> dict (same shape)
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Citation:
    source: str
    text: str = ""


@dataclass
class Response:
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    latency_s: float = 0.0
    error: str | None = None
    refused: bool | None = None  # None means the system did not say


def parse_payload(payload: object) -> Response:
    """Turn a decoded JSON payload into a Response. Raises ValueError if the shape is wrong."""
    if not isinstance(payload, dict):
        raise ValueError("response must be a JSON object")
    answer = payload.get("answer")
    if not isinstance(answer, str):
        raise ValueError("response is missing a string 'answer'")
    citations: list[Citation] = []
    for item in payload.get("citations") or []:
        if isinstance(item, str):
            citations.append(Citation(source=item))
        elif isinstance(item, dict) and isinstance(item.get("source"), str):
            citations.append(Citation(source=item["source"], text=str(item.get("text") or "")))
        else:
            raise ValueError("each citation needs a 'source' string")
    refused = payload.get("refused")
    if refused is not None and not isinstance(refused, bool):
        raise ValueError("'refused' must be true or false")
    return Response(answer=answer, citations=citations, refused=refused)


def _timed(call: Callable[[], object]) -> Response:
    start = time.perf_counter()
    try:
        response = parse_payload(call())
    except Exception as exc:  # the system under test can fail in any way
        response = Response(error=f"{type(exc).__name__}: {exc}")
    response.latency_s = time.perf_counter() - start
    return response


def http_target(url: str, headers: dict[str, str] | None = None, timeout: float = 30.0) -> Callable[[str], Response]:
    def call(question: str) -> Response:
        def request() -> object:
            body = json.dumps({"question": question}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", **(headers or {})},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f"HTTP {exc.code}") from exc

        return _timed(request)

    return call


def callable_target(fn: Callable[[str], object]) -> Callable[[str], Response]:
    def call(question: str) -> Response:
        return _timed(lambda: fn(question))

    return call


def load_callable(spec: str) -> Callable[[str], object]:
    """Load 'package.module:function' or 'path/to/file.py:function'."""
    if ":" not in spec:
        raise ValueError("callable must look like 'module:function' or 'file.py:function'")
    where, _, name = spec.rpartition(":")
    if where.endswith(".py"):
        path = Path(where)
        if not path.is_file():
            raise ValueError(f"file not found: {where}")
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"cannot import {where}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    fn: Callable[[str], object] | None = getattr(module, name, None)
    if not callable(fn):
        raise ValueError(f"'{name}' is not a callable in {where}")
    return fn
