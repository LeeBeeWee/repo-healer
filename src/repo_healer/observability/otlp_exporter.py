"""OTLP/HTTP JSON encoding for an optional traces collector."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from repo_healer import __version__

_KINDS = {"INTERNAL": 1, "SERVER": 2, "CLIENT": 3, "PRODUCER": 4, "CONSUMER": 5}
_STATUS = {"UNSET": 0, "OK": 1, "ERROR": 2}
_logger = logging.getLogger(__name__)


def _value(value: Any) -> dict[str, Any]:
    # Protobuf JSON represents int64 values (including nanoseconds) as strings.
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_value(item) for item in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": _attributes(value)}}
    return {"stringValue": str(value)}


def _attributes(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": _value(v)} for k, v in data.items() if v is not None]


def _encode_span(span: dict[str, Any]) -> dict[str, Any]:
    result = {
        "traceId": span["trace_id"],
        "spanId": span["span_id"],
        "name": span["name"],
        "kind": _KINDS.get(span["kind"], 0),
        "startTimeUnixNano": str(span["start_time_ns"]),
        "endTimeUnixNano": str(span["end_time_ns"]),
        "status": {"code": _STATUS.get(span["status"], 0)},
        "attributes": _attributes(span["attributes"]),
        "events": [
            {
                "name": event["name"],
                "timeUnixNano": str(event["time_ns"]),
                "attributes": _attributes(event["attributes"]),
            }
            for event in span["events"]
        ],
    }
    if span["parent_span_id"]:
        result["parentSpanId"] = span["parent_span_id"]
    return result


async def export_spans(endpoint: str, spans: list[dict[str, Any]]) -> None:
    """Send one completed trace. Remote failures must not change the local run result."""
    if not endpoint or not spans:
        return
    scope = {
        "scope": {"name": "repo_healer", "version": __version__},
        "spans": [_encode_span(span) for span in spans],
    }
    resource = {
        "resource": {"attributes": _attributes({"service.name": "repo-healer"})},
        "scopeSpans": [scope],
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(endpoint, json={"resourceSpans": [resource]})
            response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        _logger.warning("OTLP export failed (%s), trace retained in SQLite", type(exc).__name__)
