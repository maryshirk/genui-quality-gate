import asyncio
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field

Source = Literal["metrics", "logs"]
Service = Literal["all", "api", "source", "worker"]
Window = Annotated[int, Field(strict=True, ge=1, le=60)]

EVENTS = {
    "batch_failed",
    "broker_unavailable",
    "database_pool_unavailable",
    "model_load_failed",
    "request_failed",
    "source_backoff",
    "task_dead_lettered",
    "task_delivery_failed",
    "task_load_shed",
    "task_processing_failed",
    "task_retry",
}


class LoadQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minutes: Window = 5


class LogQuery(LoadQuery):
    service: Service = "all"


class Observation(BaseModel):
    source: Source
    status: Literal["ok", "no_data", "unavailable"]
    captured_at: datetime
    minutes: int
    data: dict[str, object] = Field(default_factory=dict)


class MetricPoint(BaseModel):
    value: tuple[float, str]


class MetricResult(BaseModel):
    result: list[MetricPoint]
    result_type: Literal["vector"] = Field(alias="resultType")


class MetricResponse(BaseModel):
    status: Literal["success"]
    data: MetricResult


class LogStream(BaseModel):
    stream: dict[str, str]
    values: list[tuple[str, str]]


class LogResult(BaseModel):
    result: list[LogStream]


class LogResponse(BaseModel):
    status: Literal["success"]
    data: LogResult


class Signals:
    def __init__(
        self, client: httpx.AsyncClient, metrics_url: str, logs_url: str, queue: str
    ) -> None:
        self.client = client
        self.metrics_url = metrics_url
        self.logs_url = logs_url
        self.queue = queue

    async def metric(self, expression: str, now: datetime) -> float | None:
        response = await self.client.get(
            f"{self.metrics_url}/api/v1/query",
            params={"query": expression, "time": now.timestamp()},
            timeout=5,
        )
        response.raise_for_status()
        points = MetricResponse.model_validate_json(response.content).data.result
        if not points:
            return None
        value = float(points[0].value[1])
        return round(value, 3) if math.isfinite(value) else None

    async def load(self, args: LoadQuery) -> Observation:
        now = datetime.now(UTC)
        queue = f"queue={json.dumps(self.queue)}"
        dlq = f"queue={json.dumps(self.queue + '.dlq')}"
        window = f"{args.minutes}m"
        route = 'route=~"/api/v1/tasks|/process"'
        ready = f"rabbitmq_detailed_queue_messages_ready{{{queue}}}"
        requests = "genui_http_requests_total"
        queries = {
            "queue_ready": f"max({ready})",
            "queue_ready_peak": f"max(max_over_time({ready}[{window}]))",
            "queue_limit": f"max(genui_queue_ready_limit{{{queue}}})",
            "dlq_ready": f"max(rabbitmq_detailed_queue_messages_ready{{{dlq}}})",
            "workers_tasks_per_second": (
                f'sum(rate(genui_worker_tasks_total{{outcome="ok"}}[{window}]))'
            ),
            "api_requests": f"sum(increase_pure({requests}{{{route}}}[{window}]))",
            "api_503": f'sum(increase_pure({requests}{{{route},status="503"}}[{window}]))',
        }
        try:
            values = await asyncio.gather(*(self.metric(query, now) for query in queries.values()))
        except (httpx.HTTPError, ValueError):
            return Observation(
                source="metrics", status="unavailable", captured_at=now, minutes=args.minutes
            )
        result = dict(zip(queries, values, strict=True))
        total, rejected = result["api_requests"], result["api_503"]
        result["api_503_percent"] = (
            round(100 * rejected / total, 2) if total and rejected is not None else None
        )
        return Observation(
            source="metrics",
            status="ok" if any(value is not None for value in values) else "no_data",
            captured_at=now,
            minutes=args.minutes,
            data={"queue": self.queue, **result},
        )

    async def errors(self, args: LogQuery) -> Observation:
        now = datetime.now(UTC)
        service = (
            'service=~"api|source|worker"' if args.service == "all" else f'service="{args.service}"'
        )
        try:
            response = await self.client.get(
                f"{self.logs_url}/loki/api/v1/query_range",
                params={
                    "query": f'{{{service},level=~"ERROR|WARNING"}}',
                    "start": int((now - timedelta(minutes=args.minutes)).timestamp() * 1e9),
                    "end": int(now.timestamp() * 1e9),
                    "limit": 16,
                    "direction": "backward",
                },
                timeout=5,
            )
            response.raise_for_status()
            streams = LogResponse.model_validate_json(response.content).data.result
        except (httpx.HTTPError, ValueError):
            return Observation(
                source="logs", status="unavailable", captured_at=now, minutes=args.minutes
            )
        entries = [
            (stamp, entry)
            for stream in streams
            for stamp, raw in stream.values
            if (entry := clean_log(stamp, raw, stream.stream)) is not None
        ]
        entries.sort(key=lambda pair: pair[0], reverse=True)
        sample = [entry for _, entry in entries[:16]]
        return Observation(
            source="logs",
            status="ok",
            captured_at=now,
            minutes=args.minutes,
            data={
                "service": args.service,
                "sample": sample,
                "sample_size": len(sample),
                "events_in_sample": dict(Counter(str(entry["event"]) for entry in sample)),
            },
        )


def clean_log(stamp: str, raw: str, labels: dict[str, str]) -> dict[str, object] | None:
    service, level = labels.get("service"), labels.get("level")
    if service not in {"api", "source", "worker"} or level not in {"WARNING", "ERROR"}:
        return None
    try:
        timestamp = datetime.fromtimestamp(int(stamp) / 1e9, tz=UTC).isoformat()
        value = json.loads(raw)
    except (ValueError, OverflowError, OSError):
        return None
    if not isinstance(value, dict):
        return None
    event = value.get("event")
    if not isinstance(event, str) or event not in EVENTS:
        return None
    result: dict[str, object] = {
        "timestamp": timestamp,
        "service": service,
        "level": level,
        "event": event,
    }
    attempt = value.get("attempt")
    if type(attempt) is int and 1 <= attempt <= 10000:
        result["attempt"] = attempt
    error = value.get("error_type")
    if isinstance(error, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,49}", error):
        result["error_type"] = error
    task = value.get("task_id")
    if isinstance(task, str):
        try:
            result["task_id"] = str(UUID(task))
        except ValueError:
            return result
    return result
