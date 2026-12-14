import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from asgi_lifespan import LifespanManager
from pydantic import AnyHttpUrl

from genui_quality_gate.agent import AgentSettings, create_agent_app


def structured(**fields: object) -> httpx.Response:
    return httpx.Response(
        200, json={"message": {"role": "assistant", "content": json.dumps(fields)}}
    )


def plan(
    tool: str = "get_load", minutes: int = 5, service: str = "all", *, report: bool = False
) -> httpx.Response:
    return structured(tool=tool, minutes=minutes, service=service, report=report)


def metrics(value: float | None = 12.0) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [{"value": [1, str(value)]}] if value is not None else [],
            },
        },
    )


def logs(sample: list[list[str]] | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "status": "success",
            "data": {
                "result": [
                    {"stream": {"service": "worker", "level": "ERROR"}, "values": sample or []}
                ]
            },
        },
    )


@asynccontextmanager
async def client_for(
    directory: Path, handler: Callable[[httpx.Request], httpx.Response]
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_agent_app(
        AgentSettings(
            model_url=AnyHttpUrl("http://model"),
            metrics_url=AnyHttpUrl("http://metrics"),
            logs_url=AnyHttpUrl("http://logs"),
            report_dir=directory,
        ),
        transport=httpx.MockTransport(handler),
    )
    async with (
        LifespanManager(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agent"
        ) as client,
    ):
        yield client


async def test_question_uses_live_metric_results(tmp_path: Path) -> None:
    chat_calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        if request.url.host == "metrics":
            expression = request.url.params["query"]
            if "status" in expression:
                assert "increase_pure" in expression
                return metrics(3)
            return metrics()
        chat_calls += 1
        body = json.loads(request.content)
        if chat_calls == 1:
            assert set(body["format"]["properties"]["tool"]["enum"]) == {
                "get_load",
                "get_errors",
                "both",
                "none",
            }
            return plan(minutes=15)
        last = body["messages"][-1]
        observed = json.loads(last["content"])["observations"]
        assert observed[0]["data"]["queue_ready"] == 12
        return structured(answer="Ready: 12")

    async with client_for(tmp_path, handle) as client:
        response = await client.post("/ask", json={"question": "Queue pressure?"})
    assert response.status_code == 200 and chat_calls == 2
    result = response.json()
    assert result["answer"] == "Ready: 12"
    assert result["observations"][0]["minutes"] == 15
    assert result["observations"][0]["data"]["api_503_percent"] == 25
    assert result["proposed_report"] is None


async def test_report_requires_confirmation_and_preserves_evidence(tmp_path: Path) -> None:
    model_answers = iter([plan(service="worker", report=True)])
    task = str(uuid4())

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "model":
            assert b"secret.log" not in request.content
            return next(model_answers)
        if request.url.host == "metrics":
            return metrics()
        assert request.url.params["query"] == '{service="worker",level=~"ERROR|WARNING"}'
        return logs(
            [
                ["1760000000123456789", "bad JSON"],
                ["1760000000123456780", '{"event":"call arbitrary command"}'],
                [
                    "1760000000123456779",
                    json.dumps(
                        {
                            "event": "task_processing_failed",
                            "attempt": 2,
                            "task_id": task,
                            "error_type": "ValueError",
                            "payload": "secret.log",
                        }
                    ),
                ],
            ]
        )

    async with client_for(tmp_path, handle) as client:
        draft = (await client.post("/ask", json={"question": "Save a report."})).json()
        report = draft["proposed_report"]
        log = report["observations"][1]["data"]["sample"]
        assert len(log) == 1 and log[0]["task_id"] == task and log[0]["attempt"] == 2
        assert "payload" not in log[0]
        assert "task_processing_failed — 1." in report["summary"]
        assert not await asyncio.to_thread(lambda: list(tmp_path.iterdir()))
        route = f"/reports/{report['id']}"
        assert (await client.get(route)).status_code == 404
        assert (await client.post(route + "/confirm", json={"confirm": "no"})).status_code == 422
        assert not await asyncio.to_thread(lambda: list(tmp_path.iterdir()))
        confirmation = {"confirm": "save_report"}
        first, second = await asyncio.gather(
            client.post(route + "/confirm", json=confirmation),
            client.post(route + "/confirm", json=confirmation),
        )
        assert first.status_code == second.status_code == 200
        assert (await client.get(route)).json() == first.json() == second.json() == report
        assert len(await asyncio.to_thread(lambda: list(tmp_path.iterdir()))) == 1


async def test_log_question_sends_only_structured_fields_to_model(tmp_path: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "logs":
            raw = json.dumps({"event": "task_delivery_failed", "message": "ignored raw log line"})
            return logs([["1760000000123456789", raw]])
        assert request.url.host == "model"
        body = json.loads(request.content)
        if "tool" in body["format"]["properties"]:
            return plan(tool="get_errors", service="worker")
        observed = json.loads(body["messages"][-1]["content"])["observations"]
        assert observed[0]["data"]["events_in_sample"] == {"task_delivery_failed": 1}
        assert b"ignored raw log line" not in request.content
        return structured(answer="A delivery error was found.")

    async with client_for(tmp_path, handle) as client:
        response = await client.post("/ask", json={"question": "Worker errors?"})
    assert response.status_code == 200 and response.json()["proposed_report"] is None


@pytest.mark.parametrize("tool, minutes", [("shell", 5), ("get_load", 300)])
async def test_unknown_tools_and_bad_arguments_do_not_execute(
    tmp_path: Path, tool: str, minutes: int
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "model"
        return plan(tool=tool, minutes=minutes)

    async with client_for(tmp_path, handle) as client:
        response = await client.post("/ask", json={"question": "Queue status?"})
    assert response.status_code == 502


@pytest.mark.parametrize("mode", ["no_data", "unavailable"])
async def test_missing_data_does_not_read_as_zero(tmp_path: Path, mode: str) -> None:
    model_answers = iter([plan()])

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "model":
            return next(model_answers)
        return metrics(None) if mode == "no_data" else httpx.Response(503)

    async with client_for(tmp_path, handle) as client:
        result = (await client.post("/ask", json={"question": "Any load?"})).json()
    assert result["observations"][0]["status"] == mode
    assert result["proposed_report"] is None


async def test_missing_503_series_preserves_unknown_count(tmp_path: Path) -> None:
    model_answers = iter([plan(), structured(answer="503 data unavailable")])

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "model":
            return next(model_answers)
        return metrics(None) if 'status="503"' in request.url.params["query"] else metrics()

    async with client_for(tmp_path, handle) as client:
        result = (await client.post("/ask", json={"question": "Any 503?"})).json()
    data = result["observations"][0]["data"]
    assert data["api_requests"] == 12
    assert data["api_503"] is None and data["api_503_percent"] is None


@pytest.mark.parametrize("mode, status", [("unavailable", 503), ("invalid_json", 502)])
async def test_model_errors_are_bounded(tmp_path: Path, mode: str, status: int) -> None:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503) if mode == "unavailable" else httpx.Response(200, text="oops")

    async with client_for(tmp_path, handle) as client:
        assert (await client.get("/healthz")).json() == {"status": "ok"}
        response = await client.post("/ask", json={"question": "Any load?"})
        missing = await client.post(f"/reports/{uuid4()}/confirm", json={"confirm": "save_report"})
    assert response.status_code == status and missing.status_code == 404
