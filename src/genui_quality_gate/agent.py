import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from genui_quality_gate.agent_runtime import (
    AgentReply,
    Draft,
    InvalidModelReply,
    ModelUnavailable,
    OperationsAgent,
)
from genui_quality_gate.agent_tools import Observation, Signals
from genui_quality_gate.logging import LOGGER_NAME, configure_logging

logger = logging.getLogger(LOGGER_NAME)


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GENUI_AGENT_", extra="ignore")

    model_url: AnyHttpUrl = AnyHttpUrl("http://host.docker.internal:11434")
    model: str = "qwen3:4b"
    metrics_url: AnyHttpUrl = AnyHttpUrl("http://victoria-metrics:8428")
    logs_url: AnyHttpUrl = AnyHttpUrl("http://loki:3100")
    queue_name: str = Field(default="genui.tasks", pattern=r"^[a-zA-Z0-9._-]{1,80}$")
    report_dir: Path = Path("/state")
    timeout_seconds: float = Field(default=120, gt=0, le=300)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class ConfirmReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: Literal["save_report"]


class Report(Draft):
    id: UUID
    created_at: datetime
    observations: list[Observation]


class AskResponse(BaseModel):
    answer: str
    observations: list[Observation]
    proposed_report: Report | None = None


class Reports:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.pending: dict[UUID, Report] = {}
        self.lock = asyncio.Lock()

    def propose(self, draft: Draft, observations: list[Observation]) -> Report:
        now = datetime.now(UTC)
        self.pending = {
            key: value
            for key, value in self.pending.items()
            if now - value.created_at < timedelta(minutes=10)
        }
        if len(self.pending) >= 64:
            self.pending.pop(next(iter(self.pending)))
        report = Report(id=uuid4(), created_at=now, observations=observations, **draft.model_dump())
        self.pending[report.id] = report
        return report

    def read(self, report_id: UUID) -> Report:
        path = self.directory / f"{report_id}.json"
        return Report.model_validate_json(path.read_bytes())

    def write(self, report: Report) -> None:
        temporary = self.directory / f".{report.id}.tmp"
        try:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.directory / f"{report.id}.json")
        finally:
            temporary.unlink(missing_ok=True)

    async def confirm(self, report_id: UUID) -> Report:
        async with self.lock:
            try:
                return await asyncio.to_thread(self.read, report_id)
            except FileNotFoundError:
                pass
            report = self.pending.get(report_id)
            if report is None or datetime.now(UTC) - report.created_at >= timedelta(minutes=10):
                raise FileNotFoundError
            await asyncio.to_thread(self.write, report)
            self.pending.pop(report_id, None)
            return report


def create_agent_app(
    settings: AgentSettings | None = None, *, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    configuration = settings or AgentSettings()
    reports = Reports(configuration.report_dir)
    active = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(configuration.report_dir.mkdir, parents=True, exist_ok=True)
        async with httpx.AsyncClient(
            timeout=configuration.timeout_seconds, trust_env=False, transport=transport
        ) as client:
            signals = Signals(
                client,
                str(configuration.metrics_url).rstrip("/"),
                str(configuration.logs_url).rstrip("/"),
                configuration.queue_name,
            )
            app.state.agent = OperationsAgent(
                client, str(configuration.model_url).rstrip("/"), configuration.model, signals
            )
            yield

    configure_logging("agent")
    app = FastAPI(title="GenUI Operations Agent", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    async def ask(question: Question, request: Request) -> AskResponse:
        agent: OperationsAgent = request.app.state.agent
        if active.locked():
            raise HTTPException(429, "Агент уже обрабатывает запрос.", headers={"Retry-After": "5"})
        try:
            async with active, asyncio.timeout(configuration.timeout_seconds):
                reply: AgentReply = await agent.ask(question.question)
        except ModelUnavailable:
            raise HTTPException(503, "Модель Ollama недоступна.") from None
        except TimeoutError:
            raise HTTPException(504, "Агент не успел завершить запрос.") from None
        except InvalidModelReply:
            raise HTTPException(502, "Модель вернула ответ в неверном формате.") from None
        report = reports.propose(reply.draft, reply.observations) if reply.draft else None
        return AskResponse(
            answer=reply.answer, observations=reply.observations, proposed_report=report
        )

    @app.post("/reports/{report_id}/confirm")
    async def confirm(report_id: UUID, approval: ConfirmReport) -> Report:
        try:
            report = await reports.confirm(report_id)
        except FileNotFoundError:
            raise HTTPException(404, "Черновик не найден или срок подтверждения истёк.") from None
        except (OSError, ValidationError):
            raise HTTPException(503, "Хранилище отчётов недоступно.") from None
        logger.info("incident_report_confirmed", extra={"request_id": str(report.id)})
        return report

    @app.get("/reports/{report_id}")
    async def get_report(report_id: UUID) -> Report:
        try:
            return await asyncio.to_thread(reports.read, report_id)
        except FileNotFoundError:
            raise HTTPException(404, "Сохранённый отчёт не найден.") from None
        except (OSError, ValidationError):
            raise HTTPException(503, "Хранилище отчётов недоступно.") from None

    return app
