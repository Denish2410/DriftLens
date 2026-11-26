"""Persistent experiment execution with progress, cancellation, retries and recovery.

State lives in the ``experiments`` table, so a restarted API or worker can see
what happened. Two dispatch backends exist: an in-process thread pool for
local development and tests, and RQ/Redis for separate worker processes.
Interrupted runs are marked failed - never silently marked successful.
"""

from __future__ import annotations

import json
import platform
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_session_factory
from app.core.errors import AppError, RateLimited
from app.core.logging import get_logger
from app.models import Experiment
from app.models.experiment import TERMINAL
from app.services.storage import resolve_key
from app.workers.handlers import HANDLERS, RETRYABLE, Context

log = get_logger("worker")
HEARTBEAT_EVERY = 2.0


@lru_cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="driftlens-job")


def create_experiment(
    db: Session,
    project_id: int,
    user_id: int,
    exp_type: str,
    config: dict[str, Any],
    seed: int = 0,
    name: str = "",
    model_version_id: int | None = None,
    dataset_version_id: int | None = None,
) -> Experiment:
    if exp_type not in HANDLERS:
        raise AppError(f"Unsupported experiment type {exp_type!r}")
    active = db.scalar(
        select(func.count())
        .select_from(Experiment)
        .where(Experiment.user_id == user_id, Experiment.status.in_(("queued", "running")))
    )
    if (active or 0) >= get_settings().max_concurrent_jobs_per_user:
        raise RateLimited("Too many active experiments; wait for one to finish or cancel it")
    exp = Experiment(
        project_id=project_id,
        user_id=user_id,
        type=exp_type,
        name=name or exp_type.replace("_", " "),
        config=config,
        seed=seed,
        model_version_id=model_version_id,
        dataset_version_id=dataset_version_id,
        max_attempts=2 if exp_type in RETRYABLE else 1,
        environment={"python": platform.python_version()},
    )
    db.add(exp)
    db.flush()
    return exp


def dispatch(experiment_id: int) -> None:
    s = get_settings()
    if s.job_backend == "rq":
        from redis import Redis
        from rq import Queue

        Queue("driftlens", connection=Redis.from_url(s.redis_url)).enqueue(
            execute, experiment_id, job_timeout=s.job_timeout_seconds
        )
    else:
        _pool().submit(execute, experiment_id)


def _save_artifact(exp: Experiment, artifact: dict[str, Any]) -> str:
    key = f"projects/{exp.project_id}/experiments/{exp.id}.json"
    path = resolve_key(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, default=str))
    return key


def load_artifact(exp: Experiment) -> dict[str, Any] | None:
    if not exp.artifact_key:
        return None
    return json.loads(resolve_key(exp.artifact_key).read_text())


def _log_mlflow(exp: Experiment) -> str | None:
    uri = get_settings().mlflow_tracking_uri
    if not uri:
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(f"driftlens-project-{exp.project_id}")
        with mlflow.start_run(run_name=f"{exp.type}-{exp.id}") as run:
            mlflow.log_params(
                {
                    "type": exp.type,
                    "seed": exp.seed,
                    **{k: str(v)[:250] for k, v in exp.config.items()},
                }
            )
            for k, v in exp.summary.items():
                if isinstance(v, int | float) and not isinstance(v, bool):
                    mlflow.log_metric(k, float(v))
            return run.info.run_id
    except Exception as exc:  # tracking must never break an experiment
        log.warning("mlflow_logging_failed", error=type(exc).__name__)
        return None


def execute(experiment_id: int) -> None:
    factory = get_session_factory()
    with factory() as db:
        exp = db.get(Experiment, experiment_id)
        if exp is None or exp.status in TERMINAL:
            return
        if exp.cancel_requested:
            exp.status, exp.finished_at = "cancelled", datetime.now(UTC)
            db.commit()
            return
        exp.status, exp.attempts = "running", exp.attempts + 1
        exp.started_at = exp.heartbeat_at = datetime.now(UTC)
        db.commit()
        start = time.perf_counter()
        last = [0.0]

        def progress(fraction: float) -> None:
            now = time.perf_counter()
            if now - last[0] < HEARTBEAT_EVERY and fraction < 1.0:
                return
            last[0] = now
            # Best-effort: a missed heartbeat must never fail the experiment itself
            # (e.g. SQLite allows one writer while the job's transaction is open).
            try:
                with factory() as s2:
                    row = s2.get(Experiment, experiment_id)
                    if row is not None:
                        row.progress = round(min(max(fraction, 0.0), 1.0), 4)
                        row.heartbeat_at = datetime.now(UTC)
                        s2.commit()
            except OperationalError:
                log.debug("progress_update_skipped", experiment_id=experiment_id)

        def cancelled() -> bool:
            with factory() as s2:
                return bool(
                    s2.scalar(
                        select(Experiment.cancel_requested).where(Experiment.id == experiment_id)
                    )
                )

        try:
            summary, artifact = HANDLERS[exp.type](db, exp, Context(progress, cancelled))
            exp.summary = summary
            if artifact is not None:
                exp.artifact_key = _save_artifact(exp, artifact)
            was_cancelled = bool(summary.get("cancelled")) or cancelled()
            exp.status = "cancelled" if was_cancelled else "completed"
            exp.progress = exp.progress if was_cancelled else 1.0
            exp.error = None
        except Exception as exc:
            db.rollback()
            exp = db.get(Experiment, experiment_id)
            assert exp is not None
            message = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            log.error(
                "experiment_failed",
                experiment_id=experiment_id,
                error=message,
                trace=traceback.format_exc(limit=5),
            )
            if exp.attempts < exp.max_attempts and not isinstance(exc, AppError):
                exp.status, exp.error = "queued", f"retrying after: {message}"[:2000]
                db.commit()
                dispatch(experiment_id)
                return
            exp.status, exp.error = "failed", message[:2000]
        exp.finished_at = datetime.now(UTC)
        exp.duration_ms = (time.perf_counter() - start) * 1000.0
        if exp.status == "completed":
            exp.mlflow_run_id = _log_mlflow(exp)
        db.commit()


def request_cancel(db: Session, exp: Experiment) -> Experiment:
    if exp.status in TERMINAL:
        return exp
    exp.cancel_requested = True
    if exp.status == "queued":
        exp.status, exp.finished_at = "cancelled", datetime.now(UTC)
    return exp


def recover_interrupted(db: Session) -> int:
    """Fail runs whose worker stopped (stale heartbeat); requeue orphaned queued runs."""
    s = get_settings()
    now = datetime.now(UTC)
    stale_before = now - timedelta(seconds=s.job_timeout_seconds)
    count = 0
    for exp in db.scalars(select(Experiment).where(Experiment.status == "running")):
        hb = exp.heartbeat_at
        if hb is not None and hb.tzinfo is None:
            hb = hb.replace(tzinfo=UTC)
        if s.job_backend == "thread" or hb is None or hb < stale_before:
            exp.status, exp.finished_at = "failed", now
            exp.error = "Interrupted: the worker stopped before the experiment finished."
            count += 1
    if s.job_backend == "thread":
        for exp in db.scalars(select(Experiment).where(Experiment.status == "queued")):
            db.flush()
            dispatch(exp.id)
    return count
