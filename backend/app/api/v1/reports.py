from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import HTMLResponse, PlainTextResponse
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, OwnedProject
from app.models import ReportRecord
from app.repositories.scoped import get_scoped, paginate
from app.schemas.common import Page, PageParams
from app.schemas.operations import ReportOut, ReportRequest
from app.services import audit
from app.services import reports as svc

router = APIRouter(prefix="/projects/{project_id}/reports", tags=["reports"])


@router.post("", response_model=ReportOut, status_code=status.HTTP_201_CREATED)
def create_report(
    body: ReportRequest, project: OwnedProject, user: CurrentUser, db: DB
) -> ReportRecord:
    content = svc.build_report(db, project, body.model_dump())
    title = body.title or f"{body.report_type.replace('_', ' ').title()} report"
    rec = ReportRecord(
        project_id=project.id,
        created_by=user.id,
        report_type=body.report_type,
        title=title,
        content=content,
        source={k: v for k, v in body.model_dump().items() if v is not None},
    )
    db.add(rec)
    db.flush()
    audit.record(db, "report.create", "report", rec.id, user_id=user.id, project_id=project.id)
    return rec


@router.get("", response_model=Page[ReportOut])
def list_reports(project: OwnedProject, db: DB, p: PageParams = Depends()) -> dict[str, Any]:
    return paginate(
        db,
        select(ReportRecord).where(ReportRecord.project_id == project.id),
        p.page,
        p.size,
        p.sort,
        ReportRecord,
    )


@router.get("/{report_id}/export", response_model=None)
def export(
    report_id: int,
    project: OwnedProject,
    db: DB,
    format: str = Query("json", pattern="^(json|csv|html)$"),
) -> dict[str, Any] | PlainTextResponse | HTMLResponse:
    rec = get_scoped(db, ReportRecord, report_id, project.id, "Report")
    filename = f"driftlens-report-{rec.id}"
    if format == "csv":
        return PlainTextResponse(
            svc.to_csv(rec.content),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}.csv"'},
        )
    if format == "html":
        return HTMLResponse(
            svc.to_html(rec.title, rec.content),
            headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
        )
    return {"id": rec.id, "title": rec.title, **rec.content}
