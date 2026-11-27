"""Stage 6: comparison projects (create, restore, personal places)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import PointsRequest, ProjectCreateRequest, ProjectUpdateRequest
from backend.services import project_service as svc

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.post("", status_code=201)
def create_project(payload: ProjectCreateRequest, db: Session = Depends(get_db)) -> dict:
    """Create a comparison session (market, budget, value of an hour, weights)."""
    project = svc.create_project(
        db,
        name=payload.name,
        market_id=payload.market_id,
        budget_monthly=payload.budget_monthly,
        hour_value=payload.hour_value,
        weights=payload.weights.model_dump(),
    )
    return svc.project_state(db, project)


@router.get("/{project_id}")
def get_project_state(project_id: int, db: Session = Depends(get_db)) -> dict:
    """Full project state, so the page can be restored after a reload."""
    return svc.project_state(db, svc.get_project(db, project_id))


@router.patch("/{project_id}")
def update_project(project_id: int, payload: ProjectUpdateRequest, db: Session = Depends(get_db)) -> dict:
    """Change the name, monthly budget or value of an hour; recompute costs and scores."""
    project = svc.get_project(db, project_id)
    svc.update_project_settings(
        db, project, name=payload.name, budget_monthly=payload.budget_monthly, hour_value=payload.hour_value
    )
    return svc.project_state(db, project)


@router.post("/{project_id}/points")
def save_user_points(project_id: int, payload: PointsRequest, db: Session = Depends(get_db)) -> dict:
    """Replace personal places, geocode their addresses, recompute costs."""
    project = svc.get_project(db, project_id)
    report = svc.save_user_points(db, project, [point.model_dump() for point in payload.points])
    return {"points": report, "project": svc.project_state(db, project)}
