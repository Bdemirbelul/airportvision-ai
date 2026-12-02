from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import Settings, get_settings
from app.schemas.simulation import Scenario, SimulationEvents, SimulationState
from app.services.scenario_loader import load_scenario
from app.services.simulation_engine import build_events, build_state

router = APIRouter(prefix="/simulation", tags=["simulation"])


def _scenario(settings: Settings) -> Scenario:
    return load_scenario(str(settings.scenario_file))


@router.get("/scenario", response_model=Scenario)
def get_scenario(settings: Settings = Depends(get_settings)) -> Scenario:
    return _scenario(settings)


@router.get("/state", response_model=SimulationState)
def get_state(
    t: float = Query(0, ge=0, description="Scenario time in seconds"),
    settings: Settings = Depends(get_settings),
) -> SimulationState:
    try:
        return build_state(_scenario(settings), t)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/events", response_model=SimulationEvents)
def get_events(
    t: float = Query(0, ge=0, description="Scenario time in seconds"),
    settings: Settings = Depends(get_settings),
) -> SimulationEvents:
    try:
        return build_events(_scenario(settings), t)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
