import pytest

from app.config import get_settings
from app.services.scenario_loader import load_scenario
from app.services.simulation_engine import build_events, build_state, lerp_heading, sample_aircraft


@pytest.fixture
def scenario():
    return load_scenario(str(get_settings().scenario_file))


def by_callsign(state, callsign):
    return next(item for item in state.aircraft if item.callsign == callsign)


def test_heading_wrap_uses_shortest_path():
    assert lerp_heading(350, 10, 0.5) == pytest.approx(0)
    assert lerp_heading(90, 180, 0.5) == pytest.approx(135)


def test_parked_aircraft_stays_on_stand(scenario):
    state = build_state(scenario, 12.5)
    parked = by_callsign(state, "AVN101")
    assert parked.activity == "parked"
    assert parked.visible is True
    assert parked.x == pytest.approx(320)
    assert parked.y == pytest.approx(182)
    assert parked.speed_kts == pytest.approx(0)
    assert parked.stand_id == "S2"
    assert parked.is_simulated is True
    assert parked.source == "simulation"


def test_takeoff_interpolation_and_crossing(scenario):
    at_five = by_callsign(build_state(scenario, 5), "AVN318")
    at_six = by_callsign(build_state(scenario, 6), "AVN318")
    at_ten = by_callsign(build_state(scenario, 10), "AVN318")
    at_fifteen = build_state(scenario, 15)

    assert at_five.activity == "taxiing"
    assert at_six.activity == "taking_off"
    assert at_ten.activity == "taking_off"
    assert at_ten.x == pytest.approx(376.6666667)
    assert at_ten.y == pytest.approx(466)
    assert at_ten.speed_kts == pytest.approx(83.3333333)
    assert at_ten.heading == pytest.approx(90)

    departure = by_callsign(at_fifteen, "AVN318")
    assert departure.x == pytest.approx(640)
    assert departure.y == pytest.approx(466)
    occupied = {item.runway_id: item for item in at_fifteen.runways}
    assert occupied["rwy-09-27"].occupied is True
    assert occupied["rwy-09-27"].callsigns == ["AVN318"]
    assert occupied["rwy-18-36"].occupied is True
    assert occupied["rwy-18-36"].callsigns == ["AVN318"]
    assert "evt-318-cross" in {event.id for event in at_fifteen.events}


def test_taxi_and_arrival_samples(scenario):
    taxi = by_callsign(build_state(scenario, 10), "AVN204")
    assert taxi.activity == "taxiing"
    assert taxi.x == pytest.approx(720)
    assert taxi.y == pytest.approx(310)

    arrival_state = build_state(scenario, 50)
    arrival = by_callsign(arrival_state, "AVN512")
    assert arrival.visible is True
    assert arrival.activity == "landing"
    assert arrival.x == pytest.approx(896.363636, abs=1e-3)
    occupied = {item.runway_id: item for item in arrival_state.runways}
    assert occupied["rwy-09-27"].callsigns == ["AVN512"]
    assert occupied["rwy-18-36"].occupied is False


def test_departure_clears_the_runway(scenario):
    state = build_state(scenario, 40)
    departure = by_callsign(state, "AVN318")
    assert departure.visible is False
    assert departure.location_label == "Departed"
    assert all(item.occupied is False for item in state.runways)
    hidden = by_callsign(state, "AVN512")
    assert hidden.visible is False


def test_events_follow_the_clock(scenario):
    assert len(build_events(scenario, 0).events) == 4
    assert len(build_events(scenario, 10).events) == 6
    assert len(build_events(scenario, 50).events) == 13
    assert len(build_events(scenario, 90).events) == 14
    later = build_events(scenario, 500)
    assert later.time_sec == 90
    assert len(later.events) == 14
    for event in scenario.events:
        assert event.is_simulated is True
        assert event.source == "simulation"
        assert event.message.lower().startswith("simulated")


def test_direct_sample_matches_state(scenario):
    aircraft = next(item for item in scenario.aircraft if item.callsign == "AVN204")
    sampled = sample_aircraft(aircraft, 10)
    assert sampled.callsign == "AVN204"
    assert sampled.is_simulated is True


def test_api_state_uses_camel_case_and_labels_simulation(client):
    response = client.get("/api/simulation/state", params={"t": 15})
    assert response.status_code == 200
    body = response.json()
    assert body["isSimulated"] is True
    assert body["source"] == "simulation"
    assert "not" in body["disclaimer"].lower()
    assert body["timeSec"] == 15
    assert "duration_sec" not in body
    runways = {item["runwayId"]: item for item in body["runways"]}
    assert runways["rwy-09-27"]["occupied"] is True
    assert runways["rwy-18-36"]["callsigns"] == ["AVN318"]
    assert all(event["isSimulated"] is True for event in body["events"])


def test_api_events_are_filtered(client):
    response = client.get("/api/simulation/events", params={"t": 10})
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "simulation"
    assert len(body["events"]) == 6
    assert all(event["t"] <= 10 for event in body["events"])


def test_api_scenario(client):
    response = client.get("/api/simulation/scenario")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "sprint1-harborfield-demo"
    assert body["isSimulated"] is True
    assert len(body["aircraft"]) == 5
    assert len(body["airport"]["zones"]) >= 8


def test_negative_time_is_rejected(client):
    response = client.get("/api/simulation/state", params={"t": -1})
    assert response.status_code == 422
