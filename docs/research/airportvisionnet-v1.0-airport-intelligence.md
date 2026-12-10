# AirportVisionNet v1.0 — Airport scene intelligence

Training is prohibited. The scene graph, activity engine, stand book, and event list are deterministic functions of tracks, zones, and rules. They do not read untrained network weights, and they are not certified operational alerts.

Geometry is the image plane unless the caller supplies a homography. Distances in the graph are pixels. The package does not convert an uncalibrated image into metres.

## Scene graph

Each `SceneNode` can carry a track id, class name, detection confidence, box, optional mask reference, image position, image velocity, motion uncertainty, visibility, zone names, activity state, timestamp, and a provenance tuple. Provenance is a label such as `external` or a later checkpoint id. It is how a consumer tells a fixture from a detection.

Relations, all in the image plane:

| Relation | Rule |
| --- | --- |
| `inside_zone` | object center is inside the configured polygon |
| `intersects_zone` | the center is outside and a box corner still meets the polygon |
| `associated_stand` | `inside_zone` and the zone kind is `stand` |
| `near_object` | centers are within `near_px` |
| `overlapping` | paired axis-aligned IoU is positive |
| `moving_toward` | the source velocity points toward the other center |
| `moving_away` | the source velocity points away |
| `stationary_near` | near, and the velocity norm is below 0.5 px per step |

Candidate pairs come from a grid whose cell size is `near_px`. A node is compared with the occupied cells in its 3×3 neighborhood, and only with a higher track id, so the pair list is not a full Cartesian product. Empty neighborhoods do no work.

## Activity

`ActivityEngine` replaces a one-frame label with a per-track state. States are `unknown`, `stationary`, `moving`, `parked`, `taxiing`, `runway_movement`, `potential_landing`, and `potential_takeoff`.

A proposed state is committed only after it has been repeated for `hysteresis` steps and the current state has lasted `min_duration` steps. `unknown` may be left without waiting out the minimum duration. While the proposal disagrees with the committed state, uncertainty stays elevated. An occluded update (`visible=False`) keeps the previous state, increments dwell, and adds 0.2 to uncertainty, capped at 1.

Proposal rules:

- stand and speed at most 0.5 px: `parked`
- taxiway and speed at least 1.5 px: `taxiing`
- runway and speed at least 1.5 px: `potential_landing` only when the track has at least five observations, the caller marked runway entry, and acceleration is below −0.2
- the same runway case is `potential_takeoff` only with runway exit and acceleration above 0.2
- otherwise a fast runway track is `runway_movement`
- speed at most 0.5 px elsewhere is `stationary`; speed at least 1.5 px is `moving`; the gap is `unknown`

Runway direction alone cannot select landing or takeoff. The evidence string says so when the state remains `runway_movement`. Potential states are candidates. They are not confirmed operational events. If entry, exit, or acceleration is missing, the engine stays on `runway_movement` or `unknown`.

## Stands and zones

`StandBook.update` takes the tracks whose geometry currently meets the stand, the timestamp, and a visibility flag.

- Not visible: state `unknown`. The previous occupant ids are kept. Vacancy is not inferred.
- One or more tracks while visible: `occupied`, or `conflict` when more than one track meets the stand. The first frame of that occupancy is an arrival candidate. Duration is `timestamp - since`.
- Visible and empty after an occupancy, before `vacant_after` steps: `unknown`.
- Visible and empty for `vacant_after` steps: `vacant`, and that transition is a departure candidate.

An empty detection list on a frame that is not a reliable view does not mark the stand vacant.

`EventEngine.observe_presence` records `zone_entry` at the first timestamp a track is inside a named zone and `zone_exit` when it leaves, with the dwell equal to the timestamp difference. A zone listed in `restricted_zones` also records `unexpected_zone_entry`.

## Events

Each `ResearchEvent` has a type, object ids, start and end timestamps, an evidence tuple, an uncertainty in `[0, 1]`, the rule text that fired, a coordinate system, and `certified_alert=False`. The type list is `unusual_stopping`, `unexpected_zone_entry`, `zone_entry`, `zone_exit`, `prolonged_occupancy`, `unexpected_direction`, `potential_trajectory_intersection`, `track_disappearance`, and `abnormal_movement`.

Thresholds live on `EventRules`: stop speed, prior speed, occupancy limit, restricted zone names, an optional expected image axis, and a miss count. Changing a rule changes the candidate. The engine does not raise a certainty it was not given, and it does not send a command to any operational system.

## Inspection contract

`GET /api/research/v1/readiness` and `GET /api/research/v1/fixture` return schema `airportvisionnet-research-v1`. The fixture kind is `synthetic-fixture`. Its disclaimer says it is not an airport analysis and not a model prediction. Readiness reports detector trained, segmentation trained, validated inference, production connected, and training authorized, all false.

The overview workspace renders `ResearchInspection`. The card shows that disclaimer, the schema, and the fixture occupancy. If the research route is unreachable it keeps the same local fixture and says so. Production `/api/pipeline/contract` is unchanged.

## Known risks

Image-plane speed is not a ground speed. A homography, when one exists, is the caller's input and is not estimated here. Hysteresis can delay a real transition by the configured number of steps. Conflict means two tracks meet the polygon; it does not decide which track is the aircraft. Event uncertainty values are rule defaults, not calibrated probabilities.
