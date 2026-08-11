"""The metric catalogue — one vocabulary for the pipeline, the store and the UI.

Every number this product shows a user carries a provenance tag. A fund is
being asked to price an asset on these figures, so the difference between
*we measured this* and *we assumed this* has to survive all the way to the
screen.

    measured   read off the footage (or its ground truth) directly
    derived    computed from measured quantities by a stated formula
    modelled   an assumption with a parameter the user can change

`direction` says which way is good: +1 higher is better, -1 lower is better,
0 neither (a descriptor, e.g. mean pitch position).

`METRICS` is exported to the web app as `web/public/data/catalogue.json` so the
UI never invents a label, unit or definition of its own.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    family: str
    src: str                     # measured | derived | modelled
    direction: int               # +1 / -1 / 0
    definition: str
    cite: str = ""
    fmt: str = ".2f"
    p90: bool = False            # normalised per 90 minutes of observation
    min_n: int = 1               # samples required before the value is published


# Rates over discrete events need a denominator before they mean anything. A
# player who completed their only pass is not a 100% passer, and publishing that
# as a measured metric — which is what happened on the first run, where
# pass_completion's median denominator was ONE — puts a number in front of a
# buyer that the footage does not support. Below `min_n` the metric is emitted
# as null with its true `n`, and the UI says "not measurable from this footage".
MIN_N = {
    "pass_completion": 6,
    "pass_length": 4,
    "pass_attempts": 3,
    "turnovers": 3,
    "possession_time": 4,
    "touches": 4,
    "progressive": 4,
    "sprint_count": 2,
    "stride_freq": 16,
    "asymmetry": 12,
    # A ball flight is a rare event: three thirty-second clips contain a
    # couple of dozen of them between forty-seven players. These thresholds
    # are what stops a single measured kick being published as a player's
    # technique, and on this footage they withhold nearly all of them — which
    # is the correct answer, not a failure of the stage that measures them.
    "launch_speed": 4,
    "launch_elevation": 4,
    "aerial_share": 5,
    "launch_curve": 4,
    "release_sigma": 4,
}


def _m(*a, **k) -> Metric:
    return Metric(*a, **k)


# ---------------------------------------------------------------------------
# families

KINEMATIC = "kinematic"
SPATIAL = "spatial"
BIOMECH = "biomechanical"
BALL = "ball"
BALLISTIC = "ballistic"
PERCEPTION = "perception"

METRICS: list[Metric] = [
    # -- kinematic ---------------------------------------------------------
    _m("top_speed", "Top speed", "m/s", KINEMATIC, "measured", +1,
       "99th percentile of the smoothed pitch-space speed, guarding against "
       "tracking spikes above MAX_PLAUSIBLE_SPEED.",
       "Reche-Soto 2023", ".2f"),
    _m("mean_speed", "Mean speed", "m/s", KINEMATIC, "measured", +1,
       "Mean speed over every frame the player is tracked.", "", ".2f"),
    _m("distance", "Distance covered", "m", KINEMATIC, "derived", +1,
       "Path length in pitch meters, normalised to 90 minutes of play.",
       "", ".0f", True),
    _m("hsr_distance", "High-speed running", "m", KINEMATIC, "derived", +1,
       "Distance covered above 5.5 m/s, per 90.", "", ".0f", True),
    _m("sprint_count", "Sprints", "n", KINEMATIC, "derived", +1,
       "Excursions above 7.0 m/s lasting at least 0.4 s, per 90.",
       "Reche-Soto 2023", ".1f", True),
    _m("max_accel", "Peak acceleration", "m/s²", KINEMATIC, "measured", +1,
       "95th percentile of positive longitudinal acceleration.",
       "Harper 2019", ".2f"),
    _m("max_decel", "Peak deceleration", "m/s²", KINEMATIC, "measured", +1,
       "95th percentile of |negative| acceleration — the braking capacity that "
       "separates elite change-of-direction from the rest.", "Harper 2019", ".2f"),
    _m("accel_load", "Acceleration load", "a.u.", KINEMATIC, "derived", +1,
       "Time integral of |acceleration|, per 90 — a mechanical work proxy.",
       "", ".0f", True),
    _m("accel_events", "Accel/decel events", "n", KINEMATIC, "derived", +1,
       "Crossings of ±3.0 m/s², per 90.", "Harper 2019", ".1f", True),

    # -- spatial -----------------------------------------------------------
    _m("mean_third", "Mean position", "0–1", SPATIAL, "measured", 0,
       "Mean position along the attacking axis, 0 at own goal line, 1 at the "
       "opponent's. The basis of the inferred position group.", "", ".2f"),
    _m("lateral_range", "Lateral range", "m", SPATIAL, "measured", 0,
       "Interquartile span across the pitch width.", "", ".1f"),
    _m("longitudinal_range", "Longitudinal range", "m", SPATIAL, "measured", 0,
       "Interquartile span along the pitch length.", "", ".1f"),
    _m("space_owned", "Space owned", "m²", SPATIAL, "derived", +1,
       "Mean area of the player's Voronoi cell within the pitch — the ground "
       "they alone can reach first.", "Fonseca 2012", ".0f"),
    _m("pressure", "Opponent pressure", "m", SPATIAL, "measured", -1,
       "Mean distance to the nearest opponent. Lower means they habitually "
       "operate in tight space.", "", ".1f"),
    _m("team_coupling", "Team coupling", "r", SPATIAL, "derived", 0,
       "Correlation between the player's longitudinal motion and their team "
       "centroid — how tightly they move with the block.",
       "Duarte 2013", ".2f"),
    _m("closing_rate", "Closing rate", "m/s", SPATIAL, "derived", +1,
       "Mean absolute rate of change of the distance to the nearest opponent "
       "while that distance is under 10 m — the relative velocity of the duel. "
       "High means they engage and disengage quickly rather than drifting "
       "alongside their marker.", "", ".2f"),

    # -- ball --------------------------------------------------------------
    _m("touches", "Touches", "n", BALL, "measured", +1,
       "Frames the player is the closest to the ball within 2 m, grouped into "
       "contiguous possessions, per 90.", "", ".1f", True),
    _m("possession_time", "Time on ball", "s", BALL, "measured", 0,
       "Mean duration of a possession.", "", ".2f"),
    _m("pass_attempts", "Passes attempted", "n", BALL, "derived", +1,
       "Possessions ending with the ball travelling above 4 m/s to another "
       "player, per 90.", "", ".1f", True),
    _m("pass_completion", "Pass completion", "%", BALL, "derived", +1,
       "Share of pass attempts whose next possessor is a teammate.", "", ".1f"),
    _m("pass_length", "Mean pass length", "m", BALL, "measured", 0,
       "Mean ball travel distance on completed passes.", "", ".1f"),
    _m("progressive", "Progressive carry", "m", BALL, "derived", +1,
       "Metres of forward progress made while in possession, per 90.",
       "", ".0f", True),
    _m("turnovers", "Turnovers", "n", BALL, "derived", -1,
       "Possessions ending with an opponent taking the ball, per 90.",
       "", ".1f", True),

    # -- ballistic ---------------------------------------------------------
    # Everything here comes from stage06b, which lifts the ground homography to
    # a full camera and fits each ball flight in three dimensions. These are
    # the only metrics in the catalogue that describe what a player does to the
    # ball rather than what they do with their body, and they are what the
    # simulator's passing and shooting model is built on.
    _m("launch_speed", "Launch speed", "m/s", BALLISTIC, "measured", +1,
       "Speed of the ball at the instant it leaves the foot, from a ballistic "
       "arc fitted to the ball's pixels through a camera lifted off the pitch "
       "plane.", "", ".1f"),
    _m("launch_elevation", "Launch elevation", "°", BALLISTIC, "measured", 0,
       "Angle above the horizontal at release. The number that separates a "
       "player who plays along the floor from one who goes over the top.",
       "", ".1f"),
    _m("aerial_share", "Aerial share", "0–1", BALLISTIC, "derived", 0,
       "Share of this player's releases whose fitted arc rises more than "
       "0.45 m — the ball genuinely leaving the turf rather than skidding.",
       "", ".2f"),
    _m("launch_curve", "Curve", "m/s²", BALLISTIC, "measured", +1,
       "Lateral acceleration of the flight perpendicular to the launch "
       "direction: what sidespin does to the ball. Fitted against a penalty, "
       "so a straight ball is reported as straight.", "", ".2f"),
    _m("release_sigma", "Release dispersion", "rad", BALLISTIC, "derived", -1,
       "Sideways miss at arrival divided by the range struck over — the "
       "angular scatter of a release. Sideways only: a receiver can run along "
       "a pass and cannot run across one.", "", ".3f"),

    # -- biomechanical -----------------------------------------------------
    _m("stride_freq", "Stride frequency", "Hz", BIOMECH, "derived", +1,
       "Dominant frequency of the knee-angle signal while running above 4 m/s.",
       "", ".2f"),
    _m("knee_rom", "Knee range of motion", "°", BIOMECH, "measured", +1,
       "Interior knee angle span (5th–95th percentile) during running.",
       "", ".0f"),
    _m("hip_rom", "Hip range of motion", "°", BIOMECH, "measured", +1,
       "Interior hip angle span during running.", "", ".0f"),
    _m("peak_knee_omega", "Peak knee angular velocity", "°/s", BIOMECH,
       "derived", +1,
       "95th percentile of |dθ/dt| at the knee by central difference — the "
       "swing-leg speed that underwrites top-end running.", "", ".0f"),
    _m("peak_hip_omega", "Peak hip angular velocity", "°/s", BIOMECH,
       "derived", +1, "95th percentile of |dθ/dt| at the hip.", "", ".0f"),
    _m("trunk_lean", "Trunk lean", "°", BIOMECH, "measured", 0,
       "Mean deviation of the neck–hip axis from vertical while running.",
       "", ".1f"),
    _m("asymmetry", "Limb asymmetry", "%", BIOMECH, "derived", -1,
       "Mean |left − right| / (left + right) over knee and hip range of motion "
       "and peak angular velocity. A standing injury-risk and coachability "
       "signal.", "Bishop 2018", ".1f"),

    # -- perception --------------------------------------------------------
    _m("scan_rate", "Scan rate", "1/min", PERCEPTION, "derived", +1,
       "Head-yaw reversals per minute, from the nose-to-ear geometry — a proxy "
       "for visual exploration before receiving.", "Jordet 2020", ".1f"),
    _m("turn_sharpness", "Change of direction", "°/m", PERCEPTION, "derived", +1,
       "Heading change per metre travelled while above 4 m/s.", "", ".2f"),
]

# apply the MIN_N table declared above
METRICS = [Metric(**{**m.__dict__, "min_n": MIN_N.get(m.key, m.min_n)})
           for m in METRICS]
METRIC_BY_KEY = {m.key: m for m in METRICS}

# ---------------------------------------------------------------------------
# the composite indices the leaderboard and the asset book are built on.
# Weights sum to 1 within each pillar; pillars are combined in stage08.

PILLARS: dict[str, dict[str, float]] = {
    "athletic": {
        "top_speed": 0.30, "max_accel": 0.20, "max_decel": 0.20,
        "hsr_distance": 0.15, "sprint_count": 0.15,
    },
    "technical": {
        "pass_completion": 0.35, "progressive": 0.25, "touches": 0.15,
        "pass_length": 0.10, "turnovers": 0.15,
    },
    "spatial": {
        "space_owned": 0.30, "pressure": 0.20, "closing_rate": 0.20,
        "team_coupling": 0.12, "lateral_range": 0.08,
        "longitudinal_range": 0.10,
    },
    "mechanical": {
        "peak_knee_omega": 0.25, "knee_rom": 0.20, "hip_rom": 0.15,
        "stride_freq": 0.20, "asymmetry": 0.20,
    },
    "cognitive": {
        "scan_rate": 0.55, "turn_sharpness": 0.45,
    },
}

PILLAR_WEIGHTS = {
    "athletic": 0.28, "technical": 0.26, "spatial": 0.18,
    "mechanical": 0.16, "cognitive": 0.12,
}

# ---------------------------------------------------------------------------
# simulator parameters derived from the profile. Each entry says which metric
# it is read from and the mapping used, so the simulator scene can show a
# player exactly why their piece behaves the way it does.

# The four technique parameters below do not come from a single metric, so they
# are not in SIM_PARAMS — stage07 builds them by partial pooling and each one
# carries its own n and pooling weight onto the artifact. They are declared here
# so the catalogue, and therefore the UI, has one place to read what they mean.
SIM_TECHNIQUE = {
    "aim_sigma": {
        "unit": "rad", "src": "derived",
        "from": ["pass_completion", "pass_length", "release_sigma"],
        "label": "Aim dispersion",
        "definition": "Angular scatter of a release at nominal range. Solved "
                      "from the player's measured pass completion over their "
                      "measured pass length — the angle whose error ellipse "
                      "misses a receiver exactly as often as they do — and "
                      "cross-checked against the release dispersion stage06b "
                      "fitted directly off the footage.",
    },
    "loft_share": {
        "unit": "0–1", "src": "derived",
        "from": ["aerial_share"],
        "label": "Loft propensity",
        "definition": "How often this player takes the ball off the ground, "
                      "shrunk toward the measured population share by how few "
                      "of their own flights were observed.",
    },
    "curve": {
        "unit": "m/s²", "src": "derived",
        "from": ["launch_curve"],
        "label": "Curve",
        "definition": "Lateral acceleration this player puts on a ball, same "
                      "pooling.",
    },
    "receive": {
        "unit": "0–1", "src": "derived",
        "from": ["possession_time", "pressure"],
        "label": "First touch",
        "definition": "Probability of controlling a ball arriving at a "
                      "nominal 8 m/s along the ground with nobody within 6 m. "
                      "The simulator degrades it with arrival speed, arrival "
                      "height and pressure.",
    },
}

SIM_PARAMS = {
    "v_max":        ("top_speed", "m/s", "measured"),
    "a_max":        ("max_accel", "m/s²", "measured"),
    "d_max":        ("max_decel", "m/s²", "measured"),
    "endurance":    ("accel_load", "0–1", "derived"),
    "pass_acc":     ("pass_completion", "0–1", "measured"),
    "pass_range":   ("pass_length", "m", "measured"),
    "control":      ("possession_time", "0–1", "derived"),
    "vision":       ("scan_rate", "0–1", "derived"),
    "agility":      ("turn_sharpness", "0–1", "derived"),
    "press_resist": ("pressure", "0–1", "derived"),
}


def catalogue() -> dict:
    return {
        "metrics": [asdict(m) for m in METRICS],
        "pillars": PILLARS,
        "pillar_weights": PILLAR_WEIGHTS,
        "sim_params": {k: {"from": v[0], "unit": v[1], "src": v[2]}
                       for k, v in SIM_PARAMS.items()},
        "sim_technique": SIM_TECHNIQUE,
        "provenance": {
            "measured": "Read off the footage, or its ground truth, directly.",
            "derived": "Computed from measured quantities by the stated formula.",
            "modelled": "An assumption. Every one of these is editable.",
        },
    }


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from config import WEB_DATA
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    out = WEB_DATA / "catalogue.json"
    out.write_text(json.dumps(catalogue(), indent=1))
    print(f"{len(METRICS)} metrics -> {out}")
