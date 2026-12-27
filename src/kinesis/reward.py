from math import exp


def weights(task: dict, mode: str) -> dict:
    names = ["alive", "velocity", "progress", "upright", "fall"]
    if mode in ("energy", "slip"):
        names += ["energy"]
    if mode == "slip":
        names += ["slip"]
    return {k: v for k, v in task["weights"].items() if mode == "full" or k in names}


def compose(
    w,
    dt,
    *,
    speed,
    target,
    up,
    height,
    heading,
    transfer,
    asymmetry,
    power,
    rate,
    slip,
    impact,
    limit,
    lateral,
    flight,
    knee,
    fall,
):
    terms = dict(
        alive=1.0,
        velocity=exp(-(((speed - target) / 0.55) ** 2)),
        progress=min(speed, target) if target > 0 else 0.0,
        upright=up,
        height=exp(-(((height - 0.91) / 0.14) ** 2)),
        heading=heading,
        gait=transfer if target > 0.2 else 0.0,
        asymmetry=asymmetry,
        energy=power,
        action_rate=rate,
        slip=slip,
        impact=max(0.0, impact - 2) ** 2,
        joint_limit=limit,
        lateral=abs(lateral),
        flight=float(flight),
        knee=float(knee),
        fall=float(fall) / dt,
    )
    return {k: float(dt * v * terms[k]) for k, v in w.items()}
