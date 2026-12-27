import numpy as np

from .env import Walker


def evaluate(actor, episodes=10, seed=70000, stage=None, conditions=None):
    c = dict(actor.c, curriculum=False, randomize=False, stage=stage or actor.c["stage"])
    env = Walker(**c)
    results = []
    changes = dict(conditions or {})
    impulse = changes.pop("push", 0)
    surface = changes.pop("surface", None)
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i, options={"surface": surface})
        if changes:
            env.p.configure(**changes)
        reward = up = slip = flight = double = 0.0
        support = np.zeros(2)
        while True:
            if impulse and env.count == 100:
                env.disturb(impulse)
            obs, r, end, t, info = env.step(actor(obs))
            if info.get("invalid"):
                raise ArithmeticError("Сбой физики")
            reward += r
            up += info["up"]
            slip += env.slip
            flight += not any(env.contacts)
            double += all(env.contacts)
            support += env.contacts
            if end or t:
                break
        n = env.count
        duration = n * env.dt
        left, right = support / n
        success = t and (
            c["stage"] < 3
            or (
                env.distance >= (10 if c["stage"] == 4 else 3)
                and env.steps >= 6
                and min(left, right) > 0.2
                and flight / n < 0.2
                and slip / n < 0.35
                and env.error / n < 0.35
            )
        )
        results.append(
            dict(
                seed=seed + i,
                reward=reward,
                duration=duration,
                distance=float(env.distance),
                speed=float(env.distance / duration),
                error=float(env.error / n),
                fall=int(end),
                success=int(success),
                work=float(env.work),
                steps=env.steps,
                up=up / n,
                left=float(left),
                right=float(right),
                flight=flight / n,
                double=double / n,
                slip=slip / n,
            )
        )
    env.close()
    return results


def mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}


def passed(task, stage, stats):
    time, survival, error, distance, up = task["stages"][stage - 1][4:]
    return (
        stats["duration"] >= time
        and 1 - stats["fall"] >= survival
        and stats["error"] <= error
        and stats["distance"] >= distance
        and stats["up"] >= up
        and (stage < 3 or stats["success"] >= survival)
    )
