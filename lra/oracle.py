"""Privileged scripted solver. It knows where everything is (reads the simulator) and acts
only through the same tools the agent gets. Used to check every task is solvable and to
give a lower bound on the number of steps."""


def _face(env, region):
    if env.direction != region:
        env.call("look", {"direction": region})


def _deliver(env, obj, container):
    if env.done:
        return
    if env.held != obj:
        cover = env.spec.hidden_under.get(obj)
        if cover and cover not in env.parked:
            _face(env, env.region(cover))
            env.call("lift", {"cover_id": cover})
        _face(env, env.region(obj))
        env.call("pick", {"object_id": obj})
    _face(env, env.region(container))
    env.call("place", {"container_id": container})


def solve(env):
    for obj, container in env.spec.goals:
        _deliver(env, obj, container)
    return env.metrics()
