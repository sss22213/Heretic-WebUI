"""Read the trials of a Heretic study straight from its Optuna journal file.

Heretic keeps a study as an Optuna journal: one JSON operation per line. The
WebUI process has no Optuna (Heretic's dependencies live in the slots), and
all it needs are the finished trials with the parameters the sampler chose,
so the few operations that describe them are replayed here.
"""

import json
from pathlib import Path

# Operation codes of optuna.storages.journal (JournalOperation).
CREATE_STUDY = 0
CREATE_TRIAL = 4
SET_TRIAL_PARAM = 5
SET_TRIAL_STATE_VALUES = 6
# optuna.trial.TrialState.COMPLETE and optuna.study.StudyDirection.MAXIMIZE.
COMPLETE = 1
MAXIMIZE = 2


def decode_parameter(internal: float, distribution: str) -> float | str | None:
    """The value a trial was given, from Optuna's internal number for it."""
    try:
        description = json.loads(distribution)
        if description["name"] == "CategoricalDistribution":
            choice = description["attributes"]["choices"][int(internal)]
            # Booleans and None are possible choices in general, but nothing a
            # parameter set handed to another study could name.
            return choice if isinstance(choice, (str, int, float)) and not isinstance(choice, bool) else None
        return float(internal)
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def read_trials(path: Path) -> tuple[list[int], list[dict]]:
    """The study's objective directions and its trials in the order they were created.

    Each trial is `{"number", "state", "values", "params"}`. A line that does
    not parse is skipped: the journal of a running study can end in one that
    is still being written.
    """
    directions: list[int] = []
    trials: list[dict] = []
    with path.open(encoding="utf-8") as journal:
        for line in journal:
            try:
                operation = json.loads(line)
            except ValueError:
                continue
            if not isinstance(operation, dict):
                continue
            code = operation.get("op_code")
            if code == CREATE_STUDY:
                directions = list(operation.get("directions") or [])
            elif code == CREATE_TRIAL:
                # Trial ids count the trials created in the file, and a Heretic
                # journal holds a single study.
                trials.append(
                    {
                        "number": len(trials),
                        "state": operation.get("state"),
                        "values": operation.get("values"),
                        "params": {},
                    }
                )
            elif code in (SET_TRIAL_PARAM, SET_TRIAL_STATE_VALUES):
                trial_id = operation.get("trial_id")
                if not isinstance(trial_id, int) or not 0 <= trial_id < len(trials):
                    continue
                trial = trials[trial_id]
                if code == SET_TRIAL_STATE_VALUES:
                    trial["state"] = operation.get("state")
                    trial["values"] = operation.get("values")
                    continue
                value = decode_parameter(
                    operation.get("param_value_internal"), operation.get("distribution") or ""
                )
                name = operation.get("param_name")
                if value is not None and isinstance(name, str):
                    trial["params"][name] = value
    return directions, trials


def pareto_front(directions: list[int], trials: list[dict]) -> list[dict]:
    """The finished trials no other finished trial beats on every objective.

    Ordered by the first objective, best first, which for the configs this
    WebUI renders is the refusal count. Trials with the same scores as an
    earlier one are left out.
    """
    scored = []
    for trial in trials:
        values = trial["values"]
        if trial["state"] != COMPLETE or not isinstance(values, list):
            continue
        if len(values) != len(directions) or not values:
            continue
        # Everything as "lower is better".
        scored.append(
            (
                tuple(-value if direction == MAXIMIZE else value for value, direction in zip(values, directions)),
                trial,
            )
        )
    front = []
    seen: set[tuple] = set()
    for scores, trial in scored:
        if scores in seen:
            continue
        dominated = any(
            other != scores and all(a <= b for a, b in zip(other, scores)) for other, _ in scored
        )
        if not dominated:
            seen.add(scores)
            front.append((scores, trial))
    front.sort(key=lambda entry: entry[0])
    return [trial for _, trial in front]


def seed_trials(path: Path, limit: int) -> list[dict[str, float | str]]:
    """The parameter sets of a study's best trials, for another study to start with."""
    directions, trials = read_trials(path)
    return [dict(trial["params"]) for trial in pareto_front(directions, trials)[:limit] if trial["params"]]
