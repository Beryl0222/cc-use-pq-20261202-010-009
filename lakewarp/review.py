"""按站点留出的两套标定规程成对复核。

调用者给出样带归属的站点、独立核对人工锚点、两套建标定规则和抽样规程。
每一轮按站点留出：整站（含该站全部航次与样带）进入独立核对，其余整站进入
该轮训练。两种规则共用同一训练重数和同一批独立观测；同一站的重复抽样参与
标定数值累计，但在支持计数上只算一份。

结果按任务记录在状态文件中。预算不足时本轮可以停在半途，续算时协议指纹
（含预先确定的抽样）必须一致；一轮只有两套规则的全部任务都到齐才算完整配
对，否则只报告进度，不进入成对统计。
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from math import fsum
from pathlib import Path

import numpy as np

from .alignment import Alignment, align
from .artifacts import checksum, encode, exact_keys, file_json, write_json
from .calibration import Calibration, fit
from .contracts import (
    InvalidInput, Settings, Transect, WorkspaceLimit, integer, name, real, require,
)
from .corridor import corridor
from .fieldcheck import Reference, evaluate
from .workspace import choose

TASK_LIMIT = 4096
ROUND_LIMIT = 64


@dataclass(frozen=True, slots=True)
class Recipe:
    """一套建标定规则：最少站点样本、尺度下限与先验权重。"""

    label: str
    min_samples: int = 5
    floor: float = 0.05
    priors: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", name(self.label, "标定规则编号"))
        object.__setattr__(self, "min_samples", integer(self.min_samples, "最少样本", 2, 1_000_000))
        object.__setattr__(self, "floor", real(self.floor, "尺度下限", 1e-6, 1e6))
        source = self.priors
        require(not isinstance(source, str) and isinstance(source, tuple), "先验权重须为名称与数值对")
        pairs = []
        for entry in source:
            require(isinstance(entry, tuple) and len(entry) == 2, "先验权重须为名称与数值对")
            pairs.append((name(entry[0], "先验波段"), real(entry[1], "先验权重", 0, 1e7)))
        require(len({channel for channel, _ in pairs}) == len(pairs), "先验波段重复")
        object.__setattr__(self, "priors", tuple(pairs))

    @classmethod
    def from_json(cls, raw: object) -> Recipe:
        data = exact_keys(raw, {"label"}, {"min_samples", "floor", "priors"})
        source = data.get("priors", {})
        require(isinstance(source, dict), "先验权重须为对象")
        return cls(data["label"], data.get("min_samples", 5), data.get("floor", 0.05),
                   tuple(sorted((str(key), value) for key, value in source.items())))

    def to_json(self) -> dict:
        return {"label": self.label, "min_samples": self.min_samples, "floor": self.floor,
                "priors": {key: value for key, value in self.priors}}

    def fit(self, scans: tuple[Transect, ...], groups: tuple[str, ...],
            channels: tuple[str, ...]) -> Calibration:
        return fit(scans, channels, min_samples=self.min_samples, floor=self.floor,
                   priors=dict(self.priors), stations=groups)


@dataclass(frozen=True, slots=True)
class Observation:
    scan: Transect
    shift: float = 0.0
    reference: Reference | None = None

    def __post_init__(self) -> None:
        require(isinstance(self.scan, Transect), "独立观测须为已校验样带")
        object.__setattr__(self, "shift", real(self.shift, "观测位移", -2e8, 2e8))
        require(self.reference is None or isinstance(self.reference, Reference), "人工锚点须为判读引用")

    def to_json(self) -> dict:
        return {"scan": self.scan.to_json(), "shift": self.shift}


@dataclass(frozen=True, slots=True)
class SampleRound:
    index: int
    heldout: tuple[str, ...]

    def to_json(self) -> dict:
        return {"index": self.index, "heldout": list(self.heldout)}


def _derived_rounds(sites: tuple[str, ...], rounds: int, holdout: int, seed: int) -> tuple[SampleRound, ...]:
    if len(sites) <= holdout:
        raise InvalidInput("留出站点后须至少保留一个训练站点")
    plan = []
    for index in range(1, rounds + 1):
        ranked = sorted(sites, key=lambda site: hashlib.sha256(
            f"{seed}|{index}|{site}".encode()).digest())
        plan.append(SampleRound(index, tuple(sorted(ranked[:holdout]))))
    return tuple(plan)


def _sampling(raw: object, sites: tuple[str, ...]) -> tuple[SampleRound, ...]:
    require(isinstance(raw, dict), "抽样规程须为对象")
    if "heldout" in raw:
        data = exact_keys(raw, {"heldout"})
        source = data["heldout"]
        require(isinstance(source, list) and 1 <= len(source) <= ROUND_LIMIT, "轮数不合法")
        plan = []
        for index, held in enumerate(source, 1):
            require(isinstance(held, list) and bool(held), "每轮须至少留出一个站点")
            require(all(isinstance(site, str) for site in held), "留出站点须为名称列表")
            names = tuple(sorted(name(site, "留出站点") for site in held))
            require(len(set(names)) == len(names), "同一轮留出站点重复")
            require(set(names).issubset(sites), "留出站点未登记")
            require(len(sites) - len(names) >= 1, "留出站点后没有训练站点")
            plan.append(SampleRound(index, names))
        return tuple(plan)
    data = exact_keys(raw, {"rounds", "holdout", "seed"})
    rounds = integer(data["rounds"], "轮数", 1, ROUND_LIMIT)
    holdout = integer(data["holdout"], "留出数", 1, len(sites) - 1)
    seed = integer(data["seed"], "抽样种子", 0, 2**32 - 1)
    return _derived_rounds(sites, rounds, holdout, seed)


def _role_rounds(protocol: Protocol) -> list[dict]:
    """按站点与样带记录每轮证据归属；训练与独立两栏只在该轮各自出现。"""
    rows = []
    for plan in protocol.rounds:
        training = protocol.training_indices(plan.index)
        independent = protocol.independent_indices(plan.index)
        roles = dict(zip(training, ("training",) * len(training)))
        roles.update(zip(independent, ("independent",) * len(independent)))
        for index, entry in enumerate(protocol.observations):
            rows.append({"station": entry.scan.station,
                         "site": protocol.station_of[entry.scan.station],
                         "round": plan.index, "role": roles[index]})
    return rows


@dataclass(frozen=True, slots=True)
class Protocol:
    anchor: Transect
    observations: tuple[Observation, ...]
    membership: tuple[tuple[str, str], ...]
    sites: tuple[str, ...]
    recipes: tuple[Recipe, Recipe]
    rounds: tuple[SampleRound, ...]
    settings: Settings = Settings()
    central: float = 0.9

    def __post_init__(self) -> None:
        require(isinstance(self.anchor, Transect), "前期样带须为已校验观测")
        require(1 <= len(self.observations) <= 512, "独立观测数量不合法")
        stations = tuple(entry.scan.station for entry in self.observations)
        require(len(set(stations)) == len(stations), "独立观测编号重复")
        mapping = dict(self.membership)
        require(set(mapping) == set(stations), "站点归属须覆盖全部独立观测且不含多余编号")
        site_names = tuple(sorted(set(mapping.values())))
        require(len(site_names) >= 2, "成对复核至少需要两个站点")
        require(tuple(self.sites) == site_names, "站点清单与归属不一致")
        require(len(self.recipes) == 2 and len({recipe.label for recipe in self.recipes}) == 2,
                "须提供两套编号不同的标定规则")
        require(1 <= len(self.rounds) <= ROUND_LIMIT, "抽样轮数不合法")
        for index, plan in enumerate(self.rounds, 1):
            require(plan.index == index, "抽样轮次编号不连续")
            require(set(plan.heldout).issubset(site_names) and bool(plan.heldout), "留出站点不合法")
            require(len(site_names) - len(plan.heldout) >= 1, "留出站点后没有训练站点")
        require(isinstance(self.settings, Settings), "对齐规程不合法")
        object.__setattr__(self, "central", real(self.central, "中心区间质量", 1e-9, 1))
        for entry in self.observations:
            require(entry.reference is not None, "每条独立观测都须提供人工锚点")
            require((entry.reference.left, entry.reference.right)
                    == (self.anchor.station, entry.scan.station), "人工锚点与观测对不同")
        order = tuple(dict.fromkeys((*self.anchor.channels,
                                     *(channel for entry in self.observations
                                       for channel in entry.scan.channels))))
        require(len(order) <= 32, "共同波段过多")
        for recipe in self.recipes:
            require(set(dict(recipe.priors)).issubset(order), "先验权重指定了未登记波段")
        object.__setattr__(self, "channels", order)

    channels: tuple[str, ...] = ()

    @property
    def station_of(self) -> dict[str, str]:
        return dict(self.membership)

    @property
    def round_sites(self) -> dict[int, tuple[str, ...]]:
        return {plan.index: plan.heldout for plan in self.rounds}

    def training_indices(self, index: int) -> tuple[int, ...]:
        held = self.round_sites[index]
        return tuple(i for i, entry in enumerate(self.observations)
                     if self.station_of[entry.scan.station] not in held)

    def independent_indices(self, index: int) -> tuple[int, ...]:
        held = self.round_sites[index]
        return tuple(i for i, entry in enumerate(self.observations)
                     if self.station_of[entry.scan.station] in held)

    @classmethod
    def from_json(cls, raw: object) -> Protocol:
        data = exact_keys(raw, {"anchor", "observations", "membership", "references",
                                "recipes", "sampling"}, {"settings", "central"})
        anchor = Transect.from_json(data["anchor"])
        source = data["observations"]
        require(isinstance(source, list) and 1 <= len(source) <= 512, "独立观测列表不合法")
        rows = [exact_keys(row, {"scan"}, {"shift"}) for row in source]
        scans = tuple(Transect.from_json(row["scan"]) for row in rows)
        require(len({scan.station for scan in scans}) == len(scans), "独立观测编号重复")
        membership = data["membership"]
        require(isinstance(membership, dict), "站点归属须为对象")
        groups = {name(key, "观测编号"): name(value, "站点归属") for key, value in membership.items()}
        require(set(groups) == {scan.station for scan in scans}, "站点归属与独立观测不符")
        references = data["references"]
        require(isinstance(references, list) and len(references) == len(scans), "人工锚点数量不符")
        by_right: dict[str, Reference] = {}
        for item in references:
            mark = Reference.from_json(item)
            require(mark.left == anchor.station, "人工锚点的前期观测不符")
            require(mark.right not in by_right, "同一后期观测的人工锚点重复")
            by_right[mark.right] = mark
        require(set(by_right) == set(groups), "人工锚点未覆盖全部独立观测")
        recipes = data["recipes"]
        require(isinstance(recipes, list) and len(recipes) == 2, "须提供两套标定规则")
        built = tuple(Recipe.from_json(item) for item in recipes)
        observations = tuple(Observation(scan, row.get("shift", 0), by_right[scan.station])
                             for scan, row in zip(scans, rows, strict=True))
        sites = tuple(sorted(set(groups.values())))
        rounds = _sampling(data["sampling"], sites)
        return cls(anchor, observations, tuple(sorted(groups.items())), sites, built, rounds,
                   Settings.from_json(data.get("settings", {})), data.get("central", 0.9))

    def document(self) -> dict:
        return {
            "anchor": self.anchor.to_json(),
            "observations": [entry.to_json() for entry in self.observations],
            "membership": {key: value for key, value in self.membership},
            "references": [entry.reference.to_json() for entry in self.observations],
            "recipes": [recipe.to_json() for recipe in self.recipes],
            "sampling": {"heldout": [list(plan.heldout) for plan in self.rounds]},
            "settings": asdict(self.settings),
            "central": self.central,
        }

    def fingerprint(self) -> str:
        return checksum(encode(self.document()))


@dataclass(frozen=True, slots=True)
class Task:
    key: str
    round: int
    kind: str
    recipe: int
    observation: int

    def estimate(self, protocol: Protocol) -> int:
        if self.kind == "fit":
            channels = len(protocol.channels)
            total = 16 * protocol.anchor.features.nbytes + 1024
            for index in protocol.training_indices(self.round):
                # 与 FitContext 预留的训练输入及迭代缓冲区同级。
                total += protocol.observations[index].scan.count * channels * 9
            return total
        entry = protocol.observations[self.observation]
        band = corridor(protocol.anchor, entry.scan, replace(protocol.settings, shift=entry.shift))
        if not band.contains_endpoints() or bool(np.any(band.starts == band.ends)):
            return 8 * (3 * band.left_count + 1)
        return choose(band, protocol.settings, len(protocol.channels),
                      len(protocol.anchor.channels), len(entry.scan.channels)).peak_bytes


def plan_review(protocol: Protocol) -> tuple[Task, ...]:
    tasks = []
    for plan in protocol.rounds:
        independent = protocol.independent_indices(plan.index)
        for recipe_index in range(2):
            tasks.append(Task(f"{plan.index}|fit|{recipe_index}", plan.index, "fit", recipe_index, -1))
        for recipe_index in range(2):
            for index in independent:
                tasks.append(Task(f"{plan.index}|align|{recipe_index}|{index}", plan.index,
                                  "align", recipe_index, index))
    require(len(tasks) <= TASK_LIMIT, "复核任务超出上限")
    return tuple(tasks)


def _execute(protocol: Protocol, task: Task, records: dict[str, dict]) -> dict:
    label = protocol.recipes[task.recipe].label
    if task.kind == "fit":
        training = protocol.training_indices(task.round)
        scans = tuple(protocol.observations[index].scan for index in training)
        groups = tuple(protocol.station_of[scan.station] for scan in scans)
        try:
            calibration = protocol.recipes[task.recipe].fit(scans, groups, protocol.channels)
        except InvalidInput as exc:
            # 本套规则在该训练集上不能建立标定：保留原因，另一套照常给出结果。
            return {"kind": "fit", "round": task.round, "recipe": label, "failed": str(exc),
                    "training": [scan.station for scan in scans]}
        return {"kind": "fit", "round": task.round, "recipe": label,
                "training": [scan.station for scan in scans], "calibration": calibration.to_json()}
    fitted = records[f"{task.round}|fit|{task.recipe}"]
    entry = protocol.observations[task.observation]
    base = {"kind": "align", "round": task.round, "recipe": label,
            "observation": entry.scan.station, "station": protocol.station_of[entry.scan.station]}
    if "calibration" not in fitted:
        return {**base, "status": "no-calibration", "reason": fitted.get("failed"),
                "energy": None, "evaluation": None}
    calibration = Calibration.from_json(fitted["calibration"])
    try:
        answer = align(protocol.anchor, entry.scan, calibration,
                       replace(protocol.settings, shift=entry.shift))
    except WorkspaceLimit as exc:
        return {**base, "status": "workspace", "reason": str(exc), "energy": None,
                "evaluation": None}
    require(entry.reference is not None, "缺少人工锚点")
    scored = evaluate(entry.reference, protocol.anchor, entry.scan, answer, central=protocol.central)
    return {**base, "status": answer.status, "reason": answer.reason, "energy": answer.energy,
            "evaluation": scored}


def _state_path(directory: Path) -> Path:
    return directory / "review-state.json"


def _result_path(directory: Path) -> Path:
    return directory / "review-result.json"


def _read_state(path: Path, protocol: Protocol) -> dict[str, dict]:
    if not path.exists():
        return {}
    wrapper = exact_keys(file_json(path), {"record", "digest"})
    record = exact_keys(wrapper["record"], {"schema", "protocol", "tasks"})
    require(wrapper["digest"] == checksum(encode(record)) and record["schema"] == 1, "复核状态指纹不符")
    require(record["protocol"] == protocol.fingerprint(),
            "复核协议、两套规则或预先确定的抽样与续算记录不同")
    require(isinstance(record["tasks"], dict), "复核任务记录格式不符")
    return dict(record["tasks"])


def _write_state(path: Path, protocol: Protocol, tasks: dict[str, dict]) -> None:
    record = {"schema": 1, "protocol": protocol.fingerprint(), "tasks": tasks}
    write_json(path, {"record": record, "digest": checksum(encode(record))})


def _progress(protocol: Protocol, tasks: dict[str, dict]) -> dict:
    rounds = []
    for plan in protocol.rounds:
        planned = [task for task in plan_review(protocol) if task.round == plan.index]
        missing = [task.key for task in planned if task.key not in tasks]
        fits = [recipe.label for recipe, index in zip(protocol.recipes, range(2), strict=True)
                if f"{plan.index}|fit|{index}" not in tasks]
        aligns = [f"{protocol.observations[task.observation].scan.station}/{recipe.label}"
                  for task in planned if task.kind == "align" and task.key not in tasks
                  for recipe in (protocol.recipes[task.recipe],)]
        rounds.append({
            "round": plan.index, "heldout": list(plan.heldout),
            "required": len(planned), "completed": len(planned) - len(missing),
            "missing_fits": fits, "missing_alignments": aligns,
            "paired_complete": not missing,
        })
    planned = sum(len([task for task in plan_review(protocol) if task.round == plan.index])
                  for plan in protocol.rounds)
    complete = all(row["paired_complete"] for row in rounds)
    return {"tasks_required": planned, "tasks_completed": len(tasks),
            "rounds": rounds, "complete": complete}


def run_review(protocol: Protocol, directory: Path, *, budget: int) -> dict:
    """在预算内推进若干任务；未完成时保留状态，完成时写出成对报告。"""
    limit = integer(budget, "复核预算", 1024, 2**40)
    require(isinstance(protocol, Protocol), "须提供已校验复核协议")
    directory.mkdir(parents=True, exist_ok=True)
    path = _state_path(directory)
    tasks = _read_state(path, protocol)
    planned = plan_review(protocol)
    require(set(tasks).issubset({task.key for task in planned}), "复核状态含协议外的任务")
    used = 0
    executed = 0
    for task in planned:
        if task.key in tasks:
            continue
        cost = task.estimate(protocol)
        if cost > limit - used:
            if executed == 0:
                raise WorkspaceLimit(
                    f"任务 {task.key} 至少需要 {cost} 字节，复核预算为 {limit}")
            break
        tasks[task.key] = _execute(protocol, task, tasks)
        used += cost
        executed += 1
        _write_state(path, protocol, tasks)
    progress = _progress(protocol, tasks)
    if not progress["complete"]:
        return {"complete": False, "protocol": protocol.fingerprint(),
                "progress": progress, "executed": executed, "budget": limit}
    report = pair_report(protocol, tasks)
    report.update({"executed": executed, "budget": limit})
    write_json(_result_path(directory), report)
    return report


def _delivered(evaluation: dict | None) -> int:
    return 0 if evaluation is None else sum(1 for row in evaluation["rows"]
                                            if row["probability"] is not None)


def _anchor_delta(first: dict, second: dict) -> float | None:
    require((first["index"], first["target"]) == (second["index"], second["target"]),
            "两组人工锚点口径不同")
    if first["probability"] is None or second["probability"] is None:
        return None
    return float(second["probability"] - first["probability"])


def _side(task: dict) -> dict:
    scored = task.get("evaluation")
    return {"status": task["status"], "reason": task.get("reason"),
            "delivered": 0 if scored is None else _delivered(scored),
            "coverage": 0.0 if scored is None else scored["coverage"],
            "conditional": None if scored is None else scored["score"],
            "unconditional": 0.0 if scored is None else scored["unconditional_score"]}


def _transect_pair(protocol: Protocol, task_first: dict, task_second: dict) -> dict:
    first, second = task_first.get("evaluation"), task_second.get("evaluation")
    rows = [{"index": a["index"], "before_status": a["status"], "after_status": b["status"],
             "delta_probability": _anchor_delta(a, b),
             "removed_from_corridor": a["inside_corridor"] and not b["inside_corridor"]}
            for a, b in zip(first["rows"], second["rows"], strict=True)] if first and second else []
    counts = {"both": 0, "first_only": 0, "second_only": 0, "neither": 0}
    deltas = []
    length = len(first["rows"]) if first else (len(second["rows"]) if second else 0)
    if first and second:
        for a, b in zip(first["rows"], second["rows"], strict=True):
            one, two = a["probability"] is not None, b["probability"] is not None
            if one and two:
                counts["both"] += 1
                deltas.append(float(b["probability"] - a["probability"]))
            elif one:
                counts["first_only"] += 1
            elif two:
                counts["second_only"] += 1
            else:
                counts["neither"] += 1
    else:
        present = first or second
        key = "first_only" if first else "second_only"
        counts[key] = sum(1 for row in present["rows"] if row["probability"] is not None)
        counts["neither"] = length - counts[key]
    shared = fsum(deltas) / len(deltas) if deltas else None
    first_score = 0.0 if first is None else first["unconditional_score"]
    second_score = 0.0 if second is None else second["unconditional_score"]
    return {
        "observation": task_first["observation"], "station": task_first["station"],
        "first": _side(task_first),
        "second": _side(task_second),
        "anchors": length, **counts,
        "shared_delta": shared,
        "delta_unconditional": second_score - first_score,
        "rows": rows,
    }


def _interval(values: list[float], seed: int, *, repeats: int = 2000) -> list[float] | None:
    if len(values) < 2:
        return None
    data = np.asarray(values, dtype=np.float64)
    generator = np.random.Generator(np.random.PCG64(seed))
    sample = data[generator.integers(0, len(data), size=(repeats, len(data)))].mean(axis=1)
    return [float(np.percentile(sample, 2.5)), float(np.percentile(sample, 97.5))]


def pair_report(protocol: Protocol, tasks: dict[str, dict]) -> dict:
    """只把两套规则都到齐的轮次当作完整配对并汇总。"""
    fingerprint = protocol.fingerprint()
    seed = int(fingerprint[:8], 16)
    rounds = []
    complete_indices = []
    for plan in protocol.rounds:
        planned = [task for task in plan_review(protocol) if task.round == plan.index]
        if all(task.key in tasks for task in planned):
            complete_indices.append(plan.index)
        independent = protocol.independent_indices(plan.index)
        transects = []
        for index in independent:
            first_key = f"{plan.index}|align|0|{index}"
            second_key = f"{plan.index}|align|1|{index}"
            paired = first_key in tasks and second_key in tasks
            row = {"observation": protocol.observations[index].scan.station,
                   "station": protocol.station_of[protocol.observations[index].scan.station],
                   "paired": paired}
            if paired:
                row.update(_transect_pair(protocol, tasks[first_key], tasks[second_key]))
            else:
                for side, key in (("first", first_key), ("second", second_key)):
                    row[side] = None if key not in tasks else _side(tasks[key])
            transects.append(row)
        training = protocol.training_indices(plan.index)
        sites = {}
        for index in training:
            station = protocol.observations[index].scan.station
            site = protocol.station_of[station]
            sites.setdefault(site, []).append(station)
        rounds.append({
            "round": plan.index, "heldout": list(plan.heldout), "paired_complete":
                plan.index in complete_indices,
            "training": {site: {"transects": rows, "weight_each": 1.0 / len(rows)}
                         for site, rows in sorted(sites.items())},
            "independent": [protocol.observations[index].scan.station for index in independent],
            "transects": transects,
        })

    complete_rounds = [row for row in rounds if row["paired_complete"]]
    per_station: dict[str, list[float]] = {}
    shared_station: dict[str, list[float]] = {}
    delivery = {"anchors": 0, "both": 0, "first_only": 0, "second_only": 0, "neither": 0,
                "first": 0, "second": 0, "transects": 0}
    for row in complete_rounds:
        for item in row["transects"]:
            if not item["paired"]:
                continue
            station = item["station"]
            per_station.setdefault(station, []).append(item["delta_unconditional"])
            if item["shared_delta"] is not None:
                shared_station.setdefault(station, []).append(item["shared_delta"])
            delivery["transects"] += 1
            for key in ("anchors", "both", "first_only", "second_only", "neither"):
                delivery[key] += item[key]
            delivery["first"] += item["first"]["delivered"]
            delivery["second"] += item["second"]["delivered"]

    overall_stations = [{"station": site, "transects": len(rows), "delta": fsum(rows) / len(rows)}
                        for site, rows in sorted(per_station.items())]
    comparable_stations = [{"station": site, "transects": len(rows), "delta": fsum(rows) / len(rows)}
                           for site, rows in sorted(shared_station.items())]
    overall = None if not overall_stations else {
        "stations": overall_stations,
        "delta": fsum(row["delta"] for row in overall_stations) / len(overall_stations),
        "interval": _interval([row["delta"] for row in overall_stations], seed),
        "delivery": {
            "transects": delivery["transects"],
            "anchors": delivery["anchors"],
            "both": delivery["both"], "first_only": delivery["first_only"],
            "second_only": delivery["second_only"], "neither": delivery["neither"],
            "first_share": delivery["first"] / delivery["anchors"] if delivery["anchors"] else None,
            "second_share": delivery["second"] / delivery["anchors"] if delivery["anchors"] else None,
        },
    }
    comparable = None if not comparable_stations else {
        "stations": comparable_stations,
        "delta": fsum(row["delta"] for row in comparable_stations) / len(comparable_stations),
        "interval": _interval([row["delta"] for row in comparable_stations], seed + 1),
        "anchors": delivery["both"],
    }
    gap = None if overall is None or comparable is None else overall["delta"] - comparable["delta"]
    evidence = {"transects": _role_rounds(protocol), "stations": []}
    rounds_by_station: dict[str, dict[str, list[int]]] = {}
    for row in evidence["transects"]:
        rounds_by_station.setdefault(row["station"], {"training": [], "independent": []})[
            row["role"]].append(row["round"])
    for station, roles in sorted(rounds_by_station.items()):
        evidence["stations"].append({"station": station, "site": protocol.station_of[station],
                                     "training_rounds": roles["training"],
                                     "independent_rounds": roles["independent"]})
    return {
        "complete": all(row["paired_complete"] for row in rounds),
        "protocol": fingerprint,
        "rounds": rounds,
        "overall": overall,
        "comparable": comparable,
        "noncomparable_effect": gap,
        "delivery": None if overall is None else overall["delivery"],
        "evidence": evidence,
        "recipes": [recipe.label for recipe in protocol.recipes],
    }
