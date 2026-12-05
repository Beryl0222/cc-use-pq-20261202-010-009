import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from lakewarp.calibration import fit
from lakewarp.contracts import InvalidInput, Settings, Transect
from lakewarp.fieldcheck import Anchor, Reference
from lakewarp.review import (
    Observation, Recipe, Protocol, _execute, plan_review, run_review, _sampling, pair_report,
)
from lakewarp.synthetic import _observed, review_document
from lakewarp.artifacts import file_json


def scan(label, metres, features):
    data = np.asarray(features, dtype=float)
    return Transect(label, ("红", "近红外"), np.asarray(metres, dtype=float), data,
                    np.ones(data.shape, dtype=bool))


def protocol_document(count=22, sites=6):
    return review_document(count=count, sites=sites)


class CalibrationSupportTest(unittest.TestCase):
    def test_repeated_walks_affect_moments_but_count_once(self):
        first = scan("走测甲", [0, 1], [[0, 0], [0, 0]])
        second = scan("走测乙", [0, 1], [[4, 4], [4, 4]])
        third = scan("另一站", [0, 1], [[8, 8], [8, 8]])
        model = fit((first, second, third), ("红", "近红外"),
                    min_samples=2, stations=("甲站", "甲站", "乙站"))
        # 两站的支持达到门槛，重复走测只算一份。
        self.assertEqual(model.samples.tolist(), [2, 2])
        self.assertEqual(model.weight.tolist(), [0.5, 0.5])
        # 累计仍覆盖全部数值，中心是 4，而不是站点均值 6。
        self.assertEqual(model.center.tolist(), [4, 4])
        with self.assertRaises(InvalidInput):
            fit((first, second, third), ("红",), min_samples=3,
                stations=("甲站", "甲站", "乙站"))

    def test_without_membership_each_transect_is_independent(self):
        first = scan("走测甲", [0, 1], [[0, 1], [2, 3]])
        second = scan("走测乙", [0, 1], [[4, 5], [6, 7]])
        model = fit((first, second), ("红", "近红外"), min_samples=2)
        self.assertEqual(model.samples.tolist(), [4, 4])
        self.assertAlmostEqual(model.center[0], 3)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.raw = protocol_document()
        self.protocol = Protocol.from_json(self.raw)

    def test_fingerprint_round_trip_and_explicit_sampling(self):
        self.assertEqual(self.protocol.fingerprint(),
                         Protocol.from_json(self.protocol.document()).fingerprint())
        self.assertEqual(len(self.protocol.rounds), 6)
        self.assertEqual([plan.index for plan in self.protocol.rounds], [1, 2, 3, 4, 5, 6])
        for plan in self.protocol.rounds:
            membership = {entry.scan.station: site for site, entry in
                          zip([], [])}  # 占位，下表逐项核对
            training = set(self.protocol.training_indices(plan.index))
            independent = set(self.protocol.independent_indices(plan.index))
            self.assertTrue(training.isdisjoint(independent))
            self.assertEqual(len(training) + len(independent), len(self.protocol.observations))
            sites = {self.protocol.station_of[self.protocol.observations[i].scan.station]
                     for i in training}
            self.assertTrue(set(plan.heldout).isdisjoint(sites))
            held_sites = {self.protocol.station_of[self.protocol.observations[i].scan.station]
                          for i in independent}
            self.assertEqual(held_sites, set(plan.heldout))

    def test_rejects_site_leaking_into_both_sides(self):
        raw = protocol_document()
        raw["sampling"] = {"heldout": [["站点1"], ["站点2"]]}
        protocol = Protocol.from_json(raw)
        self.assertEqual(protocol.round_sites, {1: ("站点1",), 2: ("站点2",)})
        with self.assertRaises(InvalidInput):
            _sampling({"heldout": [["未登记"]]},
                      tuple(sorted({v for _, v in protocol.membership})))
        bad = dict(raw)
        bad["sampling"] = {"heldout": [["未登记站点"]]}
        with self.assertRaises(InvalidInput):
            Protocol.from_json(bad)
        incomplete = dict(raw)
        incomplete["membership"] = dict(list(raw["membership"].items())[1:])
        with self.assertRaises(InvalidInput):
            Protocol.from_json(incomplete)
        # 同一站点只要有任一样带被留出，整站全部航次都在独立侧。
        leaked = dict(raw)
        leaked["sampling"] = {"heldout": [["站点1"]]}
        protocol = Protocol.from_json(leaked)
        site = protocol.station_of[next(iter(raw["membership"]))]
        self.assertEqual(site, "站点1")
        first = protocol.independent_indices(1)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(protocol.station_of[protocol.observations[i].scan.station] == "站点1"
                            for i in first))

    def test_same_site_walks_share_one_fold(self):
        raw = protocol_document()
        protocol = Protocol.from_json(raw)
        for plan in protocol.rounds:
            independent = protocol.independent_indices(plan.index)
            held = {protocol.station_of[protocol.observations[i].scan.station]
                    for i in independent}
            for site in held:
                for index, entry in enumerate(protocol.observations):
                    if protocol.station_of[entry.scan.station] == site:
                        self.assertIn(index, independent)


class ReviewRunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.protocol = Protocol.from_json(protocol_document())

    def test_budget_splits_work_and_requires_both_recipes_before_paired(self):
        tasks = plan_review(self.protocol)
        first = tasks[0]
        with self.assertRaises(Exception):
            run_review(self.protocol, self.path, budget=1024)
        fits = [task for task in tasks if task.kind == "fit"]
        one_fit = first.estimate(self.protocol)
        self.assertGreater(one_fit, 1024)
        # 先只让一套规则完成第一轮建标定。
        only_first = run_review(self.protocol, self.path, budget=one_fit + 8)
        state = file_json(self.path / "review-state.json")
        done = state["record"]["tasks"]
        self.assertEqual(len(done), 1)
        self.assertIn("1|fit|0", done)
        self.assertNotIn("1|fit|1", done)
        self.assertFalse(only_first["complete"])
        self.assertFalse((self.path / "review-result.json").exists() if only_first["executed"] else True)

    def test_resume_matches_one_shot_and_rejects_changed_protocol(self):
        tasks = plan_review(self.protocol)
        step = tasks[0].estimate(self.protocol) + tasks[1].estimate(self.protocol)
        staged = None
        for _ in range(len(tasks) + 1):
            staged = run_review(self.protocol, self.path, budget=step)
            if staged["complete"]:
                break
        self.assertTrue(staged["complete"])
        other = Path(tempfile.mkdtemp())
        one = run_review(self.protocol, other, budget=10_000_000)
        self.assertTrue(one["complete"])
        self.assertEqual(one["overall"]["delta"], staged["overall"]["delta"])
        self.assertEqual([row["paired_complete"] for row in one["rounds"]],
                         [row["paired_complete"] for row in staged["rounds"]])
        changed = self.protocol.document()
        changed["sampling"] = {"heldout": [["站点1"], ["站点2"]]}
        altered = Protocol.from_json(changed)
        with self.assertRaises(InvalidInput):
            run_review(altered, self.path, budget=step)

    def test_resume_keeps_two_recipes_and_sampling_identical(self):
        tasks = plan_review(self.protocol)
        enough = sum(task.estimate(self.protocol) for task in tasks)
        first = run_review(self.protocol, self.path, budget=enough // 3)
        self.assertFalse(first["complete"])
        state = file_json(self.path / "review-state.json")
        fits = [key for key in state["record"]["tasks"] if "|fit|" in key]
        self.assertTrue(all(value["recipe"] in ("宽支持", "紧支持")
                            for key, value in state["record"]["tasks"].items()
                            if key in fits))
        final = run_review(self.protocol, self.path, budget=enough)
        self.assertTrue(final["complete"])
        self.assertEqual(final["protocol"], self.protocol.fingerprint())
        self.assertEqual(len(final["rounds"]), 6)

    def test_report_separates_shared_deltas_from_missing_support(self):
        output = run_review(self.protocol, self.path, budget=10_000_000)
        self.assertTrue(output["complete"])
        delivery = output["overall"]["delivery"]
        self.assertEqual(delivery["transects"], 12)
        anchors = sum(len(entry.reference.anchors) for entry in self.protocol.observations)
        self.assertEqual(delivery["anchors"], anchors)
        self.assertGreater(delivery["both"], 0)
        self.assertEqual(delivery["first_only"] + delivery["second_only"], 0)
        comparable = output["comparable"]
        self.assertIsNotNone(comparable["delta"])
        self.assertEqual(comparable["anchors"], delivery["both"])
        self.assertIsNotNone(output["overall"]["interval"])
        self.assertIsNotNone(comparable["interval"])
        self.assertIsNotNone(output["noncomparable_effect"])
        for row in output["rounds"]:
            self.assertTrue(row["paired_complete"])
            for item in row["transects"]:
                self.assertTrue(item["paired"])
                if item["both"] + item["first_only"] + item["second_only"] > 0:
                    self.assertIsNotNone(item["delta_unconditional"])

    def test_one_sided_support_keeps_missing_share_and_effect(self):
        # 第三站只测红波段；第二套规则把近红外与纹理降为零权，只剩红。
        base = np.linspace(0, 90, 24)
        rng = np.random.default_rng(11)
        anchor = Transect("初期", ("红", "近红外", "纹理"), base,
                          _observed(base, 90, rng), np.ones((24, 3), dtype=bool))
        scans, shifts = [], []
        for site in range(3):
            channels = ("红", "近红外", "纹理") if site < 2 else ("红",)
            order = [0, 1, 2] if site < 2 else [0]
            for walk in range(2):
                shift = 8 + 2 * site + walk
                shifts.append(shift)
                locations = base + shift + np.sin(base / (40 + site))
                values = _observed(base, 88 + 2 * site + walk, rng)[:, order]
                scans.append(Transect(f"样带{site+1}-{walk+1}", channels, locations, values,
                                      np.ones(values.shape, dtype=bool)))
        membership = {entry.station: f"站点{index//2+1}"
                      for index, entry in enumerate(scans)}
        references = [Reference("人工判读", "初期", entry.station,
                                tuple(Anchor(i, float(entry.metres[i] - 9),
                                             float(entry.metres[i] + 9))
                                      for i in range(0, 24, 4))) for entry in scans]
        sites = tuple(sorted(set(membership.values())))
        protocol = Protocol(anchor, tuple(Observation(entry, shift, mark)
                                          for entry, shift, mark
                                          in zip(scans, shifts, references, strict=True)),
                            tuple(sorted(membership.items())), sites,
                            (Recipe("宽支持", min_samples=2),
                             Recipe("只信红", min_samples=2,
                                    priors=(("纹理", 0.0), ("近红外", 0.0)))),
                            _sampling({"heldout": [["站点1"], ["站点2"], ["站点3"]]}, sites),
                            Settings(radius=28, min_weight=0.4))
        output = run_review(protocol, self.path, budget=10_000_000)
        self.assertTrue(output["complete"])
        delivery = output["overall"]["delivery"]
        self.assertGreater(delivery["second_only"], 0)
        self.assertGreater(delivery["both"], 0)
        self.assertEqual(delivery["first_only"], 0)
        self.assertAlmostEqual(delivery["first_share"],
                               delivery["both"] / delivery["anchors"])
        self.assertAlmostEqual(delivery["second_share"],
                               (delivery["both"] + delivery["second_only"])
                               / delivery["anchors"])
        self.assertEqual(delivery["second_only"] + delivery["both"] + delivery["neither"]
                         + delivery["first_only"], delivery["anchors"])
        overall = output["overall"]
        self.assertIsNotNone(overall["delta"])
        self.assertEqual(output["comparable"]["anchors"], delivery["both"])
        self.assertIsNotNone(output["noncomparable_effect"])
        one_sided = [item for row in output["rounds"] for item in row["transects"]
                     if item["second_only"] or item["first_only"]]
        self.assertTrue(one_sided)
        for item in one_sided:
            self.assertIsNone(item["shared_delta"])
            missing = item["first"]["delivered"] if item["second_only"] else item["second"]["delivered"]
            self.assertEqual(missing, 0)
            self.assertIsNotNone(item["delta_unconditional"])

    def test_partial_round_is_never_counted_as_a_complete_pair(self):
        tasks = plan_review(self.protocol)
        records = {}
        fit_cost = tasks[0].estimate(self.protocol)
        # 只完成第一套规则的第一轮建标定与一处对齐。
        for task in tasks:
            if task.round != 1:
                continue
            if task.key == "1|fit|0" or task.key == "1|align|0|0":
                records[task.key] = _execute(self.protocol, task, records)
        partial = pair_report(self.protocol, records)
        self.assertFalse(partial["complete"])
        first_round = partial["rounds"][0]
        self.assertFalse(first_round["paired_complete"])
        item = next(row for row in first_round["transects"] if row["observation"] ==
                    self.protocol.observations[0].scan.station)
        self.assertFalse(item["paired"])
        self.assertIsNotNone(item["first"])
        self.assertIsNone(item["second"])
        self.assertIsNone(partial["overall"])
        self.assertIsNone(partial["comparable"])

    def test_failed_calibration_keeps_other_side_and_reports_it(self):
        # 第二套规则把全部波段降为零权，不能建立标定；第一套照常给出结果。
        raw = protocol_document()
        channels = list(self.protocol.channels)
        raw["recipes"] = [
            {"label": "正常", "min_samples": 3},
            {"label": "全零权", "min_samples": 3,
             "priors": {channel: 0.0 for channel in channels}},
        ]
        protocol = Protocol.from_json(raw)
        output = run_review(protocol, self.path, budget=10_000_000)
        self.assertTrue(output["complete"])
        delivery = output["overall"]["delivery"]
        self.assertEqual(delivery["second_share"], 0.0)
        self.assertGreater(delivery["first_share"], 0)
        for row in output["rounds"]:
            for item in row["transects"]:
                self.assertEqual(item["second"]["status"], "no-calibration")
                self.assertEqual(item["second"]["delivered"], 0)
                self.assertIsNone(item["second"]["conditional"])

    def test_full_document_handles_empty_sampling_gaps(self):
        raw = protocol_document()
        # 抽取规程允许同一站被多次留出；每轮训练仍须留下其他整站。
        protocol = Protocol.from_json(raw)
        explicit = protocol.document()
        self.assertEqual(set(explicit["sampling"]["heldout"][0]), {"站点1"})
        self.assertEqual(explicit["sampling"]["heldout"],
                         [list(plan.heldout) for plan in protocol.rounds])

    def test_evidence_lists_training_and_independent_rounds_per_transect(self):
        output = run_review(self.protocol, self.path, budget=10_000_000)
        map_by_station = {row["station"]: row for row in output["evidence"]["stations"]}
        self.assertEqual(set(map_by_station), {entry.scan.station
                                               for entry in self.protocol.observations})
        for plan in self.protocol.rounds:
            independent = set(self.protocol.independent_indices(plan.index))
            held = set(plan.heldout)
            for row in output["evidence"]["transects"]:
                if row["round"] != plan.index:
                    continue
                index = next(i for i, entry in enumerate(self.protocol.observations)
                             if entry.scan.station == row["station"])
                if index in independent:
                    self.assertEqual(row["role"], "independent")
                    self.assertIn(row["site"], held)
                else:
                    self.assertEqual(row["role"], "training")
                    self.assertNotIn(row["site"], held)
        for row in self.protocol.rounds:
            for site, detail in output["rounds"][row.index - 1]["training"].items():
                self.assertNotIn(site, row.heldout)
                self.assertGreater(len(detail["transects"]), 0)
                self.assertAlmostEqual(detail["weight_each"] * len(detail["transects"]), 1.0)


if __name__ == "__main__":
    unittest.main()
