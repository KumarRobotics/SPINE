"""Checks of SPINE's parser, validator, graph simulator and frontier search. No LLM is queried.

C1  plan validation against Table I and Sec. III-E of the paper (authors' EXAMPLE_GRAPH_2)
C2  map update of the paper's Example III.1 (hidden boat next to a dock)
C3  explorable constraint of Fig. 3 on a synthetic costmap
Also reports, without a pass criterion, whether the shipped in-context replies are valid JSON.

Exit code 0: C2 and C3 pass and C1 shows no difference beyond the four in KNOWN_DIFFERENCES,
which docker/REPLICATION_LOG.md describes. It does not mean that all of C1 agrees with the paper.
"""
import json
import re
import sys
import tempfile

import numpy as np
from river_graphs import write_graphs

from spine.mapping.frontiers import FrontierExtractor
from spine.mapping.graph_sim import GraphSim
from spine.mapping.graph_util import GraphHandler
from spine.prompts import examples
from spine.spine import SPINE, VALID_ACTIONS

# (call, should be accepted, text the feedback must contain)
CASES = [
    ("goto(charging_station_1)", True, ""),
    ("map_region(charging_station_2)", True, ""),
    ("explore_region(example_sidewalk_1, 3)", True, ""),
    ("extend_map(150, 38)", True, ""),
    ("inspect(robot_1, is this robot damaged?)", True, ""),
    ("clarify(which robot do you mean?)", True, ""),
    ("answer(there are three robots, all near charging stations)", True, ""),
    # syntax: function name and form
    ("fly_to(charging_station_1)", False, "fly_to"),
    ("goto charging_station_1", False, "charging_station_1"),
    # syntax: node must exist
    ("goto(no_such_region)", False, "no_such_region"),
    ("map_region(no_such_region)", False, "no_such_region"),
    ("explore_region(no_such_region, 3)", False, "no_such_region"),
    ("inspect(no_such_object, is it damaged?)", False, "no_such_object"),
    # syntax: node type
    ("goto(robot_1)", False, "robot_1"),
    ("map_region(robot_1)", False, "robot_1"),
    ("explore_region(robot_1, 3)", False, "robot_1"),
    ("inspect(example_sidewalk_1, is it blocked?)", False, "example_sidewalk_1"),
    # syntax: argument type and number
    ("explore_region(example_sidewalk_1)", False, ""),
    ("explore_region(example_sidewalk_1, wide)", False, ""),
    ("extend_map(north)", False, "north"),
    ("extend_map(150)", False, ""),
    ("inspect(robot_1)", False, ""),
    # reachability: the feedback must name the closest connected region
    ("goto(example_node_2)", False, "example_sidewalk_1 and example_node_2"),
    ("map_region(example_node_2)", False, "example_sidewalk_1 and example_node_2"),
    ("explore_region(example_node_2, 3)", False, "example_sidewalk_1 and example_node_2"),
]

KNOWN_DIFFERENCES = {
    "explore_region(example_sidewalk_1)",
    "explore_region(example_sidewalk_1, wide)",
    "extend_map(150)",
    "inspect(robot_1)",
}


def handler_from_dict(graph, init_node):
    with tempfile.NamedTemporaryFile("w", suffix=".json") as tmp:
        json.dump(graph, tmp)
        tmp.flush()
        return GraphHandler(tmp.name, init_node=init_node)


def check_validator():
    graph = examples.EXAMPLE_GRAPH_2
    planner = SPINE(graph=handler_from_dict(graph, graph["robot_location"]))
    differ = []
    for call, expected, needle in CASES:
        reply = json.dumps({"plan": f"[{call}]"})
        parsed, feedback = planner.try_parse(reply)
        plan = []
        if feedback.success:
            plan, feedback = planner.extract_plan(parsed["plan"])
        ok = feedback.success == expected and needle in feedback.message
        if not ok:
            differ.append(call)
        verdict = "accepted" if feedback.success else "rejected"
        print(f"[C1] {'ok  ' if ok else 'DIFF'} {verdict} {call} -> plan {plan}")
        if not feedback.success:
            print(f"[C1]        {feedback.message.strip()[:230]}")
    return differ


def check_graph_update():
    with tempfile.TemporaryDirectory() as tmp:
        full, prior = write_graphs(tmp)
        sim = GraphSim(full_graph=full, init_graph=prior, init_node="region_1")
    hidden = not sim.working_graph.contains_node("boat")
    nodes, edges = sim.explore("dock")
    print("[C2] updates:", sim.get_update_api("dock", nodes, edges))
    coords, found = sim.working_graph.get_node_coords("boat")
    linked = "dock" in sim.working_graph.get_neighbors("boat")
    return hidden and found and list(coords) == [0.0, 2.0] and linked


def frontier(costmap, goal):
    regions = {
        "objects": [],
        "regions": [
            {"name": "start", "coords": [0, 0]},
            {"name": "left", "coords": [-3, 0]},
            {"name": "front", "coords": [4, 3]},
        ],
        "object_connections": [],
        "region_connections": [["start", "left"]],
    }
    extractor = FrontierExtractor(init_graph=handler_from_dict(regions, "start"))
    extractor.logger.disabled = True
    extractor.update_costmap(costmap, 0.2, np.array([-10.0, -10.0]), 0.0)
    return extractor.get_frontiers(np.array(goal, dtype=float), "start")


def check_frontiers():
    goal = [5.0, 0.0]
    free = np.zeros((100, 100), dtype=np.int8)  # 20 m x 20 m, 0.2 m cells, robot at the centre
    found, at_obstacle = frontier(free, goal)
    dist = np.linalg.norm(np.array(found[0].location) - goal) if found else np.inf
    free_ok = dist < 1.0 and not at_obstacle
    print(f"[C3] free map: {found} at_obstacle={at_obstacle} distance to goal {dist:.2f} m")

    wall = free.copy()
    wall[:, 65:67] = 100  # wall at x = 3.0 .. 3.4 m (columns are x)
    walled, at_obstacle = frontier(wall, goal)
    wall_ok = bool(walled) and walled[0].location[0] < 3.0 and bool(at_obstacle)
    print(f"[C3] wall at x=3 m: {walled} at_obstacle={at_obstacle}")

    box = np.full((100, 100), 100, dtype=np.int8)
    box[47:54, 47:54] = 0
    boxed, _ = frontier(box, goal)
    print(f"[C3] walled in: {boxed}")
    if found:
        print(
            "[info] all three regions are visible on the free map; "
            f"get_frontiers links the new one to {[str(n) for n in found[0].neighbors]}"
        )
    return free_ok and wall_ok and len(boxed) == 0


def report_shipped_examples():
    groups = [getattr(examples, f"EXAMPLE_{i}") for i in range(1, 6)]
    replies = [m["content"] for g in groups for m in g if m["role"] == "assistant"]
    valid_json = 0
    calls = known = 0
    first_error = ""
    for reply in replies:
        try:
            json.loads(reply, strict=False)
            valid_json += 1
        except json.JSONDecodeError as err:
            first_error = first_error or str(err)
        plan = re.search(r'"plan":\s*"(.*)"\s*\}', reply, re.S)
        names = re.findall(r"(?:^\[|\),\s*)(\w+)\(", plan.group(1)) if plan else []
        calls += len(names)
        known += sum(n in VALID_ACTIONS for n in names)
    print(
        f"[info] shipped in-context replies: {valid_json}/{len(replies)} are valid JSON "
        f"(first error: {first_error or 'none'}); {known}/{calls} plan steps use known behaviours"
    )
    for i in range(1, 5):
        graph = getattr(examples, f"EXAMPLE_GRAPH_{i}")
        try:
            handler_from_dict(graph, graph["robot_location"])
            print(f"[info] EXAMPLE_GRAPH_{i} loads")
        except KeyError as err:
            print(f"[info] EXAMPLE_GRAPH_{i} does not load: KeyError {err}")


def main():
    differ = check_validator()
    results = {
        "C2 map update": check_graph_update(),
        "C3 frontiers": check_frontiers(),
    }
    report_shipped_examples()
    print(
        f"[demo] C1 validator: {len(CASES) - len(differ)}/{len(CASES)} cases agree with "
        f"Table I / Sec. III-E; differences: {'; '.join(differ) or 'none'}"
    )
    for name, ok in results.items():
        print(f"[demo] {name}: {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) and KNOWN_DIFFERENCES.issuperset(differ) else 1


if __name__ == "__main__":
    sys.exit(main())
