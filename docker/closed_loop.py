"""Paper Example III.1 ("I need to cross the river") in closed loop, with a local stand-in LLM.

SPINE plans, the repository's GraphSim plays robot and mapper, and the updates go back to SPINE
in the format of ros/spine_ros/scripts/spine_node.py. The numbers say nothing about GPT-4.

Diagnostics (environment variables, default off):
  DEMO_REPAIR_EXAMPLES=1  make the shipped in-context replies valid JSON, in memory only
  DEMO_JSON_MODE=0        do not send response_format={"type": "json_object"}
"""
import functools
import json
import os
import re
import sys
import tempfile

from river_graphs import write_graphs

from spine.mapping.graph_sim import GraphSim
from spine.prompts import examples
from spine.spine import SPINE
from spine.spine_util import UpdatePromptFormer

MISSION = "I need to cross the river."
RUNS = int(os.environ.get("DEMO_RUNS", "3"))
MAX_ITERATIONS = 10
REPAIR_EXAMPLES = os.environ.get("DEMO_REPAIR_EXAMPLES", "0") == "1"
JSON_MODE = os.environ.get("DEMO_JSON_MODE", "1") == "1"
LABEL = os.environ.get("DEMO_LABEL", "C4")


def repair_examples():
    """Add the missing commas (and one missing quote) to the in-context replies."""
    keys = "primary_goal|relevant_graph|goal|reasoning|plan"
    count = 0
    for i in range(1, 6):
        for message in getattr(examples, f"EXAMPLE_{i}"):
            if message["role"] != "assistant":
                continue
            text = re.sub(rf'"(\s*)"({keys})":', r'",\1"\2":', message["content"])
            text = text.replace('"reasoning": Upon', '"reasoning": "Upon')
            json.loads(text, strict=False)
            message["content"] = text
            count += 1
    print(f"[{LABEL}] {count} in-context replies are now valid JSON")


class CountingSpine(SPINE):
    """SPINE with a counter on LLM queries and the raw replies printed."""

    queries = 0

    def __init__(self, graph):
        super().__init__(graph=graph)
        if not JSON_MODE:
            completions = self.client.chat.completions
            completions.create = functools.partial(self._create_text, completions.create)

    @staticmethod
    def _create_text(create, **kwargs):
        kwargs.pop("response_format")
        return create(**kwargs)

    def query_llm(self, msg):
        self.queries += 1
        reply, ok = super().query_llm(msg)
        print(f"[{LABEL}]   LLM reply {self.queries}: {reply.content if ok else reply}")
        return reply, ok


def execute(plan, sim, updates):
    """Run a plan until its first perception or interaction step, as spine_node.py does."""
    done = []
    for action, arg in plan:
        done.append(f"{action}({arg})")
        if action == "goto":
            sim.working_graph.update_location(arg)
            continue
        if action in ("map_region", "explore_region"):
            region = arg if action == "map_region" else arg[0]
            sim.working_graph.update_location(region)
            nodes, edges = sim.explore(region)
            updates.update(
                new_nodes=[{"name": n, **attrs} for n, attrs in nodes.items()],
                new_connections=[(n, region) for n in nodes] + list(edges),
            )
        elif action == "extend_map":
            updates.update(freeform_updates=[f"calling {done[-1]} did not find new regions."])
        elif action == "inspect":
            region = sim.working_graph.get_neighbors(arg[0])[0]
            sim.working_graph.update_location(region)
            updates.update(freeform_updates=["inspection is not available in this simulation"])
        break
    return done


def run_mission():
    with tempfile.TemporaryDirectory() as tmp:
        full, prior = write_graphs(tmp)
        sim = GraphSim(full_graph=full, init_graph=prior, init_node="region_1")
    planner = CountingSpine(graph=sim.working_graph)
    updates = UpdatePromptFormer()
    prompt = f"task: {MISSION}"
    past = []
    success = False
    rejected = 0
    iteration = 0
    for iteration in range(1, MAX_ITERATIONS + 1):
        response, valid, logs = planner.request(prompt)
        rejected += len(logs) // 2
        if not valid:
            print(f"[{LABEL}]   no valid plan after {planner.n_attempts} attempts: {logs}")
            break
        steps = execute(response["plan"], sim, updates)
        past.extend(steps)
        print(f"[{LABEL}]   iteration {iteration}: plan {response['plan']} executed {steps}")
        last = steps[-1] if steps else ""
        if last.startswith(("answer(", "clarify(")):
            found = sim.working_graph.contains_node("boat")
            success = last.startswith("answer(") and found and "boat" in last.lower()
            break
        if sim.working_graph.current_location != "region_1":
            updates.update(location_updates=[sim.working_graph.current_location])
        prompt = f"past_actions: [{', '.join(past)}]\nupdates: [{updates.form_updates()}]"
        print(f"[{LABEL}]   to planner: {prompt}")
    print(
        f"[{LABEL}] mission {'solved' if success else 'NOT solved'}: {iteration} iterations, "
        f"{planner.queries} LLM queries, {rejected} replies rejected; actions {past}"
    )
    return success


def main():
    if REPAIR_EXAMPLES:
        repair_examples()
    solved = 0
    for run in range(1, RUNS + 1):
        print(f"[{LABEL}] run {run}/{RUNS}: {MISSION}")
        solved += run_mission()
    print(f"[demo] {LABEL} closed loop (stand-in LLM): {solved}/{RUNS} missions solved")
    return 0 if solved == RUNS else 1


if __name__ == "__main__":
    sys.exit(main())
