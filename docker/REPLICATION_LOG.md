---
venue: ICRA
year: 2025
repo: KumarRobotics__spine
url: https://github.com/KumarRobotics/spine
commit: e776a8a
paper: "SPINE: Online Semantic Planning for Missions with Incomplete Natural Language Specifications in Unstructured Environments"
languages: Python
ros: "ROS 1 (spine_ros node, not run); the core package needs no ROS"
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/offline_checks.py, docker/closed_loop.py, docker/river_graphs.py, docker/suggested_fixes.patch
base_image: "python:3.10-slim-bookworm (optional target llm: + Ollama binary from ollama/ollama:0.13.5)"
gpu_required: optional
data: "none shipped (no maps, scenes or LLM transcripts); graph of the paper's Example III.1 written by hand from the text; stand-in LLM qwen2.5-coder:7b (4.7 GB)"
demo: "plan validator, graph simulator and frontier search checked against the paper without an LLM; then Example III.1 in closed loop and upstream test_spine.py with a local LLM standing in for GPT-4"
run_command: "docker build -t spine:demo . && docker run --rm --network none spine:demo"
result: partial
result_detail: "Criterion fixed before the runs: not met. Without an LLM: validator agrees with Table I in 21/25 cases, map update and frontier checks pass. With a local stand-in (qwen2.5-coder:7b, NOT the paper's GPT-4): 0/3 missions solved in each of 3 runs, test_spine.py gets no valid plan. Cause for this model: all 17 shipped in-context replies are invalid JSON (missing commas) while JSON mode is on; with them repaired it returns valid plans but still 0/3 solved. Tables II, III and Fig. 6 not reproducible: maps, Unity scenes and transcripts not released"
fixes: "no dependency list upstream -> pinned numpy, scipy, networkx, opencv, openai; src/spine has no __init__.py so setup.py finds no package -> PYTHONPATH; no graph files shipped (.gitignore excludes *json) -> graphs of Example III.1 written by code; paid OpenAI API -> local Ollama server under the name gpt-4o, container without network"
image_size: 0.5 GB (4.1 GB with the optional local LLM)
build_minutes: 1
work_minutes: 30
date: "2026-12-22"
---

## Summary

SPINE asks an LLM for a sequence of behaviours (`goto`, `map_region`, `extend_map`, ...) over a graph of regions and objects,
validates the plan against the graph, and returns feedback until a plan is valid.

The repository has the planner, the validator, a small graph simulator and a ROS node. It has no mission maps, no Unity scenes,
no recorded LLM transcripts and no evaluation script, and the planner calls OpenAI's paid `gpt-4o`. So the paper's experiments
(Tables II and III, Fig. 6) cannot be repeated. No request was sent to OpenAI.

What was tested: the parts that need no LLM, against the paper's description; and the one mission the paper specifies completely
(Example III.1, "I need to cross the river"), with a small local LLM as a stand-in. The pass criterion was **not** met. The
result is `partial` because the released components run and mostly behave as described, but **no mission was solved**.

## Repository

- `src/spine/spine.py` planner and validator; `prompts/` system prompt and five example dialogues; `mapping/graph_sim.py`
  hidden-graph simulator; `mapping/frontiers.py` frontier search; `class_llm.py` prompt for detector classes.
- `scripts/test_spine.py`: the README's offline example. It needs a graph file, and none is shipped.
- `ros/spine_ros`: node for the Clearpath Jackal; needs move_base, a tracker and a VLM service.
- Issues: #1 (publish artifacts on Hugging Face, open, no reply), #2 (licence, answered BSD-3), #3 (one user's pull of the Jackal base image timed out at a
  registry mirror, open). None links to data. Branch `feature/include-examples` adds nothing to main; `feature/prism` adds
  Hugging Face and Unsloth model wrappers for a later work, but no graphs or logs.

## Steps

1. Read the paper (arXiv 2410.03035, 19 pages; Tables II and III also read from the page image), the code, the git history, all
   branches, the issues and the project page. No maps, scenes or transcripts found.
2. Criterion, written before the first run:
   - C1: on the authors' `EXAMPLE_GRAPH_2`, 25 calls are accepted or rejected as Table I and Sec. III-E say. From reading the
     code I expected explore_region with a bad radius, extend_map with one number and inspect without a query to fail, and kept
     the paper as the specification.
   - C2: `GraphSim.explore(dock)` reveals the hidden boat with its edge.
   - C3: frontier search ends within 1 m of a free goal, stops before a wall, gives nothing when walled in (Fig. 3).
   - C4: Example III.1 solved in 3 of 3 closed-loop runs (answer names the discovered boat, at most 10 iterations).
   - C5: unmodified `test_spine.py` prints `success: True` and a plan that refers to the dock.
   - PASS only if all five pass.
3. Image: Python 3.10, pinned packages of September 2024, Ollama 0.13.5. The stand-in LLM is
   `qwen2.5-coder:7b`. The LLM runs used `--network none`.
4. Offline run, then two full GPU runs: C1 21/25, C2 and C3 pass, C4 0/3 and 0/3, C5 fail. In the first full run the first model
   load timed out in Ollama because the disk was busy; the OpenAI client retried and the model then answered.
5. Every stand-in reply ended right after `"primary_goal"`. The shipped example replies lack the comma exactly there. Two
   diagnostics were **added after these failures**; they are reported only, and the criterion did not change:
   D1 repairs the 17 replies in memory (JSON mode on); D2 keeps the shipped replies and turns JSON mode off.
6. Third full run with D1 and D2.
7. For the pull request, the offline checks became the default of a smaller image, the LLM an optional image target, and
   `docker/suggested_fixes.patch` was added (not applied to the source). Both images were rebuilt and run again; see below.

## Result

| Check | Expected (paper) | Observed |
| --- | --- | --- |
| C1 validator vs Table I | 25/25 | 21/25: FAIL |
| C2 map update, Example III.1 | boat at [0, 2], edge to dock | same: PASS |
| C3 frontier search | goal, obstacle boundary, none | 0.20 m from the goal; stops at 2.6 m before a wall at 3 m; none: PASS |
| C4 Example III.1, stand-in LLM | solved 3/3 | 0/3, 0/3, 0/3 (three full runs): FAIL |
| C5 test_spine.py, stand-in LLM | valid plan | no valid plan in 3 attempts, all three runs: FAIL |

| Not reproducible | Paper (GPT-4) | Missing |
| --- | --- | --- |
| Table II, SPINE in simulation | success 94.3%, 536.6 s, 312.4 m, 6.6 queries | Unity scene, prior maps, success labels |
| Table III, SPINE on the robot | success 100%, 1126.0 s, 224.0 m, 8.3 queries | robot, site, prior maps |
| Fig. 6, validation ablation | success rate vs unknown map portion | maps and removal procedure |

Third full run:

```
[C1] DIFF accepted explore_region(example_sidewalk_1) -> plan []
[C1] DIFF accepted explore_region(example_sidewalk_1, wide) -> plan []
[C1] DIFF accepted extend_map(150) -> plan [('extend_map', array([150.]))]
[C1] DIFF accepted inspect(robot_1) -> plan [('inspect', ('robot_1', ''))]
[C1] 21/25 cases agree with Table I / Sec. III-E
[info] shipped in-context replies: 0/17 are valid JSON (first error: Expecting ',' delimiter: line 2 column 62 (char 63)); 32/32 plan steps use known behaviours
[info] EXAMPLE_GRAPH_1 does not load: KeyError 'shed_2'
[demo] C1 validator: FAIL
[demo] C2 map update: PASS
[demo] C3 frontiers: PASS
[demo] C4 closed loop (stand-in LLM): 0/3 missions solved
[demo] C5 test_spine.py: FAIL
[demo] D1-examples-repaired closed loop (stand-in LLM): 0/3 missions solved
[demo] D2-json-mode-off closed loop (stand-in LLM): 0/3 missions solved
[demo] RESULT: FAIL (stages: all)
```

**Diagnostics** (third full run). With the replies repaired (D1), every reply was complete JSON and every plan was valid (6 replies, 0 rejected).
The mission still failed: the model went to the dock with `goto` and answered at once, without mapping it, so the boat was never
found. The paper's expected plan is `map_region(dock), replan()`. With JSON mode off (D2) the replies were complete and did plan
`map_region(dock)`, but copied the missing comma, so the parser rejected all 9. For this model the empty replies therefore come
from the invalid examples together with JSON mode. Whether `gpt-4o` is affected was not tested.

### Runs of the files in this pull request

- Default (offline): same results as above. C1 21/25, C2 and C3 pass.
- The offline script now ends with exit code 0 when C2 and C3 pass and C1 has no difference beyond the four known ones. This is
  only a check for unexpected changes. The criterion for C1 was 25/25 and is still **not** met.
- Default with `DEMO_PATCH=1` (`docker/suggested_fixes.patch` on a temporary copy): 17/17 replies are valid JSON and C1 is 23/25.
  `extend_map` with one number and `inspect` without a query still differ; the patch does not touch them.
- Image target `llm`, one full run, shipped code: C4 0/3, C5 fail, D1 0/3, D2 0/3, `RESULT: FAIL`, as before. The LLM is not
  deterministic, and D1 went another way this time: in two of its three runs the model asked for `explore_region(region_1)`
  without a radius. The validator dropped the step and accepted the empty plan without feedback, and this repeated until the
  limit of 10 iterations (18 empty plans in total). So the missing `return` can block a mission.
- Image target `llm` with the patch, one run (stopped by a time limit after C5): C4 0/3, with no rejected reply and no empty
  plan; C5 passes, that is, `test_spine.py` prints a valid plan. The mission stays unsolved because this small model does not map the dock.
- The download step (`DEMO_PULL=1`) was tested with a smaller model, `qwen2.5:0.5b`, not with the 4.7 GB one.

### Findings in the code

- `prompts/examples.py`: all 17 assistant replies are invalid JSON, although the system prompt asks for valid JSON and
  `spine.py:143` requests JSON mode. In all 17 the comma after `primary_goal` is missing; one reply also lacks an opening quote
  (`"reasoning": Upon`). Listing 5 of the paper prints the first example with the same missing commas. `EXAMPLE_GRAPH_1` names `shed_1` twice (lines 6-7) and connects a `shed_2` that does not exist.
- `spine.py:262-269`: for a bad `explore_region` argument the feedback is built but not returned. The step is dropped and the
  plan counts as valid, even if it is then empty. The paper's appendix says `explore_region` takes a string and a float.
- `spine.py:107`: `extend_map` accepts any number of coordinates. `inspect` accepts an empty query. The appendix says two floats and two
  strings. Whether the looser checks are intended is not known.
- `frontiers.py:600`: the norm has no `axis`, so `argsort()` returns `[0]` and `get_frontiers` tests only one region as a
  neighbour. Adding `axis=1` alone is not enough: `sorted_inds` then indexes a shorter array and raises an IndexError when a region
  lies outside the costmap. With `self.region_node_locs[region_in_costmap_inds]` and `axis=1` all visible regions are found. The ROS node looks for missing edges again afterwards (`try_add_edges`), which should hide this.
- `test_spine.py:55`: raises `KeyError: 'plan'` when the last reply is not valid JSON or has no plan, which hides the real reason.
- `setup.py`: `find_packages("src")` returns `[]`, so `pip install .` installs no module; `pip install -e .` works. `planner.launch` points to `data/empty.json`, which is not in the repository;
  `.gitignore` excludes `*json`. Is that why the graphs are missing? Not confirmed.
- By reading only: `spine_node.py:539` uses `Track` in an annotation, so the node cannot start without open_vocab_vision_ros
  despite the `except ImportError` at line 47; `map_region` with simulated perception raises "not implemented" (line 833).

## How to reproduce

The commands for the files next to this log are in the header of the `Dockerfile`. The three full runs above used the first version:

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/KumarRobotics__spine.git
cd KumarRobotics__spine
docker build -t osrr/kumarrobotics__spine:demo .
# once: download the stand-in LLM (4.7 GB)
mkdir -p models
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/models:/models" -e DEMO_PULL=1 osrr/kumarrobotics__spine:demo
# full demo
docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" -v "$PWD/models:/models" osrr/kumarrobotics__spine:demo
```

That version ends with `RESULT: FAIL` and exit code 1; this is the expected outcome for this commit.

## Limitations / notes

- The LLM results describe `qwen2.5-coder:7b` (4-bit), not the paper's GPT-4 or the code's `gpt-4o`. One mission, one small graph.
- In the closed loop, `GraphSim` replaces robot and mapper, and my loop follows the rules of `spine_node.py`. `extend_map` and
  `inspect` have no simulator in the repository; they would return a text saying so, but no plan executed them.
- C3 uses my own synthetic costmap and the class defaults (new-region distance 1 m; the launch file uses 3 m).
- `set_labels` in Table I is not a validator behaviour in this code; `class_llm.py` handles it. It was not tested.
- The ROS node was not built or run.
- GPU: RTX 3090, 123 W and 46 C at one reading during the third run, 236 W and 58 C just after it; 5.8 GB used. The second full
  run took 68 s. A CPU-only LLM run was not tried; the offline stage is CPU only.

## Reviewer note (2026-12-22)

- Checked independently: none of the 17 assistant replies in `prompts/examples.py` parses as JSON (missing commas), while `spine.py:143` asks for a JSON object; the `explore_region` branch of the validator builds its feedback and does not return it (`spine.py:262-269`). The criterion was written at 18:45, before the first run at 18:49; the diagnostics were added below it later.
- `partial` is the most that these tests allow. What is reproduced is the behaviour of the validator (21 of 25 cases of Table I) and of the map update and frontier search. No result of the paper with an LLM was tested: the stand-in is a much smaller model, so its 0 of 9 says nothing about SPINE with GPT-4.
- Whether the invalid examples matter for `gpt-4o` is unknown; it was not tested, and no paid service was used.
