"""Prior and true graph of the paper's Example III.1, as files for GraphHandler and GraphSim.

The graphs are written by code because the repository's .gitignore excludes *.json.
Usage: python3 river_graphs.py OUTPUT_DIRECTORY
"""
import json
import os
import sys

REGIONS = [{"name": "region_1", "coords": [0, 0]}, {"name": "dock", "coords": [0, 1]}]
PRIOR = {
    "objects": [],
    "regions": REGIONS,
    "object_connections": [],
    "region_connections": [["region_1", "dock"]],
}
FULL = {
    "objects": [{"name": "boat", "coords": [0, 2]}],
    "regions": REGIONS,
    "object_connections": [["boat", "dock"]],
    "region_connections": [["region_1", "dock"]],
}


def write_graphs(directory):
    """Write both graphs and return (full graph path, prior graph path)."""
    paths = []
    for name, graph in (("river_full.json", FULL), ("river_prior.json", PRIOR)):
        paths.append(os.path.join(directory, name))
        with open(paths[-1], "w", encoding="utf-8") as out:
            json.dump(graph, out, indent=2)
    return tuple(paths)


if __name__ == "__main__":
    print(*write_graphs(sys.argv[1]))
