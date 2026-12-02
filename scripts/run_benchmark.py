#!/usr/bin/env python3
"""Run MAPF-ARP or MAPF-ARP-P on the MovingAI benchmark suite."""

import argparse
from pathlib import Path
import subprocess

BENCHMARK_GROUPS = {
    "empty-32-32": [300, 350, 400, 450, 500],
    "random-32-32-20": [150, 200, 250, 300, 350],
    "warehouse-10-20-10-2-1": [150, 200, 250, 300, 350],
    "ost003d": [200, 300, 400, 500, 600],
    "den520d": [500, 600, 700, 800, 900],
    "Paris_1_256": [350, 450, 550, 650, 750],
}


def main():
    parser = argparse.ArgumentParser(description="Run MAPF-ARP benchmark.")
    parser.add_argument("--binary", default="build/lns", help="Path to solver binary")
    parser.add_argument("--map-dir", default="data/mapf-map", help="Directory containing .map files")
    parser.add_argument("--scen-dir", default="data/scen-random", help="Directory containing .scen files")
    parser.add_argument("--output", default="results/summary.csv", help="Output summary CSV")
    parser.add_argument("--mode", choices=["arp", "arp-p"], default="arp", help="Standalone ARP or ARP-P")
    parser.add_argument("--cutoff", type=float, default=30.0, help="Time limit in seconds")
    parser.add_argument("--maps", nargs="+", default=list(BENCHMARK_GROUPS.keys()), help="Maps to run")
    parser.add_argument("--scenarios", type=int, default=25, help="Number of random scenarios per group")
    parser.add_argument("--beam-width", type=int, default=50, help="Beam width in FindPath (0 disables)")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for map_name in args.maps:
        map_file = Path(args.map_dir) / f"{map_name}.map"
        for agents in BENCHMARK_GROUPS[map_name]:
            for scen_idx in range(1, args.scenarios + 1):
                scen_file = Path(args.scen_dir) / f"{map_name}-random-{scen_idx}.scen"
                cmd = [
                    args.binary,
                    "-m", str(map_file),
                    "-a", str(scen_file),
                    "-k", str(agents),
                    "-t", str(args.cutoff),
                    "--solver=LNSW",
                    "--penaltyBase=1",
                    "--penaltyDelta=1",
                    "--weightIterations=-1",
                    "--goalPenaltyThreshold=10",
                    f"--beamWidth={args.beam_width}",
                    "--penaltyPerturbation=30",
                    "--lnswFallback=false",
                    f"--seed={scen_idx}",
                    "--screen=0",
                    f"--summary={out_path}",
                ]
                if args.mode == "arp-p":
                    cmd += ["--lnswPostLNS=true", "--destoryStrategy=RandomWalkProb", "--neighborSize=8"]
                else:
                    cmd += ["--lnswPostLNS=false"]
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
