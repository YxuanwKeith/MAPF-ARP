# MAPF-ARP

Official implementation of the AAAI 2027 paper:

> **Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition**  
> Yuxuan Wang, Zhouxing Su, Mao Luo, Ye Gao, Zhipeng Lü\*  
> *Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI 2027), to appear.*

## Dependencies & Build

Requires a C++14 compiler, `CMake >= 3.16`, `Boost` (`program_options`), and `Eigen3`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

The executable is generated at `build/lns`.

## Usage

Download benchmark maps and random scenarios from the [MovingAI MAPF Benchmark](https://movingai.com/benchmarks/mapf/index.html).

### Standalone MAPF-ARP (Feasible-Solution Generation)

```sh
./build/lns \
  -m data/mapf-map/empty-32-32.map \
  -a data/scen-random/empty-32-32-random-1.scen \
  -k 300 -t 30 --seed=1 \
  --solver=LNSW --penaltyBase=1 --penaltyDelta=1 --weightIterations=-1 \
  --goalPenaltyThreshold=10 --beamWidth=50 --penaltyPerturbation=30 \
  --lnswPostLNS=false --lnswFallback=false --screen=1
```

### MAPF-ARP-P (Anytime Refinement with RWP-LNS)

```sh
./build/lns \
  -m data/mapf-map/empty-32-32.map \
  -a data/scen-random/empty-32-32-random-1.scen \
  -k 300 -t 60 --seed=1 \
  --solver=LNSW --penaltyBase=1 --penaltyDelta=1 --weightIterations=-1 \
  --goalPenaltyThreshold=10 --beamWidth=50 --penaltyPerturbation=30 \
  --lnswPostLNS=true --lnswFallback=false \
  --destoryStrategy=RandomWalkProb --neighborSize=8 --screen=1
```

### Batch Benchmark

```sh
# 750-instance feasible-solution benchmark (30s cutoff)
python3 scripts/run_benchmark.py --mode arp --cutoff 30 --output results/arp_30s.csv

# Anytime refinement benchmark (60s / 300s total budget)
python3 scripts/run_benchmark.py --mode arp-p --cutoff 60 --output results/arpp_60s.csv
```

## Parameters

| Paper Symbol | CLI Option | Default in Paper | Description |
| --- | --- | --- | --- |
| $c_b$ | `--penaltyBase` | `1` | Base auction cost |
| $c_\Delta$ | `--penaltyDelta` | `1` | Auction-cost increment |
| $\tau$ | `--penaltyPerturbation` | `30` | Stagnation threshold |
| $\theta_t$ | `--goalPenaltyThreshold` | `10` | Hard-target threshold |
| — | `--beamWidth` | `50` | Beam width in `FindPath` (`0` disables) |

## Citation

```bibtex
@inproceedings{wang2027mapfarp,
  title     = {Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition},
  author    = {Wang, Yuxuan and Su, Zhouxing and Luo, Mao and Gao, Ye and L{\"u}, Zhipeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  note      = {To appear}
}
```

## License & Acknowledgments

This implementation builds on [MAPF-LNS2](https://github.com/Jiaoyang-Li/MAPF-LNS2) (and its embedded [PIBT](https://github.com/Kei18/pibt) module). See [LICENSE](LICENSE) for full terms: newly authored MAPF-ARP files are released under the MIT License, while inherited MAPF-LNS2 components remain under the USC non-commercial research license.

Comparison baselines evaluated in the paper are available from their official repositories: [LaCAM2](https://github.com/Kei18/lacam2), [EECBS](https://github.com/Jiaoyang-Li/EECBS), [MAPF-LNS2](https://github.com/Jiaoyang-Li/MAPF-LNS2), and [pibt2](https://github.com/Kei18/pibt2).
