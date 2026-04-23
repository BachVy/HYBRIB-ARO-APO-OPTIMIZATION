# Metaheuristics Benchmark System (MBS) - APO & ARO Hybrid Study
<p align="center">
<img src="https://img.shields.io/badge/Python-3.9%2B-blue"/>
<img src="https://img.shields.io/badge/Algorithms-ARO%20APO%20Hybrids-green"/>
<img src="https://img.shields.io/badge/Status-Research-orange"/>
<img src="https://img.shields.io/badge/License-Academic-lightgrey"/>
</p>

<p align="center">
<h1>Benchmarking and Evaluating Hybrid Metaheuristic Optimization Algorithms</h1>
</p>

## 📖 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Directory Structure](#-directory-structure)
- [Implemented Algorithms](#-implemented-algorithms)
- [Benchmark Functions](#-benchmark-functions)
- [Usage](#-usage)
- [Results](#-results)
- [Reproducibility](#-reproducibility)
- [License](#️-license)
- [Contact](#-contact)
---
## Overview
Metaheuristics Benchmark System (MBS) is a robust framework used to implement, compare, and evaluate the performance of modern optimization algorithms. This project specifically focuses on researching different hybrid mechanisms between two algorithms:

- ARO: Artificial Rabbits Optimization 
- APO: Artificial Puffins Optimizer

The system evaluates the effectiveness of 5 different hybrid approaches (PA) to find the most optimal strategy.

---
## Key Features
- Hybrid Strategy Evaluation: Tests 5 coordination schemes: sequential, alternating, and population sharing.
- Rich Benchmark Library: Integrates standard benchmark functions: Sphere, Schwefel 2.22, Ackley, and other high-order functions.
- Automated Data Logging: Automatically saves convergence history to .csv files in the results/ directory.
- Advanced Visualization: Automatically generates convergence comparison plots with a Logarithmic scale to clearly observe differences at small values.
---
## Directory Structure
```
HYBRIB-ARO-APO-OPTIMIZATION/
├── results/                  # Directory containing experimental results
│   ├── apo.csv               # Results of the original APO algorithm
│   ├── aro.csv               # Results of the original ARO algorithm
│   ├── PA1_apo_aro.csv       # PA1: Run APO followed by ARO
│   ├── PA2_aro_apo.csv       # PA2: Run ARO followed by APO
│   ├── PA3_apo_aro.csv       # PA3: Alternating APO-ARO (APO first)
│   ├── PA4_aro_apo.csv       # PA4: Alternating ARO-APO (ARO first)
│   ├── PA5_apo_aro.csv       # PA5: APO-ARO sharing best individuals
│   └── comparison_all.png    # Consolidated results chart
├── benchmark.py              # Parameter configuration (N, T, dim) & helper logic
├── benchmark_func.py         # Definition of Objective Functions
├── combine_apo_aro.py        # Core code implementing algorithms and 5 PAs
└── visualization.py          # Plotting and data analysis
```
---
## Implemented Algorithms
| ID  | Strategy | Detailed Description                         |
|-----|----------|-----------------------------------|
| APO | Artic Puffins Optimization      | Original algorithm based on the behavior of artic puffins.     |
| ARO | Artificial Rabbits Optimization      | Original algorithm based on the survival behavior of rabbits.   |
| PA1 | Sequential (APO → ARO)      | Runs for 1/2 of iterations with APO, then switches to ARO. |
| PA2 | Sequential (ARO → APO)      | Runs for 1/2 of iterations with ARO, then switches to APO.     |
| PA3 | Alternating (APO start)       | Alternates between APO and ARO after every iteration.                 |
| PA4 | Alternating (ARO start)  | Alternates between ARO and APO after every iteration.                |
| PA5 | Population Sharing      | Two algorithms run in parallel and exchange the best individuals every $k$ iterations.       |
---
## Benchmark Functions
The system evaluates based on 6 popular mathematical functions:
- Sphere: Convex, Unimodal function.
- Schwefel 2.22: Evaluates search capability in narrow spaces.
- Max Absolute: Tests absolute precision.
- Generalized Power: Function with variable gradients.
- Composite Quadratic: High-order complexity.
- Ackley: Multimodal function testing the ability to escape local optima.
---
## Usage
1. nstall necessary libraries:
```
pip install numpy pandas matplotlib scipy
```
2. Run experiments:
Run this file to perform calculations for all algorithms and save CSV results.
```
python combine_apo_aro.py
```
3. Plot comparison charts:
```
python visualization.py
```
---
## Results
Convergence speed comparison chart of the 7 algorithms/approaches across 6 objective functions:

<p align="center">
<img src="results/comparison_all.png" width="800" alt="Comparison Results"/>
</p>

### Chart Analysis:
- X-axis: Number of iterations.
- Y-axis: Best Fitness value (log10 scale).

The dashed and dotted lines represent the performance of the hybrid approaches compared to the original algorithms.

---
## Reproducibility
To ensure reproducibility of results, default parameters are set in benchmark.py:
- Number of individuals (N): 50
- Number of iterations (T): 1000
- Dimensions (dim): 70

All output data is stored at:
```
 /results/.
 ```
 ---
 ## License
This project is conducted for academic research and educational purposes.

---
## Contact
- Author: HUIT Research Team
- Email: bachngocvy25112005@gmail.com