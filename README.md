# TFP – Team Formation Problem for capstone project allocation

Code, anonymized data and results for the paper *A Bi-Objective Mixed-Integer and Scatter Simulated Annealing Approach to the Team Formation Problem for Capstone Project Allocation* (Montenegro-Dos Santos, Reyes Norambuena, Nilo Iturra, Ross Cortés; Universidad Católica del Norte).

## Contents
- `ssa_tfp.py`, `nsga2_tfp.py`, `epsilon_constraint_gurobi.py`: SSA, NSGA-II and exact lexicographic ε-constraint model (illustrative case, 21 students).
- `comparar_algoritmos.py`, `comparar_frentes.py`, `build_*_tex.py`: metrics (RNI, HV, GD) and generation of the tables used in the paper.
- `caso_real/`: SSA and bounds for the real case (101 students, 36 projects, 13 tutors).
- `correr_caso_real.py`, `frente_exacto_real.py`, `warmstart_util.py`, `frente_ssa_semilla.csv`: real-case runs and Gurobi seeded with SSA solutions.
- `TFP_ejecutar.ipynb`: notebook to run the experiments step by step.
- `data/`: anonymized real-case instance (student codes, program, ranked preferences, GPA, practice status; tutor codes and specialization; project codes). It contains no names, national IDs, contact data, company names or project titles.
- `results/`: fronts and metrics reported in the paper.

## Requirements
Python 3.8+, numpy, pandas, scipy. Gurobi (academic license) is needed only for the exact model and the seeded runs; the SSA and NSGA-II run without it.

## Notes
The real-case scenario reported in the paper is D1. Results of the SSA depend on the random seed and on the initial tutor assignment (see the paper).

## License
Code: MIT. Data: CC BY 4.0.
