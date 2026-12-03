# Medical Supply Transportation Optimization

**Course:** DUCS4001 – Operations Research (Option C)  
**Partnership:** Delta University – University of Plymouth  
**Instructor:** Dr. Reham Elsheikh  
**Team:** Team 3  

## Project Overview
This project optimizes a balanced **4 × 5 regional medical supply distribution network** (4 supply hubs, 5 hospitals, **1,500 total units**) using Python to minimize total transportation cost with zero hospital shortage.

## Key Results
- **Initial Baseline (North-West Corner):** `13,450`
- **Optimal Solution (Stepping Stone via DFS):** `11,250` (achieved in **4 iterations**)
- **Total Cost Reduction:** **`-2,200` (`-16.36%`)**
- **Sensitivity Analysis:** Tested across 3 scenarios (active route cost spike, unused route cost spike, and a +100-unit emergency demand surge).

## How to Run
```bash
python medical_supply_transportation.py
