"""
Option C: Medical Supply Transportation Problem
===============================================
Formulates and solves a balanced (or automatically balanced) Transportation Problem
for distributing medical supplies from 4 Supply Centres (S1-S4) to 5 Hospitals (H1-H5)
at minimum total transportation cost.

Workflow:
1. Balance Check (with automatic Dummy Supply/Demand handling if unbalanced)
2. Initial Feasible Solution via North-West Corner Method (degeneracy-safe)
3. Optimization via Stepping Stone Method (using DFS closed-loop detection)
4. Sensitivity Analysis covering:
   - Scenario 1: Cost increase on an active (basic) route (S1 -> H2)
   - Scenario 2: Cost increase on an unused (non-basic) route (S4 -> H5)
   - Scenario 3: Supply & demand shift (emergency demand surge at H3 + capacity boost at S4)
5. Visualizations: Allocation heatmaps and total cost comparison bar chart
"""

import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# SECTION 1: DATASET DEFINITION & AUTOMATIC BALANCE CHECK
# ==============================================================================
# Supply capacities at each Medical Supply Centre (S1 to S4)
supply = [350, 450, 400, 300]

# Demand requirements at each Hospital (H1 to H5)
demand = [250, 300, 350, 200, 400]

# Unit transportation cost matrix (rows = Supply Centres, cols = Hospitals)
costs = np.array([
    [8,  6, 10,  9, 12],  # S1
    [9, 12, 13,  7, 10],  # S2
    [14, 9, 16,  5,  8],  # S3
    [11, 8,  7, 12,  6]   # S4
], dtype=float)


def balance_problem(supply_list, demand_list, cost_matrix):
    """
    Ensures total supply equals total demand.
    If unbalanced, appends a Dummy Supply Centre (row) or Dummy Hospital (column)
    with zero transportation cost so standard transportation algorithms can run.
    """
    s = list(supply_list)
    d = list(demand_list)
    c = cost_matrix.copy()
    row_labels = [f"S{i+1}" for i in range(len(s))]
    col_labels = [f"H{j+1}" for j in range(len(d))]

    total_s, total_d = sum(s), sum(d)
    if total_s < total_d:
        # Deficit in supply -> add a Dummy Supply Centre with 0 cost
        diff = total_d - total_s
        s.append(diff)
        c = np.vstack([c, np.zeros((1, c.shape[1]))])
        row_labels.append("Dummy S")
        print(f"[Balance] Added Dummy Supply Centre (+{diff} units, cost = 0).")
    elif total_s > total_d:
        # Excess supply -> add a Dummy Hospital with 0 cost
        diff = total_s - total_d
        d.append(diff)
        c = np.hstack([c, np.zeros((c.shape[0], 1))])
        col_labels.append("Dummy H")
        print(f"[Balance] Added Dummy Hospital (+{diff} units, cost = 0).")
    else:
        print(f"[Balance] Problem is balanced: Total Supply = Total Demand = {total_s} units.")

    return s, d, c, row_labels, col_labels


# ==============================================================================
# SECTION 2: FORMATTED TABLE PRINTER
# ==============================================================================
def print_table(title, matrix, supply_list, demand_list, row_labels, col_labels):
    """Prints a clean, aligned Transportation Allocation Table."""
    print(f"\n{'='*72}")
    print(f" {title}")
    print(f"{'='*72}")
    header = "Centre  | " + " | ".join([f"{lbl:^6s}" for lbl in col_labels]) + " | Supply"
    print(header)
    print("-" * len(header))
    for i, row in enumerate(matrix):
        row_str = " | ".join([f"{int(round(val)):6d}" for val in row])
        print(f" {row_labels[i]:<6s} | {row_str} | {supply_list[i]:6d}")
    print("-" * len(header))
    demand_str = " | ".join([f"{d:6d}" for d in demand_list])
    print(f" Demand | {demand_str} | {sum(supply_list):6d}")


# ==============================================================================
# SECTION 3: INITIAL FEASIBLE SOLUTION (NORTH-WEST CORNER METHOD)
# ==============================================================================
def north_west_corner(supply_list, demand_list, cost_matrix):
    """
    Computes an Initial Basic Feasible Solution (IBFS) using the North-West Corner Method.
    Always produces exactly (m + n - 1) basic cells, safely handling degeneracy
    when both remaining supply and demand hit zero simultaneously.
    """
    s = supply_list.copy()
    d = demand_list.copy()
    rows, cols = cost_matrix.shape
    allocation = np.zeros((rows, cols))
    basic_cells = set()

    i, j = 0, 0
    while i < rows and j < cols:
        qty = min(s[i], d[j])
        allocation[i, j] = qty
        basic_cells.add((i, j))
        s[i] -= qty
        d[j] -= qty

        # Degeneracy handling: if both s[i] and d[j] reach 0 before the final cell,
        # advance only one index (i += 1) so the next step visits (i+1, j) with qty = 0
        # and registers it as a degenerate basic cell, preserving m + n - 1 basic cells.
        if s[i] == 0 and d[j] == 0:
            if i < rows - 1:
                i += 1
            else:
                j += 1
        elif s[i] == 0:
            i += 1
        else:
            j += 1

    total_cost = float(np.sum(allocation * cost_matrix))
    return allocation, basic_cells, total_cost


# ==============================================================================
# SECTION 4: CLOSED LOOP FINDER (DEPTH-FIRST SEARCH)
# ==============================================================================
def find_closed_loop(start, basic_cells):
    """
    Finds the unique closed alternating (horizontal/vertical) stepping-stone loop
    starting and ending at a non-basic cell `start`, passing only through `basic_cells`.
    """
    def dfs(path, move_horizontal):
        curr_r, curr_c = path[-1]
        # A valid loop has at least 4 corners (even length) and aligns back to `start`
        if len(path) >= 4 and len(path) % 2 == 0:
            if (move_horizontal and curr_r == start[0]) or (not move_horizontal and curr_c == start[1]):
                return path

        for (r, c) in basic_cells:
            if (r, c) in path:
                continue
            if (move_horizontal and r == curr_r) or (not move_horizontal and c == curr_c):
                res = dfs(path + [(r, c)], not move_horizontal)
                if res:
                    return res
        return None

    return dfs([start], True) or dfs([start], False)


# ==============================================================================
# SECTION 5: OPTIMAL SOLUTION (STEPPING STONE METHOD)
# ==============================================================================
def stepping_stone(allocation, basic_cells, cost_matrix, verbose=False):
    """
    Iteratively improves the initial feasible solution using the Stepping Stone Method
    until no non-basic cell yields a negative net cost change (optimality condition).
    """
    alloc = allocation.copy()
    basics = basic_cells.copy()
    rows, cols = cost_matrix.shape
    iteration = 0

    while True:
        best_improvement = 0.0
        best_loop = None
        entering_cell = None

        # Evaluate every non-basic (empty) cell to find the most negative opportunity cost
        for i in range(rows):
            for j in range(cols):
                if (i, j) not in basics:
                    loop = find_closed_loop((i, j), basics)
                    if loop:
                        # Alternating + and - along the closed loop
                        net_cost = sum(
                            cost_matrix[r, c] if idx % 2 == 0 else -cost_matrix[r, c]
                            for idx, (r, c) in enumerate(loop)
                        )
                        if net_cost < best_improvement:
                            best_improvement = net_cost
                            best_loop = loop
                            entering_cell = (i, j)

        # Optimality reached when all opportunity costs are >= 0
        if best_improvement >= 0 or best_loop is None:
            break

        iteration += 1
        # Maximum quantity theta that can be shifted without making any cell negative
        negative_cells = [best_loop[idx] for idx in range(1, len(best_loop), 2)]
        theta = min(alloc[r, c] for (r, c) in negative_cells)

        # Select leaving cell (first negative cell reaching 0)
        leaving_cell = next(
            (r, c) for (r, c) in negative_cells if np.isclose(alloc[r, c], theta)
        )

        # Update allocations along the loop
        for idx, (r, c) in enumerate(best_loop):
            if idx % 2 == 0:
                alloc[r, c] += theta
            else:
                alloc[r, c] -= theta
        alloc[leaving_cell] = 0.0

        # Update basis: add entering cell, remove leaving cell
        basics.add(entering_cell)
        basics.remove(leaving_cell)

        if verbose:
            curr_cost = float(np.sum(alloc * cost_matrix))
            print(f"  Iteration {iteration}: Enter {entering_cell}, Leave {leaving_cell}, "
                  f"Theta = {int(theta)}, Net Cost/Unit = {best_improvement:+.2f}, "
                  f"New Total Cost = {curr_cost:,.2f}")

    optimal_cost = float(np.sum(alloc * cost_matrix))
    return alloc, optimal_cost, iteration


# ==============================================================================
# SECTION 6: SENSITIVITY ANALYSIS (COST & SUPPLY/DEMAND SCENARIOS)
# ==============================================================================
def run_sensitivity_analysis(supply_list, demand_list, cost_matrix, base_optimal_cost):
    """
    Tests how changes in transportation costs and supply/demand quantities
    affect the optimal allocation and total transportation cost.
    """
    scenarios = {}

    # Scenario 1: Active (basic) route S1 -> H2 cost increases from 6 to 15
    costs_s1 = cost_matrix.copy()
    costs_s1[0, 1] = 15
    nw_a1, nw_b1, _ = north_west_corner(supply_list, demand_list, costs_s1)
    opt_a1, opt_c1, _ = stepping_stone(nw_a1, nw_b1, costs_s1)
    scenarios["Scenario 1\n(Cost S1->H2: 6->15)"] = (
        opt_a1, opt_c1, opt_c1 - base_optimal_cost, supply_list, demand_list
    )

    # Scenario 2: Unused (non-basic) route S4 -> H5 cost increases from 6 to 14
    costs_s2 = cost_matrix.copy()
    costs_s2[3, 4] = 14
    nw_a2, nw_b2, _ = north_west_corner(supply_list, demand_list, costs_s2)
    opt_a2, opt_c2, _ = stepping_stone(nw_a2, nw_b2, costs_s2)
    scenarios["Scenario 2\n(Cost S4->H5: 6->14)"] = (
        opt_a2, opt_c2, opt_c2 - base_optimal_cost, supply_list, demand_list
    )

    # Scenario 3: Supply & Demand shift — Emergency +100 demand surge at H3 (350 -> 450)
    # matched by a +100 capacity expansion at S4 (300 -> 400)
    supply_s3 = supply_list.copy()
    demand_s3 = demand_list.copy()
    supply_s3[3] += 100   # S4: 300 -> 400
    demand_s3[2] += 100   # H3: 350 -> 450
    nw_a3, nw_b3, _ = north_west_corner(supply_s3, demand_s3, cost_matrix)
    opt_a3, opt_c3, _ = stepping_stone(nw_a3, nw_b3, cost_matrix)
    scenarios["Scenario 3\n(S4 & H3 +100 units)"] = (
        opt_a3, opt_c3, opt_c3 - base_optimal_cost, supply_s3, demand_s3
    )

    return scenarios


# ==============================================================================
# SECTION 7: MAIN EXECUTION & FORMATTED OUTPUT
# ==============================================================================
if __name__ == "__main__":
    # 1. Balance Check
    s_bal, d_bal, c_bal, r_labels, c_labels = balance_problem(supply, demand, costs)

    # 2. Initial Feasible Solution (North-West Corner)
    nw_alloc, nw_basics, nw_cost = north_west_corner(s_bal, d_bal, c_bal)
    print_table("1. INITIAL SOLUTION (NORTH-WEST CORNER METHOD)", nw_alloc, s_bal, d_bal, r_labels, c_labels)
    print(f"--> Initial Total Cost: {nw_cost:,.2f}")

    # 3. Optimal Solution (Stepping Stone)
    print("\nRunning Stepping Stone Optimization:")
    opt_alloc, opt_cost, iterations = stepping_stone(nw_alloc, nw_basics, c_bal, verbose=True)
    savings = nw_cost - opt_cost
    savings_pct = (savings / nw_cost) * 100

    print_table(f"2. OPTIMAL SOLUTION (STEPPING STONE - {iterations} ITERATIONS)", opt_alloc, s_bal, d_bal, r_labels, c_labels)
    print(f"--> Optimal Total Cost: {opt_cost:,.2f}")
    print(f"--> Total Cost Savings: {savings:,.2f} ({savings_pct:.2f}% reduction)")

    # 4. Sensitivity Analysis
    sens_results = run_sensitivity_analysis(s_bal, d_bal, c_bal, opt_cost)
    for label, (alloc, new_cost, diff, s_sc, d_sc) in sens_results.items():
        clean_label = label.replace("\n", " ")
        print_table(f"3. SENSITIVITY: {clean_label}", alloc, s_sc, d_sc, r_labels, c_labels)
        print(f"--> New Optimal Cost: {new_cost:,.2f} (Change vs. Base Optimal: {diff:+,.2f})")

    # ==========================================================================
    # SECTION 8: VISUALIZATION (ALLOCATION HEATMAPS + COST COMPARISON)
    # ==========================================================================
    # Figure 1: Side-by-side Allocation Heatmaps (NW Corner vs Optimal)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    titles = [f"North-West Corner\n(Cost: {nw_cost:,.0f})", f"Optimal - Stepping Stone\n(Cost: {opt_cost:,.0f})"]
    matrices = [nw_alloc, opt_alloc]

    for ax, mat, title in zip(axes, matrices, titles):
        ax.imshow(mat, cmap="Blues")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(len(c_labels)))
        ax.set_xticklabels(c_labels)
        ax.set_yticks(range(len(r_labels)))
        ax.set_yticklabels(r_labels)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = int(round(mat[i, j]))
                color = "white" if val > mat.max() * 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    plt.tight_layout()
    plt.savefig("allocation_tables.png", dpi=300)

    # Figure 2: Cost Comparison Bar Chart (NW Corner, Optimal, and 3 Sensitivity Scenarios)
    labels = ["North-West\nCorner", "Optimal\n(Base)"] + list(sens_results.keys())
    values = [nw_cost, opt_cost] + [res[1] for res in sens_results.values()]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6"]

    plt.figure(figsize=(11, 5.2))
    bars = plt.bar(labels, values, color=colors, width=0.55)
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + max(values) * 0.015,
            f"{yval:,.0f}",
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    plt.title("Medical Supply Transportation: Total Cost Comparison", fontsize=13, fontweight="bold")
    plt.ylabel("Total Transportation Cost")
    plt.ylim(0, max(values) * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("cost_comparison.png", dpi=300)

    plt.show()