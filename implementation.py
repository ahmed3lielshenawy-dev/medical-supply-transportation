import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# SECTION 1: DATASET DEFINITION & BALANCE CHECK
# ==============================================================================
supply = [350, 450, 400, 300]
demand = [250, 300, 350, 200, 400]

costs = np.array([
    [8,  6, 10,  9, 12],  # S1
    [9, 12, 13,  7, 10],  # S2
    [14, 9, 16,  5,  8],  # S3
    [11, 8,  7, 12,  6]   # S4
])

if sum(supply) != sum(demand):
    raise ValueError("Problem is unbalanced: Total supply must equal total demand.")


# Helper function to print formatted allocation tables
def print_table(title, matrix, supply, demand):
    print(f"\n{'='*65}")
    print(f" {title}")
    print(f"{'='*65}")
    header = "Centre | " + " | ".join([f"  H{j+1}  " for j in range(len(demand))]) + " | Supply"
    print(header)
    print("-" * len(header))
    for i, row in enumerate(matrix):
        row_str = " | ".join([f"{int(val):6d}" for val in row])
        print(f"  S{i+1}   | {row_str} | {supply[i]:6d}")
    print("-" * len(header))
    demand_str = " | ".join([f"{d:6d}" for d in demand])
    print(f"Demand | {demand_str} | {sum(supply):6d}")


# ==============================================================================
# SECTION 2: INITIAL FEASIBLE SOLUTION (NORTH-WEST CORNER METHOD)
# ==============================================================================
def north_west_corner(supply, demand, costs):
    s = supply.copy()
    d = demand.copy()
    rows, cols = costs.shape
    allocation = np.zeros((rows, cols))
    basic_cells = set()

    i, j = 0, 0
    while i < rows and j < cols:
        qty = min(s[i], d[j])
        allocation[i, j] = qty
        basic_cells.add((i, j))
        s[i] -= qty
        d[j] -= qty

        if s[i] == 0 and d[j] == 0:
            if i < rows - 1:
                i += 1
            else:
                j += 1
        elif s[i] == 0:
            i += 1
        else:
            j += 1

    total_cost = np.sum(allocation * costs)
    return allocation, basic_cells, total_cost


# ==============================================================================
# SECTION 3: CLOSED LOOP FINDER (DFS)
# ==============================================================================
def find_closed_loop(start, basic_cells):
    def dfs(path, move_horizontal):
        curr_r, curr_c = path[-1]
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
# SECTION 4: OPTIMAL SOLUTION (STEPPING STONE METHOD)
# ==============================================================================
def stepping_stone(allocation, basic_cells, costs):
    alloc = allocation.copy()
    basics = basic_cells.copy()
    rows, cols = costs.shape
    iteration = 0

    while True:
        iteration += 1
        best_improvement = 0
        best_loop = None
        entering_cell = None

        for i in range(rows):
            for j in range(cols):
                if (i, j) not in basics:
                    loop = find_closed_loop((i, j), basics)
                    if loop:
                        net_cost = sum(
                            costs[r, c] if idx % 2 == 0 else -costs[r, c]
                            for idx, (r, c) in enumerate(loop)
                        )
                        if net_cost < best_improvement:
                            best_improvement = net_cost
                            best_loop = loop
                            entering_cell = (i, j)

        if best_improvement >= 0:
            break

        negative_cells = [best_loop[idx] for idx in range(1, len(best_loop), 2)]
        theta = min(alloc[r, c] for (r, c) in negative_cells)

        leaving_cell = next(
            (r, c) for (r, c) in negative_cells if np.isclose(alloc[r, c], theta)
        )
        for idx, (r, c) in enumerate(best_loop):
            if idx % 2 == 0:
                alloc[r, c] += theta
            else:
                alloc[r, c] -= theta
        alloc[leaving_cell] = 0.0

        basics.add(entering_cell)
        basics.remove(leaving_cell)

    optimal_cost = np.sum(alloc * costs)
    return alloc, optimal_cost, iteration - 1


# ==============================================================================
# SECTION 5: SENSITIVITY ANALYSIS
# ==============================================================================
def run_sensitivity_analysis(supply, demand, costs, base_optimal_cost):
    scenarios = {}

    # Scenario 1: Active route S1 -> H2 increases from 6 to 15
    costs_s1 = costs.copy()
    costs_s1[0, 1] = 15
    nw_a1, nw_b1, _ = north_west_corner(supply, demand, costs_s1)
    opt_a1, opt_c1, _ = stepping_stone(nw_a1, nw_b1, costs_s1)
    scenarios["Scenario 1\n(S1->H2: 6 -> 15)"] = (opt_a1, opt_c1, opt_c1 - base_optimal_cost)

    # Scenario 2: Unused route S4 -> H5 increases from 6 to 14
    costs_s2 = costs.copy()
    costs_s2[3, 4] = 14
    nw_a2, nw_b2, _ = north_west_corner(supply, demand, costs_s2)
    opt_a2, opt_c2, _ = stepping_stone(nw_a2, nw_b2, costs_s2)
    scenarios["Scenario 2\n(S4->H5: 6 -> 14)"] = (opt_a2, opt_c2, opt_c2 - base_optimal_cost)

    return scenarios


# ==============================================================================
# SECTION 6: MAIN EXECUTION & FORMATTED OUTPUT
# ==============================================================================
if __name__ == "__main__":
    print(f"Balance Check Passed: Total Supply = Total Demand = {sum(supply)} units.")

    # 1. North-West Corner
    nw_alloc, nw_basics, nw_cost = north_west_corner(supply, demand, costs)
    print_table("1. INITIAL SOLUTION (NORTH-WEST CORNER METHOD)", nw_alloc, supply, demand)
    print(f"--> Initial Total Cost: {nw_cost:,.2f}")

    # 2. Stepping Stone (Optimal)
    opt_alloc, opt_cost, iterations = stepping_stone(nw_alloc, nw_basics, costs)
    savings = nw_cost - opt_cost
    savings_pct = (savings / nw_cost) * 100
    print_table(f"2. OPTIMAL SOLUTION (STEPPING STONE - {iterations} ITERATIONS)", opt_alloc, supply, demand)
    print(f"--> Optimal Total Cost: {opt_cost:,.2f}")
    print(f"--> Total Cost Savings: {savings:,.2f} ({savings_pct:.2f}% reduction)")

    # 3. Sensitivity Analysis
    sens_results = run_sensitivity_analysis(supply, demand, costs, opt_cost)
    for label, (alloc, new_cost, diff) in sens_results.items():
        clean_label = label.replace("\n", " ")
        print_table(f"3. SENSITIVITY: {clean_label}", alloc, supply, demand)
        print(f"--> New Optimal Cost: {new_cost:,.2f} (Change: {diff:+,.2f})")

    # ==========================================================================
    # SECTION 7: VISUALIZATION (ALLOCATION HEATMAPS + COST COMPARISON)
    # ==========================================================================
    # Figure 1: Side-by-side Allocation Tables (NW Corner vs Optimal)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    titles = [f"North-West Corner\n(Cost: {nw_cost:,.0f})", f"Optimal - Stepping Stone\n(Cost: {opt_cost:,.0f})"]
    matrices = [nw_alloc, opt_alloc]

    for ax, mat, title in zip(axes, matrices, titles):
        im = ax.imshow(mat, cmap="Blues")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(len(demand)))
        ax.set_xticklabels([f"H{j+1}" for j in range(len(demand))])
        ax.set_yticks(range(len(supply)))
        ax.set_yticklabels([f"S{i+1}" for i in range(len(supply))])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = int(mat[i, j])
                color = "white" if val > mat.max() * 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    plt.tight_layout()
    plt.savefig("allocation_tables.png", dpi=300)

    # Figure 2: Cost Comparison Bar Chart
    labels = ["North-West\nCorner", "Optimal\n(Stepping Stone)"] + list(sens_results.keys())
    values = [nw_cost, opt_cost] + [res[1] for res in sens_results.values()]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, values, color=colors, width=0.55)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + max(values) * 0.015, f"{yval:,.0f}",
                 ha="center", va="bottom", fontweight="bold")

    plt.title("Medical Supply Transportation: Total Cost Comparison", fontsize=13, fontweight="bold")
    plt.ylabel("Total Transportation Cost")
    plt.ylim(0, max(values) * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("cost_comparison.png", dpi=300)

    plt.show()