import polars as pl

from fssp import FlowShopProblem
from foa import FOA


# ============================================================
# 1. Processing time data
# ============================================================

processing_times = pl.DataFrame(
    {
        "Job": ["J1", "J2", "J3", "J4", "J5"],
        "M1": [4, 2, 3, 5, 6],
        "M2": [6, 5, 4, 3, 2],
        "M3": [3, 7, 2, 6, 4]
    }
)

print("Processing Times:")
print(processing_times)


# ============================================================
# 2. Create the Flow Shop Scheduling Problem
# ============================================================

problem = FlowShopProblem(processing_times)


# ============================================================
# 3. Create the FOA optimizer
# ============================================================

foa = FOA(
    problem=problem,
    population_size=200,
    max_iterations=80,
    seed=42
)


# ============================================================
# 4. Run the algorithm
# ============================================================

best_fly, best_completion_table, history_df = foa.optimize(
    verbose=True
)


# ============================================================
# 5. Display final result
# ============================================================

print("\n================ Final Result ================")
print("Best job sequence:", best_fly.sequence)
print("Best makespan Cmax:", best_fly.fitness)
print("==============================================")

print("\nCompletion Time Table:")
print(best_completion_table)

print("\nOptimization History:")
print(history_df)