import random
import polars as pl

from fruit_fly import FruitFly


class FOA:
    """
    Fruit Fly Optimization Algorithm for Flow Shop Scheduling.

    In this adaptation:
    - Fruit fly = job sequence
    - Smell value = makespan
    - Better smell = smaller makespan
    - Movement = swap two jobs
    """

    def __init__(
        self,
        problem,
        population_size=20,
        max_iterations=50,
        seed=None
    ):
        """
        Constructor.

        Parameters:
        problem:
            The optimization problem.

        population_size:
            Number of fruit flies.

        max_iterations:
            Number of iterations.

        seed:
            Random seed for reproducibility.
        """

        self.problem = problem
        self.population_size = population_size
        self.max_iterations = max_iterations

        self.population = []
        self.best = None
        self.history = []

        self.rng = random.Random(seed)

    def initialize_population(self):
        """
        Creates the initial population of fruit flies.
        """

        self.population = []

        for _ in range(self.population_size):

            sequence = self.problem.random_solution(self.rng)

            fly = FruitFly(sequence)

            fly.fitness = self.problem.evaluate(fly.sequence)

            self.population.append(fly)

    def find_best(self):
        """
        Finds the best fruit fly in the initial population.
        """

        self.best = min(
            self.population,
            key=lambda fly: fly.fitness
        ).copy()

    def swap(self, sequence):
        """
        Swap operator.
        Exchanges two randomly selected jobs.
        """

        new_sequence = sequence.copy()

        i, j = self.rng.sample(
            range(len(new_sequence)),
            2
        )

        new_sequence[i], new_sequence[j] = (
            new_sequence[j],
            new_sequence[i]
        )

        return new_sequence

    def insertion(self, sequence):
        """
        Insertion operator.
        Removes one job and inserts it into another random position.
        """

        new_sequence = sequence.copy()

        i, j = self.rng.sample(
            range(len(new_sequence)),
            2
        )

        # Remove the selected job
        job = new_sequence.pop(i)

        # Insert it into the new position
        new_sequence.insert(j, job)

        return new_sequence

    def generate_neighbor(self, sequence):
        """
        Generates a neighboring solution.

        Randomly chooses between:
        - Swap
        - Insertion
        """

        if self.rng.random() < 0.5:
            return self.swap(sequence)
        else:
            return self.insertion(sequence)

    def smell_search(self):
        for fly in self.population:
            # Each fly searches around itself (not just the best)
            new_sequence = self.generate_neighbor(fly.sequence)
            candidate = FruitFly(new_sequence)
            candidate.fitness = self.problem.evaluate(candidate.sequence)

            # Update the individual fly
            if candidate.fitness <= fly.fitness:
                fly.sequence = candidate.sequence
                fly.fitness = candidate.fitness

            # Update global best
            self.vision_update(candidate)
            
    def vision_update(self, candidate):
        """
        Vision-based update.

        If the new fruit fly has a better smell value,
        it becomes the new best fruit fly.
        """

        if candidate.fitness < self.best.fitness:
            self.best = candidate.copy()

    def save_history(self, iteration):
        """
        Saves the best result found at each iteration.
        """

        self.history.append(
            {
                "Iteration": iteration,
                "Best_Sequence": " -> ".join(self.best.sequence),
                "Best_Makespan": self.best.fitness
            }
        )

    def history_dataframe(self):
        """
        Converts the optimization history into a Polars DataFrame.
        """

        return pl.DataFrame(self.history)

    def optimize(self, verbose=True):
        """
        Runs the full FOA algorithm.
        """

        self.initialize_population()

        self.find_best()

        for iteration in range(1, self.max_iterations + 1):

            self.smell_search()

            self.save_history(iteration)

            if verbose:
                print(
                    "Iteration:",
                    iteration,
                    "| Best sequence:",
                    self.best.sequence,
                    "| Best makespan:",
                    self.best.fitness
                )

        best_completion_table = self.problem.completion_table(
            self.best.sequence
        )

        history_df = self.history_dataframe()

        return self.best, best_completion_table, history_df