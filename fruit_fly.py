from dataclasses import dataclass, field


@dataclass
class FruitFly:
    """
    Represents one fruit fly in the population.

    In the Flow Shop Scheduling Problem:
    - one fruit fly = one job sequence
    - fitness = makespan of that sequence
    """

    sequence: list[str]
    fitness: float = field(default=float("inf"))

    def copy(self):
        """
        Creates an independent copy of the fruit fly.
        """

        return FruitFly(
            sequence=self.sequence.copy(),
            fitness=self.fitness
        )