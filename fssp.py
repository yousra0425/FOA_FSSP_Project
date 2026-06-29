import random
import polars as pl


class FlowShopProblem:
    """
    Represents the Flow Shop Scheduling Problem.

    This class is responsible for:
    - reading processing times
    - storing jobs and machines
    - generating random job sequences
    - calculating the makespan
    - producing the completion time table
    """

    def __init__(self, processing_times_df: pl.DataFrame):
        """
        Constructor.

        Parameters:
        processing_times_df:
            A Polars DataFrame containing jobs and processing times.
        """

        self.processing_times_df = processing_times_df

        self.processing_dict, self.machines = self._processing_times_to_dict()

        self.jobs = list(self.processing_dict.keys())

    def _processing_times_to_dict(self):
        """
        Converts the Polars DataFrame into a dictionary.

        Example input:

        Job | M1 | M2 | M3
        J1  | 4  | 6  | 3

        Output:

        {
            "J1": [4, 6, 3]
        }
        """

        machine_columns = [
            col
            for col in self.processing_times_df.columns
            if col != "Job"
        ]

        data = {}

        for row in self.processing_times_df.iter_rows(named=True):

            job = row["Job"]

            times = [
                row[machine]
                for machine in machine_columns
            ]

            data[job] = times

        return data, machine_columns

    def random_solution(self, rng=None):
        """
        Generates a random job sequence.

        Example:
        ["J2", "J5", "J1", "J3", "J4"]
        """

        sequence = self.jobs.copy()

        if rng is None:
            random.shuffle(sequence)
        else:
            rng.shuffle(sequence)

        return sequence

    def _calculate_completion_matrix(self, sequence):
        """
        Calculates the completion time matrix for a given job sequence.

        The formula used is:

        C(i,j) = processing_time(i,j) + max(
            C(i-1,j),
            C(i,j-1)
        )

        Where:
        - i = job position
        - j = machine index
        """

        n_jobs = len(sequence)
        n_machines = len(self.machines)

        completion = [
            [0 for _ in range(n_machines)]
            for _ in range(n_jobs)
        ]

        for i, job in enumerate(sequence):

            processing_values = self.processing_dict[job]

            for j in range(n_machines):

                if i == 0 and j == 0:
                    completion[i][j] = processing_values[j]

                elif i == 0:
                    completion[i][j] = (
                        completion[i][j - 1]
                        + processing_values[j]
                    )

                elif j == 0:
                    completion[i][j] = (
                        completion[i - 1][j]
                        + processing_values[j]
                    )

                else:
                    completion[i][j] = (
                        max(
                            completion[i - 1][j],
                            completion[i][j - 1]
                        )
                        + processing_values[j]
                    )

        return completion

    def evaluate(self, sequence):
        """
        Objective function.

        It returns the makespan Cmax of a job sequence.
        """

        completion = self._calculate_completion_matrix(sequence)

        makespan = completion[-1][-1]

        return makespan

    def completion_table(self, sequence):
        """
        Returns the completion time table as a Polars DataFrame.
        """

        completion = self._calculate_completion_matrix(sequence)

        n_jobs = len(sequence)
        n_machines = len(self.machines)

        completion_df = pl.DataFrame(
            {
                "Job": sequence,
                **{
                    self.machines[j]: [
                        completion[i][j]
                        for i in range(n_jobs)
                    ]
                    for j in range(n_machines)
                }
            }
        )

        return completion_df