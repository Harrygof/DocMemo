import numpy as np


PRIOR_STRENGTH = 5.0
LAMBDA_PER_ITERATION = (0.0, 0.3, 0.6, 0.6)
LOCALITY_RADIUS = 2
LOCALITY_DECAY = 0.5


class PageMemory:
    """Beta posterior over document pages for iterative retrieval."""

    def __init__(self, colqwen_scores: list[float]):
        scores = np.asarray(colqwen_scores, dtype=float)
        if scores.size == 0:
            raise ValueError("PageMemory requires at least one page score")
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        self.colqwen_scores = scores
        self.alpha = scores * PRIOR_STRENGTH + 1.0
        self.beta = (1.0 - scores) * PRIOR_STRENGTH + 1.0
        self.n_pages = len(scores)
        self.iteration = 0

    def get_top_k(self, k: int, colqwen_scores=None) -> list[int]:
        base = (
            np.asarray(colqwen_scores, dtype=float)
            if colqwen_scores is not None
            else self.colqwen_scores
        )
        weight = LAMBDA_PER_ITERATION[
            min(self.iteration, len(LAMBDA_PER_ITERATION) - 1)
        ]
        if weight:
            belief = np.random.beta(self.alpha, self.beta)
            final_scores = (1.0 - weight) * base + weight * belief
        else:
            final_scores = base
        self.iteration += 1
        return (np.argsort(final_scores)[::-1][:k] + 1).tolist()

    def rank_by_posterior(self, pages: list[int]) -> list[int]:
        mean = self.alpha / (self.alpha + self.beta)
        valid = [page for page in pages if 1 <= page <= self.n_pages]
        return sorted(valid, key=lambda page: mean[page - 1], reverse=True)

    def update(self, useful_pages: list[int], irrelevant_pages: list[int]) -> None:
        for page in useful_pages:
            if not 1 <= page <= self.n_pages:
                continue
            index = page - 1
            self.alpha[index] += 1.0
            for radius in range(1, LOCALITY_RADIUS + 1):
                amount = LOCALITY_DECAY ** radius
                if index - radius >= 0:
                    self.alpha[index - radius] += amount
                if index + radius < self.n_pages:
                    self.alpha[index + radius] += amount
        for page in irrelevant_pages:
            if 1 <= page <= self.n_pages:
                self.beta[page - 1] += 1.0
