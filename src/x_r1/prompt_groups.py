"""Keep each reference-dependent score paired with its own prompt."""

from functools import wraps
from itertools import groupby


def per_prompt(score):
    @wraps(score)
    def grouped(completions, prompts=None, **kwargs):
        if prompts is None:
            return score(completions=completions, prompts=None, **kwargs)
        n = len(completions)
        if len(prompts) != n:
            raise ValueError("Different prompt and completion counts")
        result = []
        for _, group in groupby(range(n), key=prompts.__getitem__):
            indices = list(group)
            start, stop = indices[0], indices[-1] + 1
            columns = {
                k: v[start:stop] if isinstance(v, (list, tuple)) and len(v) == n else v
                for k, v in kwargs.items()
            }
            scores = score(
                completions=completions[start:stop],
                prompts=prompts[start:stop],
                **columns,
            )
            if len(scores) != len(indices):
                raise ValueError("One reward per completion is required")
            result.extend(scores)
        return result

    return grouped
