from typing import NamedTuple


class CaseError(NamedTuple):
    """Error raised while running a case of an experiment.

    - `num_nodes`: Graph size of the case.
    - `variant`: Implementation that failed; ``None`` if it was the generation of the inputs.
    - `error`: Exception raised.
    """

    num_nodes: int
    variant: str | None
    error: Exception
