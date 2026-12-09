"""Domain-specific errors raised while reading tabular datasets."""


class DatasetIngestionError(ValueError):
    """An input file could not safely be interpreted as a supported dataset."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return self.message
