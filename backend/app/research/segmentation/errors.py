"""Failures while preparing a segmentation dataset. Messages are for the operator."""


class SegmentationDataError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
