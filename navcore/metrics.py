"""Project evaluation criteria."""


def avdn_success(iou):
    """A missing prediction or an IoU exactly equal to 0.4 is a failure."""
    return iou is not None and iou > 0.4
