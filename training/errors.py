"""Errors with a plain message. The job prints the message and publishes nothing."""


class TrainingStopped(Exception):
    """The job cannot continue. exit_code 1 = problem, 2 = the model was not good enough."""

    exit_code = 1


class ModelRefused(TrainingStopped):
    exit_code = 2
