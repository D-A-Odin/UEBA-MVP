"""The streaming contour: the dataset played back through services that talk over a transport."""

DEFAULT_BATCH = 500  # records one step of a service reads, and the ML model scores in one call
POLL_SECONDS = 0.05  # how long a service waits for a record before looking again
