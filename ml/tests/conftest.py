"""Shared pytest setup for the ml tests.

Hypothesis's ``too_slow`` health check times input generation. After the BPR-MF tests have
imported torch and trained, the process holds a heap of ~400k objects, and the garbage
collector's passes over it make generating even tiny inputs look slow. That is a property of
the test process, not of the strategies, so only that one check is suppressed: every example
still runs and every assertion still applies.
"""

from hypothesis import HealthCheck, settings

settings.register_profile("winnow", suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("winnow")
