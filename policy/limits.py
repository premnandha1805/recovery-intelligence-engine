"""Operational limits shared by the service guard and the offline experiment."""
from models.schemas import Action

MAX_RETRIES_PER_BILLING_CYCLE = 3
MAX_INTERVENTIONS_PER_WINDOW = 2
INTERVENTION_WINDOW_DAYS = 7
MAX_CONSECUTIVE_FAILURES = 3

RETRY_ACTIONS = frozenset({Action.RETRY, Action.RETRY_NUDGE})
