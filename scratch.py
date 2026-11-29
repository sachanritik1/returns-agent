from pathlib import Path
from returns_agent.models import load_order, load_policy, OrderLoadError, PolicyLoadError

try:
    policy = load_policy(Path("tests/fixtures/policy.json"))
    print(policy.categories["apparel"].opened_allowed_actions)
except PolicyLoadError as e:
    print("caught:", e, "| cause:", type(e.__cause__).__name__)



