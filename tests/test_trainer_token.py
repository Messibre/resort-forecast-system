import subprocess
import sys
from pathlib import Path

import jwt
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_trainer_token.py"
SECRET = "test-secret-with-at-least-32-characters"


def run(secret, *args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args], env={"SUPABASE_JWT_SECRET": secret}, capture_output=True, text=True
    )


def test_token_is_valid_and_ends():
    done = run(SECRET, "--days", "30")
    claims = jwt.decode(done.stdout.strip(), SECRET, algorithms=["HS256"])
    assert claims["role"] == "trainer" and claims["exp"] - claims["iat"] == 30 * 86400
    assert SECRET not in done.stdout + done.stderr


@pytest.mark.parametrize(("secret", "days"), [("short", "30"), (SECRET, "0"), (SECRET, "9999")])
def test_bad_input_makes_no_token(secret, days):
    done = run(secret, "--days", days)
    assert done.returncode == 1 and done.stdout == ""
