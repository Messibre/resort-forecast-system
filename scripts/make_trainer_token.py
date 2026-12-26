"""Make TRAINER_TOKEN, the training job's own database login.

Reads SUPABASE_JWT_SECRET from the environment. Prints only the token, so it can be piped into a secret store:
    python scripts/make_trainer_token.py --days 90 | gh secret set TRAINER_TOKEN
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time


def _part(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def make_token(secret: str, days: int, now: int | None = None) -> str:
    if len(secret) < 32:
        raise ValueError("SUPABASE_JWT_SECRET is missing or too short.")
    if not 1 <= days <= 365:
        raise ValueError("--days must be from 1 to 365.")
    issued = int(time.time()) if now is None else now
    claims = {"role": "trainer", "iss": "gezana-training", "iat": issued, "exp": issued + days * 86400}
    head = _part(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = f"{head}.{_part(json.dumps(claims).encode())}"
    return f"{body}.{_part(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Make the training job's database token.")
    parser.add_argument("--days", type=int, default=90, help="days until it stops working (default 90, at most 365)")
    days = parser.parse_args().days
    try:
        token = make_token(os.environ.get("SUPABASE_JWT_SECRET", "").strip(), days)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(token)
    end = time.strftime("%Y-%m-%d", time.gmtime(time.time() + days * 86400))
    print(f"This token works until {end}. Keep it secret and make a new one before that day.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
