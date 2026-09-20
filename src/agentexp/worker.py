"""Private process entry point; invoke the public CLI for normal use."""
import argparse
import asyncio
import os

# Inspect otherwise searches parent directories for .env. Credentials must be
# deliberately supplied to this independent worker, not inherited from the app.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from .engine import run_attempt
from .storage import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    asyncio.run(run_attempt(Store(args.root), args.attempt))


if __name__ == "__main__":
    main()
