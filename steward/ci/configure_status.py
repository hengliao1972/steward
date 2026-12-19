"""Install the repository's status or model credential from a private, interactive SSH terminal."""

import argparse
import getpass
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepseek", action="store_true", help="Install the optional validation API key")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not os.isatty(sys.stderr.fileno()):
        raise SystemExit("Connect over SSH with a terminal. Do not pipe credentials.")
    if args.deepseek:
        service, name, prompt = "steward-ci-extensions", "deepseek-key", "DeepSeek API key"
    else:
        service, name = "steward-ci-report", "status-token"
        prompt = "GitHub token for hengliao1972/steward (Commit statuses: write)"
    token = getpass.getpass(prompt + ": ")
    if not token.isascii() or not token.isprintable() or " " in token or len(token) < 20:
        raise SystemExit("Invalid credential format. The existing file is unchanged.")
    path = Path("/etc/steward-ci") / name
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("x", encoding="ascii") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(token)
        staged.replace(path)
    subprocess.run(["systemctl", "restart", service + ".service"], check=True)
    print(f"Credential installed. Verify the next PR status and the {service} journal.")


if __name__ == "__main__":
    main()
