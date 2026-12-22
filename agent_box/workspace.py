"""The code workspace of an agent with a `repo:<owner>/<repo>` data scope: a shallow clone,
written back to the run's own branch. The box holds no git credential: it talks to the gateway,
and the git server refuses every other ref (deploy/git/pre-receive)."""

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from .guard import BoxError

SCOPE = "repo:"
# Owner and name, each a plain path segment: they become part of the gateway URL.
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
TIMEOUT = 120


def repo_of(scopes: Sequence[str]) -> str | None:
    names = [scope.removeprefix(SCOPE) for scope in scopes if scope.startswith(SCOPE)]
    if not names:
        return None
    if len(names) > 1 or not REPO.fullmatch(names[0]):
        raise BoxError("workspace_invalid", "an agent works on one repository")
    return names[0]


class Workspace:
    def __init__(
        self,
        url: str,
        path: Path,
        run_id: str,
        agent: str,
        headers: Callable[[], dict[str, str]],
    ) -> None:
        self.url = url
        self.path = path
        self.branch = f"agent/{run_id}"
        self.agent = agent
        self.headers = headers
        self._base = ""

    def _git(self, code: str, *args: str) -> str:
        # Read now: the grant in the headers is renewed during a long run.
        config = [("core.hooksPath", os.devnull)]
        config += [(f"http.{self.url}.extraHeader", f"{k}: {v}") for k, v in self.headers().items()]
        env = os.environ | {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": self.agent,
            "GIT_AUTHOR_EMAIL": f"{self.agent}@agents.invalid",
            "GIT_COMMITTER_NAME": self.agent,
            "GIT_COMMITTER_EMAIL": f"{self.agent}@agents.invalid",
            "GIT_CONFIG_COUNT": str(len(config)),
        }
        for i, (key, value) in enumerate(config):
            env |= {f"GIT_CONFIG_KEY_{i}": key, f"GIT_CONFIG_VALUE_{i}": value}
        try:
            done = subprocess.run(
                ["git", *args], env=env, capture_output=True, text=True, timeout=TIMEOUT, check=True
            )
        except (OSError, subprocess.SubprocessError):
            # git's output can quote file content; only the code is reported.
            raise BoxError(code, f"git {args[0]} failed") from None
        return done.stdout.strip()

    def clone(self) -> None:
        """A paused run finds what it pushed before the pause."""
        code = "workspace_unavailable"
        ref = f"refs/heads/{self.branch}"
        resumed = bool(self._git(code, "ls-remote", self.url, ref))
        branch = ["--branch", self.branch] if resumed else []
        self._git(code, "clone", "--depth", "1", *branch, self.url, str(self.path))
        if not resumed:
            self._git(code, "-C", str(self.path), "checkout", "-b", self.branch)
        self._base = self._git(code, "-C", str(self.path), "rev-parse", "HEAD")

    def publish(self) -> None:
        """Commit what is left and push, if the run changed anything."""
        code, here = "workspace_push_failed", ["-C", str(self.path)]
        self._git(code, *here, "add", "--all")
        if self._git(code, *here, "status", "--porcelain"):
            self._git(code, *here, "commit", "-m", f"{self.agent}: {self.branch}")
        if self._git(code, *here, "rev-parse", "HEAD") != self._base:
            self._git(code, *here, "push", self.url, f"HEAD:refs/heads/{self.branch}")
            self._base = self._git(code, *here, "rev-parse", "HEAD")
