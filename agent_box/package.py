"""Fetch, unpack and verify an agent package. Shared by the box and the controller.

The digest is the one defined in CONTRACTS.md (the same as agent-catalog/catalog_kit/digest.py).
"""

import hashlib
import io
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import yaml
from platform_contracts import ContractError, validate

MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_UNPACKED_BYTES = 32 * 1024 * 1024
MAX_FILES = 500


class PackageError(Exception):
    """The package cannot be used; `code` is safe to report."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def digest_entries(entries: dict[str, bytes]) -> str:
    lines = "".join(
        f"{name}\0{hashlib.sha256(data).hexdigest()}\n" for name, data in sorted(entries.items())
    )
    return "sha256:" + hashlib.sha256(lines.encode("utf-8")).hexdigest()


def package_ref(digest: str) -> str:
    return f"packages/{digest.removeprefix('sha256:')}.tar.gz"


def fetch(url: str, token: str | None) -> bytes:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with httpx.stream("GET", url, headers=headers, timeout=30) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_bytes():
                data += chunk
                if len(data) > MAX_ARCHIVE_BYTES:
                    raise PackageError("package_too_large", "the archive is too large")
    except httpx.HTTPError as exc:
        raise PackageError("package_unavailable", "the package cannot be downloaded") from exc
    return bytes(data)


def _safe_name(name: str) -> bool:
    path = PurePosixPath(name)
    # str(path) != name rejects "./a", "a//b" and "a/"; __pycache__ is outside the digest.
    return (
        str(path) == name
        and not path.is_absolute()
        and ".." not in path.parts
        and "__pycache__" not in path.parts
    )


def read_archive(data: bytes, digest: str) -> dict[str, bytes]:
    """Files of the archive, only if every entry is a plain file and the digest matches."""
    files: dict[str, bytes] = {}
    size = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                if not member.isreg() or not _safe_name(member.name) or member.name in files:
                    raise PackageError("package_unsafe", "the archive has a forbidden entry")
                size += member.size
                if size > MAX_UNPACKED_BYTES or len(files) >= MAX_FILES:
                    raise PackageError("package_too_large", "the package is too large")
                content = archive.extractfile(member)
                assert content is not None
                files[member.name] = content.read()
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise PackageError("package_unreadable", "the archive cannot be read") from exc
    if digest_entries(files) != digest:
        raise PackageError("package_digest_mismatch", "the package does not match its digest")
    return files


def read_spec(files: dict[str, bytes], tenant: str, agent: str, version: str) -> dict[str, Any]:
    """agent.yaml, only if it is valid and names the agent that was asked for."""
    try:
        spec = yaml.safe_load(files["agent.yaml"])
        validate("agent-package", spec)
    except (KeyError, yaml.YAMLError, ContractError) as exc:
        raise PackageError("package_invalid", "agent.yaml is missing or invalid") from exc
    if (spec["tenant"], spec["agent"], spec["version"]) != (tenant, agent, version):
        raise PackageError("package_mismatch", "agent.yaml names another agent or version")
    result: dict[str, Any] = spec
    return result


def unpack(files: dict[str, bytes], target: Path) -> None:
    for name, content in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
