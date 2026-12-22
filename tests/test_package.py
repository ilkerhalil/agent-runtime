import io
import tarfile

import pytest
from fakes import CATALOG, catalog_digest

from agent_box import package

AGENTS = sorted(p.parent for p in CATALOG.glob("agents/*/agent.yaml"))


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.name)
def test_digest_and_archive_of_the_catalog_are_accepted(path) -> None:
    digest = catalog_digest.package_digest(path)
    files = package.read_archive(catalog_digest.package_archive(path), digest)

    assert package.digest_entries(files) == digest
    assert "agent.yaml" in files


def test_digest_follows_the_contract() -> None:
    # A fixed vector: sha256 of "a\0<sha256 of 'x'>\nb/c\0<sha256 of ''>\n".
    entries = {"b/c": b"", "a": b"x"}
    expected = catalog_digest.digest_entries(list(entries.items()))

    assert package.digest_entries(entries) == expected
    assert expected.startswith("sha256:") and len(expected) == 71


def archive(*members: tarfile.TarInfo) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for member in members:
            tar.addfile(member, io.BytesIO(b"x" * member.size) if member.isreg() else None)
    return buffer.getvalue()


def entry(name: str, type_: bytes = tarfile.REGTYPE, size: int = 1) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = type_
    info.size = size if type_ == tarfile.REGTYPE else 0
    info.linkname = "/etc/passwd"
    return info


@pytest.mark.parametrize(
    "members",
    [
        [entry("/etc/passwd")],
        [entry("../x")],
        [entry("a/../../x")],
        [entry("./a")],
        [entry("link", tarfile.SYMTYPE)],
        [entry("link", tarfile.LNKTYPE)],
        [entry("dev", tarfile.CHRTYPE)],
        [entry("dir", tarfile.DIRTYPE)],
        [entry("a"), entry("a")],
        # Outside the digest, so it could carry code that was never checked.
        [entry("__pycache__/agent.cpython-312.pyc")],
    ],
)
def test_unsafe_entries_are_refused(members) -> None:
    digest = package.digest_entries({m.name: b"x" for m in members})
    with pytest.raises(package.PackageError) as error:
        package.read_archive(archive(*members), digest)
    assert error.value.code == "package_unsafe"


def test_a_bomb_is_refused() -> None:
    data = archive(entry("big", size=package.MAX_UNPACKED_BYTES + 1))
    with pytest.raises(package.PackageError) as error:
        package.read_archive(data, "sha256:" + "0" * 64)
    assert error.value.code == "package_too_large"


def test_rubbish_is_refused() -> None:
    with pytest.raises(package.PackageError) as error:
        package.read_archive(b"not a tar", "sha256:" + "0" * 64)
    assert error.value.code == "package_unreadable"
