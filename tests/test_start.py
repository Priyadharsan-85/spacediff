"""start.py: what it runs, and that only the viewer is opened to the network."""
import socket
import subprocess

import pytest

import start


def test_only_the_viewer_is_opened_to_the_network():
    shared, local = start.commands(local=False), start.commands(local=True)
    assert "--host" in shared["viewer"][0] and "--host" not in local["viewer"][0]
    assert "--host" not in shared["API"][0]


def test_a_port_in_use_is_noticed():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert start.port_taken(port)
    assert not start.port_taken(port)


def test_no_network_gives_no_address(monkeypatch):
    def refuse(self, addr):
        raise OSError("unreachable")
    monkeypatch.setattr(socket, "socket", type("S", (socket.socket,), {"connect": refuse}))
    assert start.lan_ip() is None


def test_the_phone_gets_the_built_page_not_the_development_server():
    # the development server reloads the page when the phone opens its camera, and the video is lost
    assert "preview" in start.commands(local=False)["viewer"][0]


def test_packages_are_installed_again_after_the_lock_file_changed(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(start, "VIEWER", tmp_path)
    (tmp_path / "package-lock.json").touch()
    assert start.packages_outdated()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / ".package-lock.json").touch()
    os.utime(tmp_path / "package-lock.json", (1, 1))
    assert not start.packages_outdated()
    os.utime(tmp_path / "node_modules" / ".package-lock.json", (0, 0))
    assert start.packages_outdated()


@pytest.fixture
def copies(tmp_path, monkeypatch):
    """An online version, somebody's copy of it, and a function that publishes one more change."""
    def git(folder, *args):
        subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True)

    online, copy = tmp_path / "online", tmp_path / "copy"
    (online / "pipeline").mkdir(parents=True)
    git(online, "init", "-q")

    def publish(text):
        (online / "pipeline" / "notes.txt").write_text(text)
        git(online, "add", ".")
        git(online, "commit", "-qm", text)

    publish("first")
    git(tmp_path, "clone", "-q", str(online), str(copy))
    monkeypatch.setattr(start, "HERE", copy / "pipeline")
    return copy, publish


def test_a_newer_version_is_noticed(copies):
    copy, publish = copies
    assert start.updates() == 0
    publish("second")
    publish("third")
    assert start.updates() == 2


def test_a_folder_that_is_no_git_copy_has_no_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "HERE", tmp_path / "pipeline")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "pipeline").mkdir()
    assert start.updates() == 0


@pytest.mark.parametrize("changed_here, text", [(False, "second"), (True, "mine")])
def test_update_gets_the_new_version_but_never_overwrites_your_changes(copies, monkeypatch, capsys, changed_here, text):
    copy, publish = copies
    publish("second")
    notes = copy / "pipeline" / "notes.txt"
    if changed_here:
        notes.write_text("mine")
    monkeypatch.setattr(start.shutil, "which", lambda name: None)
    (copy / "pipeline" / "start.py").write_text("import sys; sys.exit(7 if sys.argv[1:] == ['--local'] else 1)")
    assert start.update_and_restart(["--local"]) == 7  # the new start.py ran, with the same options
    assert notes.read_text() == text
    assert ("could not update" in capsys.readouterr().out) == changed_here
