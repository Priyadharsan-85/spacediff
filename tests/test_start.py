"""start.py: what it runs, and that only the viewer is opened to the network."""
import socket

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
