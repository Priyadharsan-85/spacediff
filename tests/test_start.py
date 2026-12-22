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
