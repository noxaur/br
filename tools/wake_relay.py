#!/usr/bin/env python3
"""Linux SSH forced command. All destinations come from a local allowlist."""
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys


def send():
    command = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    if not re.fullmatch(r"wake [a-z][a-z0-9_-]{0,31}", command):
        raise ValueError
    config = json.loads((Path.home() / ".config/br/relay.json").read_text())
    mac = bytes.fromhex(config["workers"][command.split()[1]].replace(":", "").replace("-", ""))
    if len(mac) != 6 or mac[0] & 1 or not any(mac):
        raise ValueError
    # Bind to the configured NIC's current IPv4 address, never a VPN default route.
    interface = config["interface"].encode("ascii")
    if not 0 < len(interface) < 16:
        raise ValueError
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        def address(request):
            result = fcntl.ioctl(sock, request, struct.pack("256s", interface))
            return str(ipaddress.IPv4Address(result[20:24]))

        source = address(0x8915)  # SIOCGIFADDR
        network = ipaddress.IPv4Network((source, address(0x891b)), strict=False)  # SIOCGIFNETMASK
        if network.prefixlen >= 31 or network != ipaddress.IPv4Network(config["network"]):
            raise ValueError
        sock.bind((source, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(b"\xff" * 6 + mac * 16, (str(network.broadcast_address), 9))


if __name__ == "__main__":
    try:
        send()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        sys.exit("wake denied or unavailable")
    print("sent")
