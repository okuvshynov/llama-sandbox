#!/usr/bin/env python3
"""A TCP port carried over a unix socket, for scripts/attempt.sh: the sandbox has no network,
and the one address it may reach (the server) is passed in as a socket file.

    attempt_proxy.py serve  SOCKET HOST PORT    outside: connections to SOCKET go to HOST:PORT
    attempt_proxy.py listen PORT SOCKET         inside: connections to 127.0.0.1:PORT go to SOCKET
"""
import os
import socket
import sys
import threading


def pump(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d:
                break
            b.sendall(d)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == 'serve':
        if os.path.exists(a[1]):
            os.unlink(a[1])
        srv = socket.socket(socket.AF_UNIX)
        srv.bind(a[1])

        def out():
            return socket.create_connection((a[2], int(a[3])))
    elif len(a) == 3 and a[0] == 'listen':
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', int(a[1])))

        def out():
            s = socket.socket(socket.AF_UNIX)
            s.connect(a[2])
            return s
    else:
        sys.exit(__doc__)
    srv.listen(16)
    print('ready', flush=True)
    while True:
        c, _ = srv.accept()
        try:
            o = out()
        except OSError as e:
            print('attempt_proxy: %s' % e, file=sys.stderr, flush=True)
            c.close()
            continue
        threading.Thread(target=pump, args=(c, o), daemon=True).start()
        threading.Thread(target=pump, args=(o, c), daemon=True).start()


if __name__ == '__main__':
    main()
