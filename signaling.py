# coding: utf-8
"""Signaling server and client: the FOMM conference's, unchanged (a pure SDP/ICE relay)."""

from fomm_conference.signaling import (DEFAULT_PORT, SignalingClient,  # noqa: F401
                                       SignalingServer, main)

if __name__ == "__main__":
    main()
