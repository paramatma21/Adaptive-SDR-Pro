# Phase 9.3 — MAC connection establishment

A deterministic point-to-point state machine establishes a session between two
configured unicast MAC addresses. It uses the Phase 9.2 packet envelope and can
be transported through the addressed Phase 7 OFDM simulation port. This milestone
does not open a USRP or modify the PHY or AI algorithms.

## Handshake

| Step | Sender | Control message | Receiver action |
| --- | --- | --- | --- |
| 1 | Initiator | REQUEST | Allocate a fresh responder nonce and choose the common PDU limit |
| 2 | Responder | RESPONSE | Validate the echoed offer and initiator nonce |
| 3 | Initiator | CONFIRM | Validate the complete transcript and establish the local responder session |
| 4 | Responder | READY | Validate the complete transcript and establish the local initiator session |

Each endpoint has an explicit role and configured peer. Each new attempt uses
a fresh nonzero 64-bit nonce from each endpoint (the nonce factory can be
injected for deterministic tests). The responder chooses the smaller of the
two local maximum PDU sizes; the minimum supported size is the handshake PDU
size. The session identifier is a 128-bit display digest derived from both
addresses, nonces and negotiated parameters. It is not an authentication token.

The 32-byte, network-order body is carried in a unicast best-effort control
packet on stream zero (68 bytes including MAC overhead):

| Field | Bytes |
| --- | --- |
| Magic ACON | 4 |
| Version 1 | 1 |
| Message kind (1–4) | 1 |
| Reserved zero | 2 |
| Initiator nonce | 8 |
| Responder nonce | 8 |
| Offered PDU bytes | 4 |
| Agreed PDU bytes | 4 |

REQUEST has zero responder nonce and agreed size. Subsequent messages echo the
entire negotiated transcript. Packet identifiers are deterministic per message
and address pair so retransmissions retain their identifiers. CRC checking and
destination admission are handled by the existing packet codec/addressed port.

## Operation and recovery

The application drives `start(now_ns)`, `on_packet(packet, now_ns)`,
`poll(now_ns)`, and `reset(now_ns)` using nondecreasing local monotonic
timestamps. Generated packets are returned to the application for transport.
A session is usable locally only in ESTABLISHED state. No sleeps or background
threads are started by the state machine.

Default retry interval: 250 ms. Default maximum attempts: five transmissions
per pending handshake message, including the initial transmission. These are
configurable and measured from packet generation, not the actual RF timestamp.
Matching duplicate messages can trigger a paced retry; retries are bounded.
An exhausted pending handshake fails explicitly and requires local reset to
start again. Wrong-address, invalid, out-of-stage and stale-transcript packets
do not advance the handshake.

If every READY is lost, the responder may consider its local session established
while the initiator fails. This is not a claim of guaranteed simultaneous
agreement over an arbitrarily lossy channel. Liveness monitoring and coordinated
disconnect/reconnection are subsequent integration work. Reset is local only.
This protocol is neither encrypted nor authenticated, and it does not yet
provide data retransmission, RF scheduling, or simultaneous-initiation handling.

## Verification

The focused tests cover the wire format, peer and transcript validation, actual
four-message OFDM transport with simulated AWGN, negotiated PDU limits, single
message loss recovery, retry exhaustion including loss of all READY messages,
fresh sessions after reset and monotonic clock validation. Run
`python -m pytest tests/test_mac_connection.py -v` from the repository root
with `src` on PYTHONPATH.
