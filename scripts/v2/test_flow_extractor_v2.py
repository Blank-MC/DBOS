"""Validation tests for flow_extractor_v2 against the official CICFlowMeter spec.

Every expectation below is computed by hand from BasicFlow.java /
FlowGenerator.java / Cmd.java and cross-checked against the behaviour observed
in the CICIDS2017 CICFlowMeter CSV columns.

Run: python test_flow_extractor_v2.py
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import math
import sys
import tempfile

from scapy.all import IP, TCP, UDP, Raw, wrpcap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_extractor_v2 import (  # noqa: E402
    FEATURES_V2, extract_flows, FLOW_TIMEOUT_US,
)

FAILURES: list[str] = []
CHECKS = 0


def check(name, got, want, tol=1e-6):
    global CHECKS
    CHECKS += 1
    if isinstance(want, float) and isinstance(got, (int, float)):
        g, w = float(got), float(want)
        if g == w or (math.isnan(g) and math.isnan(w)):
            return  # exact match, including +/- inf (inf - inf is nan!)
        if got is None or not abs(g - w) <= tol:
            FAILURES.append(f'{name}: got {got!r}, expected {want!r}')
    elif got != want:
        FAILURES.append(f'{name}: got {got!r}, expected {want!r}')


def pkt(t_us, src, dst, sport, dport, flags, payload=0, proto='tcp'):
    """Build a packet with an exact microsecond timestamp."""
    if proto == 'tcp':
        layer = TCP(sport=sport, dport=dport, flags=flags)
    else:
        layer = UDP(sport=sport, dport=dport)
    body = Raw(b'A' * payload) if payload else b''
    p = IP(src=src, dst=dst) / layer / body
    p.time = Decimal(t_us) / Decimal(1_000_000)
    return p


def run(packets, name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f'{name}.pcap'
        wrpcap(str(path), packets, nano=False)
        header, rows, stats = extract_flows(path, features=FEATURES_V2)
    return dict(zip(header, rows[0])) if rows else None, rows, stats


def test_basic_tcp_flow():
    """Reference flow worked out directly from BasicFlow.java."""
    packets = [
        pkt(0,       '10.0.0.1', '10.0.0.2', 1000, 80, 'S', 0),
        pkt(100,     '10.0.0.2', '10.0.0.1', 80, 1000, 'SA', 0),
        pkt(200,     '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),
        pkt(1000,    '10.0.0.1', '10.0.0.2', 1000, 80, 'PA', 100),
        pkt(2000,    '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
        pkt(3000,    '10.0.0.2', '10.0.0.1', 80, 1000, 'FA', 0),
    ]
    f, rows, stats = run(packets, 'basic')
    check('basic: one flow', len(rows), 1)
    if f is None:
        return
    check('duration (us)', f['Flow Duration'], 3000)
    check('fwd packets', f['Total Fwd Packets'], 3)
    check('bwd packets', f['Total Backward Packets'], 3)
    check('fwd payload sum', f['Total Length of Fwd Packets'], 100)
    check('bwd payload sum', f['Total Length of Bwd Packets'], 0)
    check('fwd payload max', f['Fwd Packet Length Max'], 100)
    check('bwd payload max', f['Bwd Packet Length Max'], 0)
    check('flow packets/s', f['Flow Packets/s'], 6 / 0.003)
    check('flow bytes/s', f['Flow Bytes/s'], 100 / 0.003)
    check('fwd packets/s', f['Fwd Packets/s'], 3 / 0.003)
    check('bwd packets/s', f['Bwd Packets/s'], 3 / 0.003)
    check('SYN count', f['SYN Flag Count'], 2)
    check('ACK count', f['ACK Flag Count'], 5)
    check('RST count', f['RST Flag Count'], 0)
    check('FIN count', f['FIN Flag Count'], 1)

    # flowIAT has N-1 = 5 samples: 100, 100, 800, 1000, 1000
    iats = [100, 100, 800, 1000, 1000]
    mean = sum(iats) / len(iats)
    var = (sum(x * x for x in iats) - sum(iats) ** 2 / len(iats)) / (len(iats) - 1)
    check('Flow IAT Mean', f['Flow IAT Mean'], mean)
    check('Flow IAT Std (sample, ddof=1)', f['Flow IAT Std'], math.sqrt(var))

    # flowLengthStats counts the FIRST packet twice -> 7 samples, sum 100
    check('Packet Length Mean (first packet duplicated)',
          f['Packet Length Mean'], 100 / 7)
    check('Average Packet Size (= sum / N)', f['Average Packet Size'], 100 / 6)
    check('Down/Up Ratio is integer division', f['Down/Up Ratio'], 1.0)


def test_zero_duration():
    """duration == 0 -> Java returns Infinity for the two rate features."""
    packets = [
        pkt(0, '10.0.0.1', '10.0.0.2', 1111, 80, 'S', 0),
        pkt(0, '10.0.0.2', '10.0.0.1', 80, 1111, 'SA', 0),
    ]
    f, rows, stats = run(packets, 'zerodur')
    check('zero-duration: one flow', len(rows), 1)
    if f is None:
        return
    check('duration', f['Flow Duration'], 0)
    # Java: ((double)0 bytes) / ((double)0/1000000L) -> 0.0/0.0 = NaN
    check('Flow Bytes/s = NaN (0/0, zero payload)', f['Flow Bytes/s'], float('nan'))
    check('Flow Packets/s = +inf (2/0)', f['Flow Packets/s'], float('inf'))
    # The Java code guards these with `duration > 0` and returns 0.
    check('Fwd Packets/s = 0', f['Fwd Packets/s'], 0.0)
    check('Bwd Packets/s = 0', f['Bwd Packets/s'], 0.0)


def test_single_packet_dropped():
    """FlowGenerator only emits flows with packetCount() > 1."""
    packets = [
        pkt(0, '10.0.0.1', '10.0.0.9', 5555, 53, 0, 0, 'udp'),
        pkt(500, '10.0.0.1', '10.0.0.8', 5556, 53, 0, 0, 'udp'),
    ]
    f, rows, stats = run(packets, 'single')
    check('single-packet flows dropped', len(rows), 0)
    check('drop counter', stats.flows_dropped_single_packet, 2)


def test_backward_fin_closes():
    """First backward-direction FIN terminates the flow immediately."""
    packets = [
        pkt(0,    '10.0.0.1', '10.0.0.2', 1000, 80, 'S', 0),
        pkt(100,  '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),   # fwd, keeps open
        pkt(200,  '10.0.0.2', '10.0.0.1', 80, 1000, 'FA', 0),  # bwd FIN -> close
        pkt(300,  '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),   # belongs to a new flow
        pkt(400,  '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
    ]
    f, rows, stats = run(packets, 'bfin')
    check('first flow packet count', int(f['Total Fwd Packets']) + int(f['Total Backward Packets']), 3)
    check('first flow duration', f['Flow Duration'], 200)
    # trailing ACK pair forms a second flow
    check('second flow exists', len(rows), 2)


def test_forward_fin_keeps_open():
    """A forward FIN must NOT close the flow (Java condition tests bwdFIN)."""
    packets = [
        pkt(0,    '10.0.0.1', '10.0.0.2', 1000, 80, 'S', 0),
        pkt(100,  '10.0.0.1', '10.0.0.2', 1000, 80, 'FA', 0),  # fwd FIN: keep open
        pkt(200,  '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
        pkt(300,  '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
    ]
    f, rows, stats = run(packets, 'ffin')
    check('flow stayed open', len(rows), 1)
    check('packet count', int(f['Total Fwd Packets']) + int(f['Total Backward Packets']), 4)


def test_rst_closes():
    packets = [
        pkt(0,    '10.0.0.1', '10.0.0.2', 1000, 80, 'S', 0),
        pkt(100,  '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),
        pkt(200,  '10.0.0.2', '10.0.0.1', 80, 1000, 'R', 0),   # RST closes
        pkt(300,  '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),
        pkt(400,  '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
    ]
    f, rows, stats = run(packets, 'rst')
    check('RST closed the flow', len(rows), 2)
    check('first flow packets', int(f['Total Fwd Packets']) + int(f['Total Backward Packets']), 3)
    check('RST flag counted', f['RST Flag Count'], 1)


def test_flow_timeout_120s():
    """flowTimeout = 120,000,000 us measured from flow START."""
    packets = [
        pkt(0, '10.0.0.1', '10.0.0.2', 1000, 80, 'S', 0),
        pkt(100, '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
        # next packet is 120.001 s after the flow started -> split
        pkt(FLOW_TIMEOUT_US + 1000, '10.0.0.1', '10.0.0.2', 1000, 80, 'A', 0),
        pkt(FLOW_TIMEOUT_US + 1100, '10.0.0.2', '10.0.0.1', 80, 1000, 'A', 0),
    ]
    f, rows, stats = run(packets, 'timeout')
    check('flow split by 120 s timeout', stats.flows_split_by_timeout, 1)
    check('two flows emitted', len(rows), 2)
    check('first flow duration <= 120 s', int(f['Flow Duration']) <= FLOW_TIMEOUT_US, True)


def test_udp_features():
    packets = [
        pkt(0,    '10.0.0.1', '10.0.0.2', 40000, 53, 0, 40, 'udp'),
        pkt(500,  '10.0.0.2', '10.0.0.1', 53, 40000, 0, 120, 'udp'),
    ]
    f, rows, stats = run(packets, 'udp')
    check('udp flow emitted', len(rows), 1)
    if f is None:
        return
    check('udp fwd payload', f['Total Length of Fwd Packets'], 40)
    check('udp bwd payload', f['Total Length of Bwd Packets'], 120)
    # UDP carries no TCP flags
    check('udp SYN count', f['SYN Flag Count'], 0)
    check('udp ACK count', f['ACK Flag Count'], 0)
    check('udp FIN count', f['FIN Flag Count'], 0)


def test_direction_is_first_packet_source():
    """Forward direction is fixed by the first packet's source IP."""
    packets = [
        pkt(0,    '10.0.0.7', '10.0.0.1', 9999, 80, 'S', 0),
        pkt(100,  '10.0.0.7', '10.0.0.1', 9999, 80, 'PA', 30),
        pkt(200,  '10.0.0.1', '10.0.0.7', 80, 9999, 'A', 0),
        pkt(300,  '10.0.0.7', '10.0.0.1', 9999, 80, 'PA', 70),
    ]
    f, rows, stats = run(packets, 'dir')
    check('one flow', len(rows), 1)
    if f is None:
        return
    check('fwd packets (initiator)', f['Total Fwd Packets'], 3)
    check('bwd packets (responder)', f['Total Backward Packets'], 1)
    check('fwd payload', f['Total Length of Fwd Packets'], 100)
    check('bwd payload', f['Total Length of Bwd Packets'], 0)


def test_feature_column_order():
    check('FEATURES_V2 length', len(FEATURES_V2), 21)
    check('first seven unchanged', FEATURES_V2[:7], [
        'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
        'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
        'Fwd Packet Length Max', 'Bwd Packet Length Max'])


def main():
    for fn in (
        test_feature_column_order,
        test_basic_tcp_flow,
        test_zero_duration,
        test_single_packet_dropped,
        test_backward_fin_closes,
        test_forward_fin_keeps_open,
        test_rst_closes,
        test_flow_timeout_120s,
        test_udp_features,
        test_direction_is_first_packet_source,
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f'{fn.__name__} raised {type(exc).__name__}: {exc}')
        print(f'ran {fn.__name__}', flush=True)

    print(f'\n{CHECKS} assertions, {len(FAILURES)} failures')
    for f in FAILURES:
        print('  FAIL', f)
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
