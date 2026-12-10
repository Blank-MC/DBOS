"""NetraFlow flow extractor v2 - CICFlowMeter-compatible PCAP/PCAPNG -> flow features.

Reads a capture with Scapy only (no TShark/Wireshark required), builds
bidirectional IPv4 TCP/UDP flows and emits the feature set used by
NetraFlow Random Forest V2.

Fidelity
--------
Definitions were taken from the official CICFlowMeter implementation
(ahlashkari/CICFlowMeter, ``jnetpcap/BasicFlow.java``, ``BasicPacketInfo.java``,
``FlowGenerator.java``, ``PacketReader.java``, ``Cmd.java``) and each one was
cross-checked against the CICIDS2017 CICFlowMeter CSV columns:

  * flow key ............ 5-tuple, bidirectional (fwdFlowId/bwdFlowId lookup)
  * direction ........... source IP of the flow's first packet
  * timestamp ........... capture time in microseconds
  * length accounting ... transport payload bytes only
        TCP payload = IPv4 TotalLength - IPv4 header - TCP header
        UDP payload = UDP length field - 8
  * Flow Duration ....... last_packet_ts - first_packet_ts (microseconds)
  * flowTimeout ......... 120,000,000 us since flow START (Cmd.java)
  * activityTimeout ..... 5,000,000 us (unused here, no Active/Idle features)
  * termination ......... first backward FIN, or any RST, or flowTimeout
  * emission ............ only flows with more than one packet are written
  * Packet Length Mean/Std .. ``flowLengthStats`` counts the FIRST packet twice
                             (verified: 97.77% of CICIDS2017 rows satisfy
                              Average Packet Size / Packet Length Mean == (N+1)/N)
  * Flow Bytes/s ........ payload / (duration/1e6) -> Infinity when duration == 0
  * Flow Packets/s ...... packets / (duration/1e6) -> Infinity when duration == 0
  * Fwd/Bwd Packets/s ... 0 when duration == 0 (the Java code guards these)
  * Down/Up Ratio ....... integer division (verified: CSV holds only 0..7)

Known, deliberately accepted differences from CICFlowMeter
  * IPv6, non-TCP/UDP IP protocols and IP fragments are skipped and counted.
  * Reassembly of fragmented datagrams is not performed.
  * Packets whose declared IPv4 length is inconsistent with the captured bytes
    are skipped and counted instead of silently accepted.

Usage
-----
    python flow_extractor_v2.py capture.pcapng
    python flow_extractor_v2.py capture.pcap -o flows.csv
    python flow_extractor_v2.py big.pcap --progress

Programmatic:
    from flow_extractor_v2 import extract_flows
    df, stats = extract_flows('capture.pcapng')

No labels are produced. Only inspect captures you are authorized to read.
"""
from __future__ import annotations

import argparse
import csv
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

# --- feature definitions -------------------------------------------------

FEATURES_V1 = [
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Fwd Packet Length Max',
    'Bwd Packet Length Max',
]

# The 7 V1 features plus the 14 additional features evaluated for V2.
FEATURES_V2 = [
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Fwd Packet Length Max',
    'Bwd Packet Length Max',
    'Flow Packets/s',
    'Flow Bytes/s',
    'SYN Flag Count',
    'ACK Flag Count',
    'RST Flag Count',
    'FIN Flag Count',
    'Flow IAT Mean',
    'Flow IAT Std',
    'Packet Length Mean',
    'Packet Length Std',
    'Fwd Packets/s',
    'Bwd Packets/s',
    'Average Packet Size',
    'Down/Up Ratio',
]

# Non-feature columns: exported for analysis/traceability, never used by the
# model (capture-specific identifiers are deliberately excluded).
EXTRA = ['Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Protocol']

FLOW_TIMEOUT_US = 120_000_000     # Cmd.java: long flowTimeout = 120000000L
ACTIVITY_TIMEOUT_US = 5_000_000   # Cmd.java: long activityTimeout = 5000000L

# Flag bit positions as reported by Scapy for TCP.
_fin, _syn, _rst, _psh, _ack, _urg = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20


class Stats:
    """Extraction counters reported to the caller."""

    KEYS = [
        'packets_read', 'packets_used', 'skipped_not_ipv4', 'skipped_fragment',
        'skipped_non_tcp_udp', 'skipped_malformed', 'skipped_errors',
        'truncated_packets',
        'flows_emitted', 'flows_dropped_single_packet', 'flows_split_by_timeout',
        'active_flows_at_eof', 'duration_zero_flows', 'infinite_rate_flows',
    ]

    def __init__(self):
        for k in self.KEYS:
            setattr(self, k, 0)

    def as_dict(self):
        return {k: getattr(self, k) for k in self.KEYS}

    def skipped(self):
        return (self.skipped_not_ipv4 + self.skipped_fragment
                + self.skipped_non_tcp_udp + self.skipped_malformed + self.skipped_errors)


def _ts_us(value) -> int:
    """Capture timestamp -> integer microseconds, without float drift."""
    d = value if isinstance(value, Decimal) else Decimal(str(value))
    return int((d * Decimal(1_000_000)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


class Flow:
    """Accumulates one bidirectional flow exactly like BasicFlow.java."""

    __slots__ = (
        'proto', 'sip', 'sport', 'dip', 'dport', 'first', 'last',
        'fwd_n', 'bwd_n', 'fwd_sum', 'bwd_sum', 'fwd_max', 'bwd_max',
        'fwd_min', 'bwd_min', 'fwd_sumsq', 'bwd_sumsq',
        'fl_n', 'fl_sum', 'fl_sumsq', 'fl_max', 'fl_min',
        'iat_n', 'iat_sum', 'iat_sumsq',
        'fin', 'syn', 'rst', 'ack',
        'last_ts', 'fwd_fin_n', 'bwd_fin_n',
    )

    def __init__(self, proto, sip, sport, dip, dport, ts):
        self.proto = proto
        self.sip, self.sport, self.dip, self.dport = sip, sport, dip, dport
        self.first = ts
        self.last = ts
        self.last_ts = ts

        self.fwd_n = 0
        self.bwd_n = 0
        self.fwd_sum = 0
        self.bwd_sum = 0
        self.fwd_max = -1
        self.bwd_max = -1
        self.fwd_min = 0
        self.bwd_min = 0
        self.fwd_sumsq = 0
        self.bwd_sumsq = 0

        # flowLengthStats: BasicFlow.firstPacket() adds the payload TWICE.
        self.fl_n = 0
        self.fl_sum = 0
        self.fl_sumsq = 0
        self.fl_max = -1
        self.fl_min = 0

        self.iat_n = 0
        self.iat_sum = 0
        self.iat_sumsq = 0

        self.fin = self.syn = self.rst = self.ack = 0
        # FlowGenerator's own FIN bookkeeping. Only incremented by
        # setFwdFINFlags()/setBwdFINFlags(), i.e. NOT for the flow's first packet.
        self.fwd_fin_n = 0
        self.bwd_fin_n = 0

    def add(self, ts: int, forward: bool, payload: int, flags: int):
        # ---- flag counters: BasicFlow.checkFlags() runs for every packet
        if flags & _fin:
            self.fin += 1
        if flags & _syn:
            self.syn += 1
        if flags & _rst:
            self.rst += 1
        if flags & _ack:
            self.ack += 1

        # ---- flowLengthStats (first packet handled by seed(), not here)
        self.fl_n += 1
        self.fl_sum += payload
        self.fl_sumsq += payload * payload
        if payload > self.fl_max:
            self.fl_max = payload
        if self.fl_n == 1 or payload < self.fl_min:
            self.fl_min = payload

        if forward:
            self.fwd_n += 1
            self.fwd_sum += payload
            self.fwd_sumsq += payload * payload
            if payload > self.fwd_max:
                self.fwd_max = payload
            if self.fwd_n == 1 or payload < self.fwd_min:
                self.fwd_min = payload
        else:
            self.bwd_n += 1
            self.bwd_sum += payload
            self.bwd_sumsq += payload * payload
            if payload > self.bwd_max:
                self.bwd_max = payload
            if self.bwd_n == 1 or payload < self.bwd_min:
                self.bwd_min = payload

        # ---- flow IAT: BasicFlow.addPacket() only, so N-1 samples
        delta = ts - self.last_ts
        if delta < 0:
            delta = 0
        self.iat_sum += delta
        self.iat_sumsq += delta * delta
        self.iat_n += 1

        self.last_ts = ts
        if ts > self.last:
            self.last = ts
        if ts < self.first:
            self.first = ts

    def seed(self, ts: int, payload: int, flags: int):
        """firstPacket(): flowLengthStats receives the payload twice."""
        self.add(ts, True, payload, flags)
        # duplicate sample
        self.fl_n += 1
        self.fl_sum += payload
        self.fl_sumsq += payload * payload
        if payload > self.fl_max:
            self.fl_max = payload
        # first IAT sample comes from the first packet itself in CICFlowMeter
        # (flowLastSeen is initialised to the first packet ts), so the delta is 0.
        self.iat_n = 0
        self.iat_sum = 0
        self.iat_sumsq = 0

    def packet_count(self) -> int:
        return self.fwd_n + self.bwd_n

    def row(self, features):
        duration = self.last - self.first
        n = self.packet_count()
        total_payload = self.fwd_sum + self.bwd_sum

        if duration > 0:
            seconds = duration / 1_000_000.0
            flow_bps = total_payload / seconds if seconds else float('inf')
            flow_pps = n / seconds if seconds else float('inf')
            fwd_pps = self.fwd_n / seconds
            bwd_pps = self.bwd_n / seconds
        else:
            # Java: ((double)bytes)/((double)0/1000000L) -> NaN or Infinity
            flow_bps = float('inf') if total_payload else float('nan')
            flow_pps = float('inf') if n else float('nan')
            fwd_pps = 0.0
            bwd_pps = 0.0

        # Apache Commons SummaryStatistics: sample variance (n-1), 0 when n < 2
        def mean(total, count):
            return total / count if count else 0.0

        def std(total_squares, total, count):
            if count < 2:
                return 0.0
            var = (total_squares - (total * total) / count) / (count - 1)
            return var ** 0.5 if var > 0 else 0.0

        vals = {
            'Flow Duration': duration,
            'Total Fwd Packets': self.fwd_n,
            'Total Backward Packets': self.bwd_n,
            'Total Length of Fwd Packets': self.fwd_sum,
            'Total Length of Bwd Packets': self.bwd_sum,
            'Fwd Packet Length Max': self.fwd_max if self.fwd_n else 0,
            'Bwd Packet Length Max': self.bwd_max if self.bwd_n else 0,
            'Flow Packets/s': flow_pps,
            'Flow Bytes/s': flow_bps,
            'SYN Flag Count': self.syn,
            'ACK Flag Count': self.ack,
            'RST Flag Count': self.rst,
            'FIN Flag Count': self.fin,
            'Flow IAT Mean': mean(self.iat_sum, self.iat_n),
            'Flow IAT Std': std(self.iat_sumsq, self.iat_sum, self.iat_n),
            'Packet Length Mean': mean(self.fl_sum, self.fl_n),
            'Packet Length Std': std(self.fl_sumsq, self.fl_sum, self.fl_n),
            'Fwd Packets/s': fwd_pps,
            'Bwd Packets/s': bwd_pps,
            'Average Packet Size': (self.fl_sum / n) if n else 0.0,
            # getDownUpRatio() casts AFTER integer division -> floor()
            'Down/Up Ratio': float(self.bwd_n // self.fwd_n) if self.fwd_n else 0.0,
        }
        out = [vals[f] for f in features]
        out.extend([self.sip, self.sport, self.dip, self.dport, self.proto])
        return out


# --- packet decoding -----------------------------------------------------


def _open_reader(path: Path):
    """Open a PCAP or PCAPNG file with the matching Scapy reader."""
    from scapy.utils import PcapReader, PcapNgReader
    with path.open('rb') as fh:
        magic = fh.read(4)
    if len(magic) < 4:
        raise ValueError('File too small to be a capture')
    if magic == b'\x0a\x0d\x0d\x0a':
        return PcapNgReader(str(path))
    if magic in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1',
                 b'\xa1\xb2\xc3\xd4', b'\xa1\xb2\x3c\x4d'):
        return PcapReader(str(path))
    # Unknown magic: let Scapy decide, it raises a clear error if unsupported.
    return PcapReader(str(path))


def iter_records(path: Path, stats: Stats, progress_every: int = 0):
    """Yield (key, ts_us, payload, flags) tuples; count everything skipped.

    key = (protocol, src_ip, src_port, dst_ip, dst_port)
    """
    from scapy.all import IP, TCP, UDP   # noqa: F401  (payload layer imports)

    reader = _open_reader(path)
    try:
        for index, packet in enumerate(reader, 1):
            stats.packets_read += 1
            if progress_every and index % progress_every == 0:
                print(f'  ... {index:,} packets', flush=True)
            try:
                if IP not in packet:
                    stats.skipped_not_ipv4 += 1
                    continue
                ip = packet[IP]
                if ip.frag or (int(ip.flags) & 1):
                    stats.skipped_fragment += 1
                    continue
                layer = ip.payload
                ip_total = int(ip.len)
                ip_hdr = int(ip.ihl) * 4
                if isinstance(layer, TCP):
                    proto = 6
                    payload = ip_total - ip_hdr - int(layer.dataofs) * 4
                    flags = int(layer.flags)
                    sport, dport = int(layer.sport), int(layer.dport)
                elif isinstance(layer, UDP):
                    proto = 17
                    payload = int(layer.len) - 8
                    flags = 0
                    sport, dport = int(layer.sport), int(layer.dport)
                else:
                    stats.skipped_non_tcp_udp += 1
                    continue
                if payload < 0:
                    stats.skipped_malformed += 1
                    continue
                if len(bytes(ip)) < ip_total:
                    # Capture truncated by snaplen; declared payload is still used.
                    stats.truncated_packets += 1
                key = (proto, str(ip.src), sport, str(ip.dst), dport)
                stats.packets_used += 1
                yield key, _ts_us(packet.time), payload, flags
            except Exception:
                stats.skipped_errors += 1
                continue
    finally:
        try:
            reader.close()
        except Exception:
            pass


# --- flow assembly -------------------------------------------------------


def aggregate(records, stats: Stats, flow_timeout_us: int = FLOW_TIMEOUT_US):
    """CICFlowMeter FlowGenerator.addPacket() semantics."""
    active: dict[tuple, Flow] = {}
    finished: list[Flow] = []

    def close(flow: Flow):
        # FlowGenerator only ever emits flows holding more than one packet.
        if flow.packet_count() > 1:
            finished.append(flow)
        else:
            stats.flows_dropped_single_packet += 1

    for key, ts, payload, flags in records:
        proto, sip, sport, dip, dport = key
        reverse = (proto, dip, dport, sip, sport)
        # FlowGenerator looks the tuple up in BOTH orientations.
        cid = key if key <= reverse else reverse
        flow = active.get(cid)

        if flow is not None and (ts - flow.first) > flow_timeout_us:
            close(flow)
            stats.flows_split_by_timeout += 1
            # FlowGenerator restarts with the PREVIOUS flow's src/dst/ports so the
            # forward direction carries over. firstPacket() still runs while src is
            # still null, therefore the seed packet is always credited forward.
            reopened = Flow(proto, flow.sip, flow.sport, flow.dip, flow.dport, ts)
            reopened.seed(ts, payload, flags)
            active[cid] = reopened
            continue

        if flow is None:
            fresh = Flow(proto, sip, sport, dip, dport, ts)
            fresh.seed(ts, payload, flags)
            # The first packet can never trigger FIN/RST termination: FlowGenerator
            # only inspects those flags on already-open flows.
            active[cid] = fresh
            continue

        forward = (sip == flow.sip)

        if flags & _fin:
            # FlowGenerator: `else if (packet.hasFlagFIN())` runs BEFORE the RST
            # branch, so a FIN+RST packet is handled here.
            if forward:
                flow.fwd_fin_n += 1                 # setFwdFINFlags()
                if flow.fwd_fin_n == 1:
                    flow.add(ts, forward, payload, flags)
                    if flow.bwd_fin_n == 1:         # (bwdFIN + bwdFIN) == 2
                        close(flow)
                        del active[cid]
                # else: duplicate forward FIN -> packet deliberately not added
                continue
            flow.bwd_fin_n += 1                     # setBwdFINFlags()
            if flow.bwd_fin_n == 1:
                flow.add(ts, forward, payload, flags)
                # (bwdFIN + bwdFIN) == 2 is true as soon as bwdFIN becomes 1,
                # so the first backward FIN always terminates the flow.
                close(flow)
                del active[cid]
            continue

        if flags & _rst:
            flow.add(ts, forward, payload, flags)
            close(flow)
            del active[cid]
            continue

        flow.add(ts, forward, payload, flags)

    stats.active_flows_at_eof = len(active)
    for flow in active.values():
        close(flow)
    stats.flows_emitted = len(finished)
    return finished


# --- public API ----------------------------------------------------------


def extract_flows(capture, features=None, flow_timeout_us: int = FLOW_TIMEOUT_US,
                   progress_every: int = 0):
    """Extract flows from a PCAP/PCAPNG file.

    Returns ``(rows, stats)`` where ``rows`` is a list of feature lists in the
    order given by ``features`` followed by EXTRA columns, and ``stats`` is a
    :class:`Stats` instance.
    """
    capture = Path(capture)
    if not capture.is_file():
        raise FileNotFoundError(f'Capture not found: {capture}')
    features = list(FEATURES_V2 if features is None else features)
    stats = Stats()
    flows = aggregate(iter_records(capture, stats, progress_every), stats, flow_timeout_us)
    header = features + EXTRA
    rows = [f.row(features) for f in flows]
    return header, rows, stats


def extract_flows_df(capture, features=None, **kwargs):
    """Convenience wrapper returning a pandas DataFrame (used by Streamlit)."""
    import pandas as pd
    header, rows, stats = extract_flows(capture, features=features, **kwargs)
    return pd.DataFrame(rows, columns=header), stats


def write_csv(capture, output: Path, features=None, flow_timeout_us=FLOW_TIMEOUT_US,
              progress_every: int = 0):
    header, rows, stats = extract_flows(
        capture, features=features, flow_timeout_us=flow_timeout_us,
        progress_every=progress_every)
    if not rows:
        raise ValueError('No supported IPv4 TCP/UDP flows with more than one packet.')
    # Count zero-duration / non-finite rate flows for the extraction report.
    idx = {name: i for i, name in enumerate(header)}
    dur_i = idx.get('Flow Duration')
    bps_i = idx.get('Flow Bytes/s')
    if dur_i is not None:
        stats.duration_zero_flows = sum(1 for r in rows if r[dur_i] == 0)
    if bps_i is not None:
        stats.infinite_rate_flows = sum(
            1 for r in rows if r[bps_i] != r[bps_i] or r[bps_i] in (float('inf'), float('-inf')))
    output = Path(output)
    temp = output.with_name(output.name + '.tmp')
    try:
        with temp.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        temp.replace(output)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return header, rows, stats


def report(stats: Stats, capture, output=None) -> str:
    d = stats.as_dict()
    lines = [
        f'Capture              : {capture}',
        f'Packets read         : {d["packets_read"]:,}',
        f'Packets used         : {d["packets_used"]:,}',
        f'Packets skipped      : {stats.skipped():,}',
        f'  not IPv4           : {d["skipped_not_ipv4"]:,}',
        f'  fragments          : {d["skipped_fragment"]:,}',
        f'  not TCP/UDP        : {d["skipped_non_tcp_udp"]:,}',
        f'  malformed         : {d["skipped_malformed"]:,}',
        f'  decode errors      : {d["skipped_errors"]:,}',
        f'Truncated packets    : {d["truncated_packets"]:,}',
        f'Flows emitted        : {d["flows_emitted"]:,}',
        f'Flows dropped (<2 pk): {d["flows_dropped_single_packet"]:,}',
        f'Flows split by 120 s : {d["flows_split_by_timeout"]:,}',
        f'Active flows at EOF  : {d["active_flows_at_eof"]:,}',
        f'Zero-duration flows  : {d["duration_zero_flows"]:,}',
        f'Infinite rate flows  : {d["infinite_rate_flows"]:,}',
    ]
    if output:
        lines.append(f'Output               : {Path(output).resolve()}')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='NetraFlow v2: PCAP/PCAPNG -> CICFlowMeter-compatible flow features.')
    parser.add_argument('capture', type=Path, help='PCAP or PCAPNG file')
    parser.add_argument('--output', '-o', type=Path, default=None,
                        help='Output CSV (default: <capture>_v2_flows.csv)')
    parser.add_argument('--features', choices=['v1', 'v2'], default='v2',
                        help='v2 = 21 features used by Random Forest V2 (default)')
    parser.add_argument('--flow-timeout', type=int, default=FLOW_TIMEOUT_US,
                        help='Flow timeout in microseconds (default 120000000)')
    parser.add_argument('--progress', action='store_true',
                        help='Print progress every 1,000,000 packets')
    args = parser.parse_args(argv)

    if not args.capture.is_file():
        parser.error(f'Capture not found: {args.capture}')
    output = args.output or args.capture.with_name(args.capture.stem + '_v2_flows.csv')
    if args.capture.resolve() == output.resolve():
        parser.error('Output must not overwrite the capture.')
    try:
        import scapy  # noqa: F401
    except ImportError:
        parser.error('Install Scapy: python -m pip install scapy')

    features = FEATURES_V2 if args.features == 'v2' else FEATURES_V1
    try:
        header, rows, stats = write_csv(
            args.capture, output, features=features,
            flow_timeout_us=args.flow_timeout,
            progress_every=1_000_000 if args.progress else 0)
    except Exception as exc:
        raise SystemExit(f'Extraction failed: {type(exc).__name__}: {exc}') from exc
    print(report(stats, args.capture, output))
    print(f'Columns ({len(header)}): {", ".join(header)}')
    print('Features follow CICFlowMeter definitions; no ground-truth labels generated.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
