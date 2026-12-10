"""NetraFlow experimental offline PCAP/PCAPNG -> seven RF flow features.
Uses bidirectional IPv4 TCP/UDP flows, first packet as forward direction,
transport payload bytes, 120 s maximum duration, and approximate TCP closure.
This is NOT an exact reproduction of the CICIDS2017 CICFlowMeter version.
No labels are generated. Only process captures you are authorized to inspect.
"""
import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

FEATURES = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Max', 'Bwd Packet Length Max',
]
EXTRA = ['Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Protocol']
TIMEOUT_US = 120_000_000


@dataclass
class Flow:
    forward: tuple
    first: int
    last: int
    counts: list = field(default_factory=lambda: [0, 0])
    totals: list = field(default_factory=lambda: [0, 0])
    maxima: list = field(default_factory=lambda: [0, 0])
    fins: set = field(default_factory=set)

    def add(self, key, time_us, size, flags):
        direction = 0 if key == self.forward else 1
        self.last = max(self.last, time_us)
        self.first = min(self.first, time_us)
        self.counts[direction] += 1
        self.totals[direction] += size
        self.maxima[direction] = max(self.maxima[direction], size)
        if flags & 1:
            self.fins.add(direction)
        return bool(flags & 4) or len(self.fins) == 2

    def row(self):
        proto, src, sport, dst, dport = self.forward
        return [self.last - self.first, *self.counts, *self.totals, *self.maxima,
                src, sport, dst, dport, proto]


def aggregate(records, writer):
    active = {}
    count = 0
    for key, time_us, size, flags in records:
        proto, src, sport, dst, dport = key
        reverse = (proto, dst, dport, src, sport)
        canonical = min(key, reverse)
        flow = active.get(canonical)
        # Approximate segmentation: max flow age, or a fresh TCP SYN on a used tuple.
        if flow is not None and (time_us - flow.first > TIMEOUT_US or
                (proto == 6 and flags & 2 and not flags & 16 and sum(flow.counts) > 1)):
            writer.writerow(flow.row())
            count += 1
            del active[canonical]
            flow = None
        if flow is None:
            flow = active[canonical] = Flow(key, time_us, time_us)
        if flow.add(key, time_us, size, flags):
            writer.writerow(flow.row())
            count += 1
            del active[canonical]
    for flow in active.values():
        writer.writerow(flow.row())
        count += 1
    return count


def records_from_capture(path, counters):
    from scapy.all import IP, TCP, UDP, PcapReader
    with PcapReader(str(path)) as reader:
        for packet in reader:
            counters['read'] += 1
            if IP not in packet:
                continue
            ip = packet[IP]
            if ip.frag or int(ip.flags) & 1:
                continue  # no fragment reassembly
            layer = ip.payload
            if isinstance(layer, TCP):
                proto = 6
                size = int(ip.len) - int(ip.ihl) * 4 - int(layer.dataofs) * 4
                flags = int(layer.flags)
            elif isinstance(layer, UDP):
                proto = 17
                size = int(layer.len) - 8
                flags = 0
            else:
                continue
            if size < 0 or size > len(bytes(layer.payload)) or len(bytes(ip)) < int(ip.len):
                continue  # incomplete or malformed capture
            key = (proto, str(ip.src), int(layer.sport), str(ip.dst), int(layer.dport))
            counters['used'] += 1
            yield key, int(round(packet.time * 1_000_000)), size, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output', '-o', type=Path,
                        default=Path('outputs') / 'captured_flows.csv')
    args = parser.parse_args()
    if not args.capture.is_file():
        parser.error(f'Capture not found: {args.capture}')
    if args.capture.resolve() == args.output.resolve():
        parser.error('Output must not overwrite capture.')
    try:
        import scapy
    except ImportError:
        parser.error('Install Scapy: python -m pip install scapy')
    counters = {'read': 0, 'used': 0}
    temp = args.output.with_name(args.output.name + '.tmp')
    try:
        with temp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(FEATURES + EXTRA)
            count = aggregate(records_from_capture(args.capture, counters), writer)
        if not count:
            raise ValueError('No supported IPv4 TCP/UDP flows. Check the capture.')
        temp.replace(args.output)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise SystemExit(f'Extraction failed: {exc}') from exc
    print(f"Packets read: {counters['read']:,}")
    print(f"Packets used: {counters['used']:,}")
    print(f"Packets skipped: {counters['read'] - counters['used']:,}")
    print(f'Flows extracted: {count:,}')
    print(f'Output: {args.output.resolve()}')
    print('Experimental features; not validated against CICFlowMeter. No ground truth labels.')


if __name__ == '__main__':
    main()
