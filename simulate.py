"""wifi-sensing-kit simulator / mock packet generator.

Sends synthetic CSI and vitals UDP packets to 127.0.0.1:5005 matching
the configuration in config.yaml, allowing you to run and test the complete
system (dashboards, room map, movement training) without physical ESP32 boards.
"""
import math
import random
import socket
import struct
import time

CSI_MAGIC = 0xC5110001
VITALS_MAGIC = 0xC5110002
TX_FLAG = 0x80

ROUTER_MAC = "aa:bb:cc:dd:ee:00"
BOARDS = [
    {"id": 1, "mac": "aa:bb:cc:dd:ee:01"},
    {"id": 2, "mac": "aa:bb:cc:dd:ee:02"},
    {"id": 3, "mac": "aa:bb:cc:dd:ee:03"},
]

def mac_bytes(mac_str):
    return bytes.fromhex(mac_str.replace(":", ""))

def build_csi_packet(receiver_id, transmitter_mac, seq, t_offset=0.0):
    # Base amplitude curve across 64 subcarriers
    iq_data = bytearray()
    base_freq = 2.0 * math.pi * 0.5
    for i in range(64):
        # Create subtle, realistic phase and amplitude variations
        val = 18.0 + 5.0 * math.sin(i * 0.15 + t_offset) + random.uniform(-1.5, 1.5)
        phase = (i * 0.2 + t_offset * 1.5) % (2 * math.pi)
        im = int(round(val * math.sin(phase)))
        re = int(round(val * math.cos(phase)))
        im = max(-127, min(127, im))
        re = max(-127, min(127, re))
        iq_data.append(im & 0xFF)
        iq_data.append(re & 0xFF)

    # 20-byte header
    hdr = struct.pack(
        "<IBBHIIbbBB",
        CSI_MAGIC,
        receiver_id,
        1,       # nant
        64,      # n_sc
        2412,    # freq
        seq,     # seq
        -48 + random.randint(-2, 2), # rssi
        -92,     # noise
        0,       # byte 18
        TX_FLAG, # byte 19: tagged transmitter MAC flag
    )

    return hdr + bytes(iq_data) + mac_bytes(transmitter_mac)

def build_vitals_packet(node_id):
    # 32-byte vitals packet:
    # nid (uint8), flags (uint8): 1 (presence) | 4 (motion), br (uint16): 1600 (16.0 bpm)
    # n_persons at byte 13
    # motion (float32 at 16), presence (float32 at 20)
    flags = 1 | 4
    br = 1620
    buf = bytearray(32)
    struct.pack_into("<IBBH", buf, 0, VITALS_MAGIC, node_id, flags, br)
    buf[13] = 1 # 1 person
    struct.pack_into("<ff", buf, 16, 0.15 + random.uniform(-0.02, 0.05), 0.92)
    return bytes(buf)

def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = ("127.0.0.1", 5005)
    seq = 0
    start_time = time.time()
    last_vitals = 0

    print("Simulated ESP32 nodes streaming to 127.0.0.1:5005... (Ctrl+C to stop)")
    while True:
        now = time.time()
        elapsed = now - start_time
        seq = (seq + 1) & 0xFFFFFFFF

        # Send router -> board packets (R>1, R>2, R>3)
        for b in BOARDS:
            pkt = build_csi_packet(b["id"], ROUTER_MAC, seq, t_offset=elapsed + b["id"] * 1.2)
            sock.sendto(pkt, dest)

        # Send board -> board packets (1>2, 2>3, 3>1, etc.)
        for src in BOARDS:
            for dst in BOARDS:
                if src["id"] != dst["id"]:
                    pkt = build_csi_packet(dst["id"], src["mac"], seq, t_offset=elapsed * 0.8 + src["id"])
                    sock.sendto(pkt, dest)

        # Periodically send vitals (~1 Hz)
        if now - last_vitals >= 1.0:
            for b in BOARDS:
                sock.sendto(build_vitals_packet(b["id"]), dest)
            last_vitals = now

        # Stream at ~25 Hz per link
        time.sleep(0.04)

if __name__ == "__main__":
    main()
