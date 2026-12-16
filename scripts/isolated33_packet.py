"""Show one sealed system/user pair and record the first reply. No other study input."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

ROOT = Path("results/solo17")


def main():
    code = sys.argv[1]
    if len(code) != 3 or not code.isascii() or not code.isdigit() or not 1 <= int(code) <= 297:
        raise ValueError("Invalid packet")
    packet = ROOT/"in"/(code+".json")
    binary = packet.read_bytes()
    key = hashlib.sha256(binary).hexdigest()
    ticket = key[:12]
    dest = ROOT/"out"/(code+".json")
    if dest.exists():
        raise FileExistsError("A response is already sealed")
    if len(sys.argv) == 2:
        msg = json.loads(binary)
        with (ROOT/"opened"/(code+".jsonl")).open("a") as fp:
            print(json.dumps([time.time_ns(),key]), file=fp)
        print("Judge only this single packet. Save your sole original JSON response using this shell command, replacing the placeholder:")
        print(f"results/solo17/j {code} {ticket} <<'ENDJSON'\n<one JSON object>\nENDJSON")
        print("Then report only done. No other readings, no other agents or network.")
        for entry in msg:
            print("----- "+entry["role"]+" -----")
            print(entry["content"])
    elif len(sys.argv)==3 and sys.argv[2]==ticket:
        answer=sys.stdin.read()
        if not answer.strip() or not (ROOT/"opened"/(code+".jsonl")).exists():
            raise ValueError("Missing reading or reply")
        receipt=dict(packet=key, task="i"+code, reply=answer, submitted=time.time_ns())
        with dest.open("x") as f:
            json.dump(receipt,f,ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        print("sealed")
    else:
        raise ValueError("Wrong ticket")


if __name__=="__main__":
    main()
