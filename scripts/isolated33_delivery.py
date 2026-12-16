"""Audit display losses separately. Never overwrite an original packet, receipt or verdict."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path("results/solo17")
DEST = ROOT / "delivery"
# Reader reports, collected without access to the votes. 096 missed the end of line 241.
GAPS = {"096": "partial line 241", "109": 323, "132": 14, "141": 12, "147": 287,
        "188": 290, "222": 10, "229": 497, "251": 300}


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def chunks(messages):
    system, user = messages
    text = user["content"]
    split = text.index("], [", len(text)//2) + 3
    return "----- system -----\n" + system["content"] + "\n----- user -----\n" + text[:split], text[split:]


def coverage():
    from scripts import isolated33 as trial
    multi, long_single = [], []
    manifest = json.loads((ROOT / "freeze.json").read_bytes())
    parts, first = {}, {}
    for key, item in manifest["schedule"].items():
        src = ROOT/"in"/(key+".json")
        receipt = ROOT/"opened"/(key+".jsonl")
        if len(receipt.read_text().splitlines()) > 1:
            multi.append(key)
        elif src.stat().st_size > 46000:
            long_single.append(key)
        first[key] = trial.sha(ROOT/"out"/(key+".json"))
        if key in GAPS:
            bits = chunks(json.loads(src.read_bytes()))
            trial.require(all(len(chunk.encode()) < 30000 for chunk in bits), "Chunk too long")
            parts[key] = [fingerprint(b.encode()) for b in bits]
    trial.require(len(first) == 297 and len(multi) == 106 and len(long_single) == 20 and
                  set(GAPS) <= set(multi + long_single), "Wrong transport audit population")
    return dict(first=first, packets=trial.sha(ROOT/"freeze.json"), reader=trial.sha(__file__),
                audit=dict(multiple=multi, single_over_46000_bytes=long_single,
                           additional=trial.read(ROOT/"coverage_spot.json")["reported_full"] + ["149","164"],
                           source="reader reports after submission, no ratings requested",
                           gaps=GAPS, units="approximate tokens as reported unless otherwise indicated"),
                parts=parts, policy="Retain all first responses. Separately analyze the full delivery panel using "
                "one new isolated reader for each reported gap, selected before scoring.")


def serve(code, action):
    if code not in GAPS or (DEST/(code+".json")).exists():
        raise ValueError("Invalid or answered ticket")
    freeze = json.loads((DEST/"coverage.json").read_bytes())
    src = (ROOT/"in"/(code+".json")).read_bytes()
    bits = chunks(json.loads(src))
    stamps = [fingerprint(b.encode()) for b in bits]
    if stamps != freeze["parts"][code]:
        raise ValueError("Input changed")
    logfile = DEST/(code+".jsonl")
    reads = [json.loads(line) for line in logfile.read_text().splitlines()] if logfile.exists() else []
    ticket = fingerprint(src)[:12]
    if action in ("1", "2") and int(action) == len(reads)+1:
        index = int(action)-1
        with logfile.open("a") as fp:
            print(json.dumps([time.time_ns(), stamps[index]]), file=fp)
        if not index:
            print("Judge one packet only. Read both continuous parts before responding. No other data or tools.")
            print(f"Save your only original reply using results/solo17/k {code} {ticket} <<'ENDJSON'\n"
                  "<one JSON object>\nENDJSON\nReturn only done.")
        print(bits[index], end="")
    elif action == ticket and [s for t,s in reads] == stamps:
        text = sys.stdin.read()
        if not text.strip():
            raise ValueError("Missing judgment")
        with (DEST/(code+".json")).open("x") as file:
            json.dump(dict(task="d"+code, packet=fingerprint(src), readings=reads,
                           reply=text, submitted=time.time_ns()), file, ensure_ascii=False)
        print("sealed")
    else:
        raise ValueError("Part or ticket out of order")


def main():
    if sys.argv[1:] == ["prepare"]:
        from scripts import isolated33 as trial
        DEST.mkdir(exist_ok=True)
        trial.write(DEST/"coverage.json", coverage())
        launcher = ROOT/"k"
        launcher.write_text(trial.LAUNCHER.replace("isolated33_packet.py","isolated33_delivery.py"))
        launcher.chmod(0o700)
        print(trial.sha(DEST/"coverage.json"), sorted(GAPS))
    else:
        serve(*sys.argv[1:])


if __name__ == "__main__":
    main()
