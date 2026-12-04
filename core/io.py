# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import json


def load_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(file, record):
    file.write(json.dumps(record) + "\n")
    file.flush()
