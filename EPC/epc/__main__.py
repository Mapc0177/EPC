"""Small public command-line interface; model imports are lazy."""
import argparse
import hashlib
import json
from pathlib import Path


def json_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description="EPC core: byte-exact windows, frozen detection and line ranking")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Inspect source windows without neural computation")
    plan.add_argument("--tokenizer", type=Path, required=True)
    plan.add_argument("--source", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    detect = commands.add_parser("detect", help="Apply frozen calibration to three native records per JSONL row")
    detect.add_argument("--model", type=Path, required=True)
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    rank = commands.add_parser("rank", help="Apply frozen line-ranking weights to exported line features")
    rank.add_argument("--weights", type=Path, required=True)
    rank.add_argument("--input", type=Path, required=True)
    rank.add_argument("--output", type=Path, required=True)
    rank.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new output path")
    if args.command == "plan":
        from .neural import load_tokenizer
        from .windows import NativeWindows
        code = args.source.read_bytes().decode("utf-8")
        data = NativeWindows(load_tokenizer(args.tokenizer)).source_plan(code)
        data["valid_lines"] = sorted(data["valid_lines"])
        data["source_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    elif args.command == "detect":
        from .evidence import F1Detector
        frozen = json.loads(args.model.read_text(encoding="utf-8"))
        detector = F1Detector(frozen.get("frozen_candidate", frozen))
        with args.output.open("x", encoding="utf-8") as stream:
            for item in json_rows(args.input):
                records = item["records"] if isinstance(item, dict) else item
                probability, prediction = detector.predict(records)
                result = dict(sample_id=records[0]["sample_id"], source_sha256=records[0]["source_sha256"],
                              probability_vulnerable=probability, prediction=prediction,
                              threshold_logit=detector.threshold, threshold_operator=">")
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    else:
        if not args.device.startswith("cuda"):
            parser.error("Neural ranking requires an explicitly selected CUDA device")
        import numpy as np
        import torch
        from .ranking import heads, orders
        head = heads(torch).to(args.device)
        with np.load(args.weights, allow_pickle=False) as archive:
            state = {key: torch.from_numpy(archive[key].copy()) for key in archive.files}
        head.load_state_dict(state, strict=True)
        head.eval()
        with args.output.open("x", encoding="utf-8") as stream:
            for item in json_rows(args.input):
                result = orders(item, head, torch, args.device)
                stream.write(json.dumps(dict(sample_id=item["sample_id"], **result), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
