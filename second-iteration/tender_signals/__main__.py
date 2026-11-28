"""Command line for the second-iteration tender evidence pipeline."""

import argparse
from datetime import timedelta
import json
from pathlib import Path

import joblib

from .data import audit, build_dataset, call_events, day, load_sources, read_config, resolve, save_index, source_paths, string_hash, write_json
from .encoding import build_encodings
from .evaluate import evaluate, live_bags, prepare_runtime, score_as_of
from .model import fit_models, runtime_settings
from .summarize import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=Path("config.yaml"))
    cmds = parser.add_subparsers(dest="action", required=True)
    for verb in ("audit", "prepare", "train", "evaluate"):
        cmds.add_parser(verb, parents=[common])
    score = cmds.add_parser("score", parents=[common])
    score.add_argument("--as-of", required=True)
    score.add_argument("--category", help="Return one supported CPV group.")
    score.add_argument("--buyer", help="Return one namespaced buyer key.")
    score.add_argument("--refresh-config", type=Path,
                       help="Read a newer local snapshot, retaining the trained model, CPVs and encoder.")
    summarizer = cmds.add_parser("summarize", parents=[common])
    summarizer.add_argument("--alerts", type=Path, required=True)
    summarizer.add_argument("--with-provider", action="store_true")
    summarizer.add_argument("--output", type=Path, help="Write drafts to a separate JSONL file.")
    summarizer.add_argument("--artifact-dir", type=Path,
                            help="Resolve quote IDs against a refreshed scoring snapshot.")
    args = parser.parse_args()
    cfg = read_config(args.config)
    out = cfg["_output"]
    try:
        if args.action in {"audit", "prepare"}:
            data = build_dataset(cfg)
            summary = audit(data, out)
            if args.action == "prepare":
                save_index(data, out)
                enc = build_encodings(data, cfg)
                summary["passages"] = len(enc.chunks)
            result = {key: summary[key] for key in ("splits", "attachment_eligibility")}
            result["supported_categories"] = len(data.categories)
        else:
            artifact_dir = getattr(args, "artifact_dir", None) or out
            data = joblib.load(artifact_dir / "panel.joblib")
            archive = json.loads((artifact_dir / "encoding-audit.json").read_text())
            if archive["encoder_revision"] != cfg["encoder"]["revision"]:
                raise ValueError("The configured encoder revision differs from the prepared passages.")
            enc = prepare_runtime(joblib.load(artifact_dir / "encoded.joblib"))
            if args.action == "train":
                bundle = fit_models(data, enc, cfg)
                result = {"checkpoint": str(out / "checkpoint.joblib"),
                          "sha256": bundle["checkpoint_sha256"], "categories": len(data.categories),
                          "alert_threshold": bundle["alert_threshold"]}
            elif args.action == "summarize":
                result = summarize(data, enc, cfg, args.alerts, args.with_provider, args.output)
            else:
                bundle = joblib.load(out / "checkpoint.joblib")
                digest = string_hash(out / "checkpoint.joblib")
                if bundle["dataset_hashes"] != data.manifest["hashes"] or bundle["category_ids"] != data.categories:
                    raise ValueError("The prepared snapshot and trained checkpoint differ.")
                if bundle["runtime_settings"] != runtime_settings(cfg):
                    raise ValueError("Scoring settings differ from the frozen checkpoint. Prepare and retrain for an altered design.")
                if args.action == "evaluate":
                    result = evaluate(data, enc, bundle, cfg, digest)
                else:
                    cutoff = day(args.as_of)
                    resolved = day(cfg["examples"]["validation"][1]) + timedelta(days=cfg["examples"]["horizon_days"])
                    if cutoff <= resolved:
                        raise ValueError(f"Use a forecast origin after validation outcomes resolve on {resolved}.")
                    if args.refresh_config:
                        data, enc, cfg = refresh(data, cfg, args.refresh_config, cutoff)
                    if cutoff > day(cfg["coverage"]["end"]):
                        raise ValueError("The as-of date exceeds the configured source snapshot coverage.")
                    result = score_as_of(data, enc, bundle, cfg, cutoff.toordinal(), digest, args.category, args.buyer)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


def refresh(data, cfg, config_path, cutoff):
    newer = read_config(config_path)
    paths = dict(zip(("notices", "documents"), source_paths(newer), strict=True))
    hashes = {key: string_hash(path) for key, path in paths.items()}
    expected = newer["dataset"].get("expected_hashes", {})
    if not newer.get("synthetic") and set(expected) != set(hashes):
        raise ValueError("Pin both input hashes before refreshing a real snapshot.")
    if any(hashes[key] != value for key, value in expected.items()):
        raise ValueError("Refreshed inputs differ from the configured snapshot fingerprints.")
    if cutoff > day(newer["coverage"]["end"]):
        raise ValueError("The refreshed snapshot does not cover the requested date.")
    notices, documents, counts, docs, _ = load_sources(newer)
    data.notices, data.documents = notices, documents
    data.events = call_events(notices, counts)
    cache = cfg["_output"] / "embeddings.sqlite"
    cfg = {**cfg, "coverage": newer["coverage"], "_output": cfg["_output"] / f"refreshed-{cutoff}"}
    cfg["_output"].mkdir(parents=True, exist_ok=True)
    bags, design = live_bags(data, cutoff.toordinal(), cfg)
    if not bags or not any(bag["notices"] for bag in bags):
        raise ValueError("No dated notice evidence in the refreshed cohort.")
    data.bags, data.features, data.matches = bags, design, {}
    data.targets = data.targets[:0]
    enc = build_encodings(data, cfg, include_replay_sources=False, cache_path=cache)
    joblib.dump(data, cfg["_output"] / "panel.joblib", compress=2)
    write_json(cfg["_output"] / "refresh-manifest.json", {"data_revision": newer["dataset"]["revision"],
               "snapshot_hashes": hashes, "source_counts": counts, "document_counts": docs})
    return data, prepare_runtime(enc), cfg


if __name__ == "__main__":
    main()
