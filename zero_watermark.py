"""Register an image without rewriting it, then resolve a query against the registry."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from archive_replay import decode, exact_replays, store_original
from derivation_receipts import (
    check_receipt_file, digest_bytes, key_id, make_receipt, private_key_from_pem,
    public_bytes, public_key_from_pem, publish_bundle, read_receipt_file, render, verify_receipt,
)
from round2 import SSCD
from watermark import sha256
from watermark_core import (
    ARRAYS, PROFILE_SETTINGS, Index, Policy, Registration, estimate_geometry, fingerprint_windows,
    pack, payload, prepare_registration, raw_pixels, record_identity, source_pixels, tied_leaders,
    unpack, verify,
)

SCHEMA = 1


class Catalog:
    def __init__(self, path, read_only=False):
        uri = path.resolve().as_uri() + ("?mode=ro" if read_only else "?mode=rwc")
        self.db = sqlite3.connect(uri, uri=True)
        if not read_only:
            with self.db:
                self.db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY CHECK(id=1), json TEXT NOT NULL)")
                self.db.execute("""CREATE TABLE IF NOT EXISTS registrations (
                    asset_id TEXT NOT NULL, version TEXT NOT NULL, file_sha256 TEXT NOT NULL,
                    arrays BLOB NOT NULL, PRIMARY KEY (asset_id, version))""")
                self.db.execute("CREATE INDEX IF NOT EXISTS original_sha256 ON registrations(file_sha256)")
                self.db.execute("""CREATE TABLE IF NOT EXISTS trusted_signers (
                    key_id TEXT PRIMARY KEY, issuer TEXT NOT NULL, public_key BLOB NOT NULL)""")

    def close(self):
        self.db.close()

    def policy(self):
        row = self.db.execute("SELECT json FROM configuration WHERE id=1").fetchone()
        if row is None:
            raise ValueError("The registry has no configured registrations.")
        settings = json.loads(row[0])
        if settings.pop("schema") != SCHEMA:
            raise ValueError("Incompatible registration schema.")
        return Policy(**settings)

    def add(self, record, policy):
        settings = json.dumps({"schema": SCHEMA, **asdict(policy)}, sort_keys=True)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT OR IGNORE INTO configuration VALUES (1, ?)", (settings,))
            if self.policy() != policy:
                raise ValueError("Encoder, profile or threshold does not match the existing registry.")
            current = self.db.execute(
                "SELECT file_sha256 FROM registrations WHERE asset_id=? AND version=?", record.key
            ).fetchone()
            if current:
                if current[0] != record.file_sha256:
                    raise ValueError("This asset ID and version are already registered to different source bytes.")
                return "already_registered"
            self.db.execute("INSERT INTO registrations VALUES (?, ?, ?, ?)",
                            (*record.key, record.file_sha256, pack(record)))
        return "registered"

    def records(self):
        entries = self.db.execute(
            "SELECT asset_id,version,file_sha256,arrays FROM registrations ORDER BY asset_id,version"
        )
        return [unpack(*row) for row in entries]

    def identities_by_digest(self, digest):
        rows = self.db.execute(
            "SELECT asset_id,version,file_sha256 FROM registrations WHERE file_sha256=? "
            "ORDER BY asset_id,version", (digest,))
        return [record_identity(*row) for row in rows]

    def identity(self, asset_id, version):
        row = self.db.execute(
            "SELECT asset_id,version,file_sha256 FROM registrations WHERE asset_id=? AND version=?",
            (asset_id, version),
        ).fetchone()
        return record_identity(*row) if row else None

    def trust_signer(self, issuer, public_key):
        fingerprint, raw = key_id(public_key), public_bytes(public_key)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO trusted_signers VALUES (?, ?, ?)",
                            (fingerprint, issuer, raw))
            if self.trusted_signer(fingerprint) != (issuer, raw):
                raise ValueError("This key already has a different issuer label in the registry.")
        return fingerprint

    def trusted_signer(self, fingerprint):
        # A registry created before receipts became available has no trust table.
        exists = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trusted_signers'"
        ).fetchone()
        if not exists:
            return None
        return self.db.execute(
            "SELECT issuer,public_key FROM trusted_signers WHERE key_id=?", (fingerprint,)
        ).fetchone()


def check_registry_path(db, image):
    if db.resolve() == image.resolve() or db.exists() and db.samefile(image):
        raise ValueError("Use an independent filename for the registry and the source image.")


def query_catalog(catalog, image, digest, model, model_hash, device, receipt=None,
                  archive=None, query_bytes=None):
    exact = catalog.identities_by_digest(digest)
    original, receipt_info = check_receipt_file(catalog, receipt, digest) if receipt else (None, None)
    receipt_details = {"receipt": receipt_info} if receipt_info and not original else {}
    if original:
        others = [item for item in exact if item != original]
        if others:
            return dict(status="candidate_review", match=None, candidates=[original, *others],
                        evidence={"kind": "conflicting_origin_evidence", "receipt": receipt_info})
        return dict(status="confirmed", match=original, candidates=[original], evidence=receipt_info)
    if len(exact) == 1:
        return dict(status="confirmed", match=exact[0], candidates=exact,
                    evidence={"kind": "original_sha256", **receipt_details})
    if exact:
        return dict(status="candidate_review", match=None, candidates=exact,
                    evidence={"kind": "duplicate_original_sha256", **receipt_details})
    if not model and archive is None:
        return dict(status="no_match", match=None, candidates=[],
                    evidence={"kind": "provenance_only", **receipt_details})

    records = catalog.records()
    if not records:
        return dict(status="no_match", match=None, candidates=[],
                    evidence={"kind": "empty_registry", **receipt_details})
    leaders = []
    if model:
        policy = catalog.policy()
        if policy.model_sha256 != (model_hash or sha256(model)):
            raise ValueError("The index uses another SSCD checkpoint.")
        encoder = SSCD(model, device, 16)
        scores, ranking = Index(records).rank(encoder([image]))
        leaders = ranking[0]
    if archive is not None:
        if not archive.is_dir() or query_bytes is None:
            raise ValueError("Archive replay requires an accessible archive directory and query bytes.")
        hits, diagnostics = exact_replays(archive, records, image, query_bytes, leaders)
        if hits or not model:
            candidates = [record_identity(*records[i].key, records[i].file_sha256) for i in hits]
            return dict(status="candidate_review" if hits else "no_match", match=None,
                        candidates=candidates, evidence={"kind": "archive_pixel_replay",
                                                           **diagnostics, **receipt_details})
        receipt_details["archive_replay"] = diagnostics
    peak = float(scores[0, leaders[0]])
    if tied_leaders(scores[0], leaders):
        ids = [record_identity(*records[i].key, records[i].file_sha256)
               for i in leaders if scores[0, i] == peak]
        return dict(status="candidate_review", match=None, candidates=ids,
                    evidence={"kind": "tied_retrieval", "retrieval_score": peak,
                              **receipt_details})
    record = records[leaders[0]]
    evidence = verify(record, image, policy)
    accepted = evidence["status"] == "accept"
    candidate = [record_identity(*record.key, record.file_sha256)] if accepted else []
    return dict(status="candidate_review" if accepted else "no_match",
                match=None, candidates=candidate,
                evidence={**evidence, "kind": "pixel_verification", "retrieval_score": peak,
                          **receipt_details})


def derive(args, image, digest):
    check_registry_path(args.db, args.signing_key)
    key = private_key_from_pem(args.signing_key)
    catalog = Catalog(args.db, read_only=True)
    try:
        source = catalog.identity(args.asset_id, args.version)
        parent = read_receipt_file(args.parent_receipt) if args.parent_receipt else None
        if args.parent_receipt:
            verified, _ = verify_receipt(catalog, parent, digest)
            if source != verified:
                raise ValueError("The input receipt must trace to the requested original ID and version.")
        elif source is None or source["original_sha256"] != digest:
            raise ValueError("The source file must match the registered original ID and version.")
        if not catalog.trusted_signer(key_id(key.public_key())):
            raise ValueError("The signing key must be enrolled in the registry before derivation.")
    finally:
        catalog.close()
    ext, data, operations = render(image, crop=args.crop, scale=args.scale, rotate=args.rotate,
                                   format=args.format, quality=args.jpeg_quality)
    receipt = make_receipt(key, source, data, operations, parent=parent)
    image_path, receipt_path = publish_bundle(args.output_dir, ext, data, receipt)
    return dict(status="derived", image=str(image_path), receipt=str(receipt_path),
                original=source, derived_sha256=digest_bytes(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    sub = parser.add_subparsers(dest="command", required=True)
    register = sub.add_parser("register")
    register.add_argument("image", type=Path)
    register.add_argument("--asset-id", required=True)
    register.add_argument("--version", required=True)
    register.add_argument("--profile", choices=PROFILE_SETTINGS, default="baseline")
    register.add_argument("--threshold", type=float, default=59/63)
    query = sub.add_parser("query")
    query.add_argument("image", type=Path)
    query.add_argument("--receipt", type=Path)
    query.add_argument("--archive", type=Path)
    archive_cmd = sub.add_parser("archive-original")
    archive_cmd.add_argument("image", type=Path)
    archive_cmd.add_argument("directory", type=Path)
    archive_cmd.add_argument("--asset-id", required=True)
    archive_cmd.add_argument("--version", required=True)
    authorize = sub.add_parser("trust-key")
    authorize.add_argument("public_key", type=Path)
    authorize.add_argument("--issuer", required=True)
    export = sub.add_parser("derive")
    export.add_argument("image", type=Path)
    export.add_argument("output_dir", type=Path)
    export.add_argument("--asset-id", required=True)
    export.add_argument("--version", required=True)
    export.add_argument("--signing-key", type=Path, required=True)
    export.add_argument("--parent-receipt", type=Path)
    export.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    export.add_argument("--scale", type=float, default=1.0)
    export.add_argument("--rotate", type=float, default=0.0)
    export.add_argument("--format", choices=("png", "jpeg"), default="png")
    export.add_argument("--jpeg-quality", type=int)
    args = parser.parse_args()
    if args.command == "trust-key":
        if not args.issuer.strip():
            parser.error("Provide a nonempty issuer label.")
        check_registry_path(args.db, args.public_key)
        public_key = public_key_from_pem(args.public_key)
        args.db.parent.mkdir(parents=True, exist_ok=True)
        catalog = Catalog(args.db)
        try:
            fingerprint = catalog.trust_signer(args.issuer, public_key)
        finally:
            catalog.close()
        print(json.dumps(dict(status="issuer_trusted", issuer=args.issuer, key_id=fingerprint),
                         ensure_ascii=False, indent=2))
        return
    cv2.setNumThreads(2)
    cv2.setRNGSeed(123)
    import torch
    torch.set_num_threads(4)
    check_registry_path(args.db, args.image)
    if args.model:
        check_registry_path(args.db, args.model)
    data = args.image.read_bytes()
    image, digest = source_pixels(data, args.image), digest_bytes(data)
    if args.command == "register":
        if args.model is None:
            parser.error("Registration requires --model.")
        if not args.asset_id.strip() or not args.version.strip() or not 0 <= args.threshold < 1:
            parser.error("Provide a nonempty asset/version and a threshold in [0,1).")
        model_hash = sha256(args.model)
        policy = Policy.from_profile(args.profile, args.threshold, model_hash)
        encoder = SSCD(args.model, args.device, 16)
        record = prepare_registration(image, (args.asset_id, args.version), digest, policy, encoder)
        args.db.parent.mkdir(parents=True, exist_ok=True)
        catalog = Catalog(args.db)
        try:
            status = catalog.add(record, policy)
        finally:
            catalog.close()
        result = dict(status=status, asset_id=record.asset_id, version=record.version,
                      original_sha256=record.file_sha256, registered_windows=len(record.regions))
    elif args.command == "derive":
        result = derive(args, image, digest)
    elif args.command == "archive-original":
        catalog = Catalog(args.db, read_only=True)
        try:
            original = catalog.identity(args.asset_id, args.version)
        finally:
            catalog.close()
        if original is None or original["original_sha256"] != digest:
            raise ValueError("The archive source must match the registered ID and version.")
        status = store_original(args.directory, digest, data, image)
        result = dict(status=status, original=original, archive=str(args.directory.resolve()))
    else:
        catalog = Catalog(args.db, read_only=True)
        try:
            result = query_catalog(catalog, image, digest, args.model, None, args.device, args.receipt,
                                   args.archive, data)
        finally:
            catalog.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
