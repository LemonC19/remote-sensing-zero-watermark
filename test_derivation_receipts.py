import copy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np

from derivation_receipts import (
    ReceiptError, digest_bytes, make_receipt, publish_bundle, render, verify_receipt,
)
from zero_watermark import Catalog, Policy, prepare_registration, query_catalog, raw_pixels


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.database = self.directory / "registry.sqlite"
        self.catalog = Catalog(self.database)
        self.addCleanup(self.catalog.close)
        self.key = Ed25519PrivateKey.generate()
        self.key_id = self.catalog.trust_signer("test issuer", self.key.public_key())
        self.policy = Policy.from_profile("baseline", 59/63, "test model")
        image = np.random.default_rng(12).integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
        ext, source, _ = render(image)
        path = self.directory / ("source" + ext)
        path.write_bytes(source)
        self.image, self.original_digest = raw_pixels(path)
        self.registration = prepare_registration(self.image, ("sample", "001"),
                                                 self.original_digest, self.policy)
        self.catalog.add(self.registration, self.policy)
        self.identity = self.catalog.identity("sample", "001")
        self.ext, self.data, self.operations = render(self.image, crop=(2, 3, 80, 70),
                                                       scale=0.5, format="jpeg", quality=60)
        self.receipt = make_receipt(self.key, self.identity, self.data, self.operations)

    def test_bundle_and_query_confirm_original_without_model(self):
        image, receipt = publish_bundle(self.directory / "new", self.ext, self.data, self.receipt)
        pixels, digest = raw_pixels(image)
        result = query_catalog(self.catalog, pixels, digest, None, None, "cpu", receipt)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["match"], self.identity)
        self.assertEqual(result["evidence"]["kind"], "signed_derivation")
        self.assertEqual(result["evidence"]["operations"], self.operations)
        with self.assertRaises(FileExistsError):
            publish_bundle(self.directory / "new", self.ext, b"replacement", self.receipt)
        self.assertEqual(image.read_bytes(), self.data)

    def test_receipt_rejects_changed_bytes_and_changed_claim(self):
        with self.assertRaisesRegex(ReceiptError, "derived_digest_mismatch"):
            verify_receipt(self.catalog, self.receipt, digest_bytes(self.data + b"changed"))
        modified = copy.deepcopy(self.receipt)
        modified["claim"]["version"] = "002"
        with self.assertRaisesRegex(ReceiptError, "invalid_signature"):
            verify_receipt(self.catalog, modified, digest_bytes(self.data))

    def test_receipt_requires_a_trusted_key_and_original_registration(self):
        other = make_receipt(Ed25519PrivateKey.generate(), self.identity, self.data, self.operations)
        with self.assertRaisesRegex(ReceiptError, "unknown_issuer"):
            verify_receipt(self.catalog, other, digest_bytes(self.data))
        wrong_origin = {**self.identity, "original_sha256": "0" * 64}
        wrong = make_receipt(self.key, wrong_origin, self.data, self.operations)
        with self.assertRaisesRegex(ReceiptError, "original_registration_mismatch"):
            verify_receipt(self.catalog, wrong, digest_bytes(self.data))

    def test_bad_receipt_and_conflicting_registration_stay_unconfirmed(self):
        path = self.directory / "receipt.json"
        path.write_text("not json")
        digest = digest_bytes(self.data)
        result = query_catalog(self.catalog, self.image, digest, None, None, "cpu", path)
        self.assertEqual(result["status"], "no_match")
        self.assertEqual(result["evidence"]["receipt"]["reason"], "unreadable_receipt")
        path.write_text(json.dumps(self.receipt))
        self.catalog.add(replace(self.registration, version="002", file_sha256=digest), self.policy)
        result = query_catalog(self.catalog, self.image, digest, None, None, "cpu", path)
        self.assertEqual(result["status"], "candidate_review")
        self.assertEqual(result["evidence"]["kind"], "conflicting_origin_evidence")
        self.assertEqual({item["version"] for item in result["candidates"]}, {"001", "002"})

    def test_legacy_registry_still_confirms_the_original_bytes(self):
        self.catalog.db.execute("DROP TABLE trusted_signers")
        self.catalog.db.commit()
        result = query_catalog(self.catalog, self.image, self.original_digest, None, None, "cpu")
        self.assertEqual(result["evidence"]["kind"], "original_sha256")
        with self.assertRaisesRegex(ReceiptError, "unknown_issuer"):
            verify_receipt(self.catalog, self.receipt, digest_bytes(self.data))

    def test_three_hops_confirm_with_all_signers_trusted(self):
        second_key = Ed25519PrivateKey.generate()
        self.catalog.trust_signer("second processor", second_key.public_key())
        second = b"second processed bytes"
        third = b"third processed bytes"
        chained = make_receipt(second_key, self.identity, second, [], self.receipt)
        chained = make_receipt(self.key, self.identity, third, [], chained)
        root, evidence = verify_receipt(self.catalog, chained, digest_bytes(third))
        self.assertEqual(root, self.identity)
        self.assertEqual(evidence["kind"], "signed_derivation_chain")
        self.assertEqual([s["issuer"] for s in evidence["steps"]],
                         ["test issuer", "second processor", "test issuer"])
        for order in ([0, 2], [1, 0, 2]):
            edited = {"schema": 2, "receipts": [chained["receipts"][i] for i in order]}
            with self.assertRaises(ReceiptError):
                verify_receipt(self.catalog, edited, digest_bytes(third))
        with self.assertRaisesRegex(ReceiptError, "derived_digest_mismatch"):
            verify_receipt(self.catalog, chained, digest_bytes(second))

    def test_separately_valid_receipts_cannot_be_spliced(self):
        data = b"another derived file"
        chain = make_receipt(self.key, self.identity, data, [], self.receipt)
        different = make_receipt(self.key, self.identity, self.data, [{"type": "different recipe"}])
        self.assertEqual(verify_receipt(self.catalog, different, digest_bytes(self.data))[0],
                         self.identity)
        chain["receipts"][0] = different
        with self.assertRaisesRegex(ReceiptError, "receipt_chain_mismatch"):
            verify_receipt(self.catalog, chain, digest_bytes(data))

    def test_final_signature_does_not_validate_untrusted_previous_step(self):
        data = b"later step"
        earlier = make_receipt(Ed25519PrivateKey.generate(), self.identity, self.data, [])
        chain = make_receipt(self.key, self.identity, data, [], earlier)
        with self.assertRaisesRegex(ReceiptError, "unknown_issuer"):
            verify_receipt(self.catalog, chain, digest_bytes(data))


if __name__ == "__main__":
    unittest.main()
