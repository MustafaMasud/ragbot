from types import SimpleNamespace
import unittest

from ragbot_backend.services.pinecone_retrieval import (
    _reciprocal_rank_fusion,
)


class PineconeReciprocalRankFusionTests(unittest.TestCase):
    def test_fuses_matches_using_documents_api_ids(self):
        ranked_passages = _reciprocal_rank_fusion(
            [
                [SimpleNamespace(_id="shared", text="Shared passage")],
                [
                    SimpleNamespace(_id="other", text="Other passage"),
                    SimpleNamespace(_id="shared", text="Shared passage"),
                ],
            ],
            limit=2,
        )

        self.assertEqual(
            ranked_passages,
            ["Shared passage", "Other passage"],
        )


if __name__ == "__main__":
    unittest.main()
