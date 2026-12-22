import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fetch_insider_data as fi  # noqa: E402


class InsiderTests(unittest.TestCase):
    def test_counts_open_market_trades_by_filing_date(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERCIK\n"
                       "a\t02-JAN-2024\t4\t1\nb\t02-JAN-2024\t4\t2\nc\t03-JAN-2024\t4/A\t3\n")
            z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
                       "a\tP\t10\t5\na\tP\t10\t5\nb\tS\t100\t2\nb\tA\t999\t1\nc\tP\t1\t1\n")
        g = fi.daily_totals(buf.getvalue())
        self.assertEqual(len(g), 1)  # the amended filing is left out
        self.assertEqual(g.iloc[0].to_dict(), {"buy_issuers": 1, "sell_issuers": 1, "buy_usd": 100.0, "sell_usd": 200.0})


if __name__ == "__main__":
    unittest.main()
