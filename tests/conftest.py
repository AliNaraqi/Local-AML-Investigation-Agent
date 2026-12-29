"""Shared fixtures: tiny CSVs that reproduce the real AMLworld quirks."""

from pathlib import Path

import pytest

# Duplicate "Account" header, zero-padded bank ids, a self-transfer, a true FX
# row (differing currency *and* amount), and one labeled laundering row.
TRANS_CSV = """\
Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0
2022/09/01 00:20,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
2022/09/02 09:14,021174,800737690,020,80006A5E0,35642.49,Yuan,5000.00,Euro,ACH,1
2022/09/01 13:13,00513,80078E200,0024856,8090E8EB0,6990.87,US Dollar,6990.87,US Dollar,Wire,0
"""

ACCOUNTS_CSV = """\
Bank Name,Bank ID,Account Number,Entity ID,Entity Name
Canada Bank #27,10,8000EBD30,800C998A0,Corporation #33520
UK Bank #33,3208,8000F4580,800C47F50,Partnership #35397
Germany Bank #4815,1,8000F5340,80096F0B0,Corporation #48813
Portugal Bank #4507,21174,800737690,80062E240,Sole Proprietorship #50438
France Bank #1,12,80011F990,800AAAAA0,Corporation #1
Spain Bank #2,20,80006A5E0,800BBBBB0,Corporation #2
Italy Bank #3,513,80078E200,800CCCCC0,Corporation #3
Japan Bank #4,24856,8090E8EB0,800DDDDD0,Corporation #4
"""

# Two attempts; the second shares one transaction line with no other attempt.
PATTERNS_TXT = """\
BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
2022/09/02 09:14,021174,800737690,020,80006A5E0,35642.49,Yuan,5000.00,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 10 hops
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
END LAUNDERING ATTEMPT - CYCLE
"""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A directory laid out exactly like the real ``archive/``."""
    d = tmp_path / "archive"
    d.mkdir()
    (d / "HI-Small_Trans.csv").write_text(TRANS_CSV)
    (d / "HI-Small_accounts.csv").write_text(ACCOUNTS_CSV)
    (d / "HI-Small_Patterns.txt").write_text(PATTERNS_TXT)
    return d


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "processed"


@pytest.fixture
def anyio_backend():
    """Run async tests on asyncio only; trio is not a dependency."""
    return "asyncio"
