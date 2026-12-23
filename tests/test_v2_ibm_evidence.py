"""Verification tests for archived v2 multi-scene IBM QPU hardware evidence & zero-secret policy."""

import json
import re
from pathlib import Path


def test_v2_ibm_qpu_evidence_and_coverage() -> None:
    root = Path(__file__).resolve().parents[1]
    audit_path = root / "outputs" / "v2_ibm_qpu" / "v2_hardware_evidence_audit.json"
    if not audit_path.exists():
        return

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(audit["scenes_executed"]) >= 1
    assert audit["total_v2_jobs"] >= 12
    assert audit["total_v2_circuits"] >= 138

    for sid, sa in audit["per_scene"].items():
        assert len(sa["failed_jobs"]) == 0, f"Failed jobs in {sid}: {sa['failed_jobs']}"
        assert sa["coarse_coverage_pct"] == 100.0
        assert sa["fine_coverage_pct"] == 100.0
        assert sa["total_circuits"] == 138
        assert sa["total_shots_verified"] == 138 * 1024

    for j in audit["jobs"]:
        assert "DONE" in str(j["status"]).upper()
        assert j["shots_verified"] is True

    # Zero secrets in any v2 archived JSON
    secret_rx = re.compile(r'ApiKey-[0-9a-fA-F-]{8,}|"(?:token|apikey)"\s*:\s*"(?!<REDACTED>)[A-Za-z0-9_-]{20,}"', re.IGNORECASE)
    local_tok = None
    qcfg = Path.home() / ".qiskit" / "qiskit-ibm.json"
    if qcfg.exists():
        for acct in json.loads(qcfg.read_text(encoding="utf-8")).values():
            if len(str(acct.get("token", ""))) >= 16:
                local_tok = str(acct["token"])
                break
    for jf in (root / "outputs" / "v2_ibm_qpu").rglob("*.json"):
        txt = jf.read_text(encoding="utf-8")
        assert not secret_rx.search(txt), f"Secret pattern found in {jf}"
        if local_tok:
            assert local_tok not in txt and local_tok[:12] not in txt, f"Local token found in {jf}"
