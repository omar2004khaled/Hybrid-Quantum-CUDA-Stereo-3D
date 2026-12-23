"""Verification tests for archived IBM Quantum real-QPU execution evidence and security."""

import json
import re
from pathlib import Path


def test_archived_ibm_qpu_evidence_and_coverage() -> None:
    root = Path(__file__).resolve().parents[1]
    audit_path = root / "outputs" / "phase5_ibm_qpu" / "qpu_evidence_audit.json"
    if not audit_path.exists():
        return

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["backend"] in ("ibm_kingston", "ibm_fez")
    assert audit["total_jobs_motorcycle"] == 8
    assert len(audit["failed_jobs"]) == 0
    assert audit["total_circuits_motorcycle"] == 24
    assert audit["total_shots_motorcycle"] == 24 * 1024
    assert audit["regions_covered_round1"] == 221
    assert audit["regions_covered_round2"] == 221
    assert audit["regions_covered_overall"] == 221
    assert audit["coverage_pct"] == 100.0
    assert all(j["status"] == "DONE" and j["shots_verified"] for j in audit["jobs"])

    # Verify zero secret tokens leaked into any archived IBM hardware JSON log
    secret_rx = re.compile(r'ApiKey-[0-9a-fA-F-]{8,}|"(?:token|apikey)"\s*:\s*"(?!<REDACTED>)[A-Za-z0-9_-]{20,}"', re.IGNORECASE)
    local_tok = None
    qcfg = Path.home() / ".qiskit" / "qiskit-ibm.json"
    if qcfg.exists():
        for acct in json.loads(qcfg.read_text(encoding="utf-8")).values():
            if len(str(acct.get("token", ""))) >= 16:
                local_tok = str(acct["token"])
                break
    for jf in (root / "outputs" / "ibm_qpu_logs").rglob("*.json"):
        txt = jf.read_text(encoding="utf-8")
        assert not secret_rx.search(txt), f"Secret pattern found in {jf}"
        if local_tok:
            assert local_tok not in txt and local_tok[:12] not in txt, f"Local token found in {jf}"
