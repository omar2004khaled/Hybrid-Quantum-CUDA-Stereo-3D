"""Secure local IBM Quantum Platform credential setup (stored strictly in ~/.qiskit/qiskit-ibm.json).

NEVER hardcodes, prints, logs, or commits credentials inside the project repository.
Usage:
    python scripts/00_configure_ibm_local.py
    # or via environment variable (not persisted in repo):
    $env:IBM_QUANTUM_TOKEN="<secret_api_key>"; python scripts/00_configure_ibm_local.py
"""

from __future__ import annotations

import getpass
import os
from qiskit_ibm_runtime import QiskitRuntimeService


def main() -> None:
    token = os.environ.get("IBM_QUANTUM_TOKEN", "").strip()
    instance = os.environ.get("IBM_QUANTUM_INSTANCE", "").strip() or None
    if not token:
        print("Enter your IBM Quantum Platform secret API key value (NOT the 'ApiKey-<uuid>' key ID):")
        token = getpass.getpass("IBM Quantum API Key (hidden): ").strip()
    if not token:
        raise SystemExit("No API key provided; aborting.")
    if token.startswith("ApiKey-"):
        raise SystemExit(
            "ERROR: That looks like an IBM Cloud API Key ID ('ApiKey-<uuid>'), not the secret API key value.\n"
            "Create or copy the actual secret API key value from https://quantum.cloud.ibm.com/ -> API keys."
        )

    QiskitRuntimeService.save_account(
        channel="ibm_quantum_platform",
        token=token,
        instance=instance,
        set_as_default=True,
        overwrite=True,
    )
    svc = QiskitRuntimeService()
    backends = [f"{b.name} ({b.num_qubits}q, op={b.status().operational})" for b in svc.backends(simulator=False)]
    print("IBM Quantum local account saved and verified successfully!")
    print("Available real QPU backends:", ", ".join(backends))


if __name__ == "__main__":
    main()
