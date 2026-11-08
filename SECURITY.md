# Security Policy

## Scope

`numdiff-kit` is a local command-line tool and library for comparing numerical tensor outputs and collecting allowlisted runtime environment metadata.

Specifically regarding data hygiene and artifact loading:

1. **Allowlist-only fingerprinting**: `numdiff-kit fingerprint` only emits keys defined in `ALLOWED_SCHEMA` (`src/numdiff_kit/fingerprint.py`) and normalizes environment-variable switches to fixed literals. Any bypass that causes `fingerprint` to emit hostnames, IP addresses, filesystem home paths, credentials, or hardware serials/UUIDs is treated as a security bug.
2. **Safe checkpoint loading (`weights_only=True`)**: `numdiff-kit compare` loads `.pt` artifacts strictly with `torch.load(..., map_location="cpu", weights_only=True)`, permitting only primitive Python containers (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`) and `torch.Tensor` objects. Any `.pt` file containing arbitrary Python class instances or custom `__reduce__` callables is rejected with exit code `2` before any custom payload can execute.

## Reporting a Vulnerability

Please report security issues or allowlist bypasses via GitHub Security Advisories on the repository:

- `https://github.com/a2o-labs/numdiff-kit/security/advisories`

Please include a minimal reproduction command and do not include real credentials or private host data in the report.
