# Security Policy

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories on
`https://github.com/ologan/sleek` rather than opening a public issue.

## Scope & Design Guarantees

- **No remote telemetry or credential access:** Sleek makes no network requests of its own. Optional Modal remote
  execution delegates authentication solely to the official `modal` SDK and never reads, prints, or persists
  `~/.modal.toml` or `MODAL_TOKEN_*`.
- **No unsafe pickle loading:** Kernel store records, manifests, locks, and verification records use canonical JSON
  and `.npz` (`allow_pickle=False`).
- **Verified launch guard:** `sleek.hosted` refuses to launch kernels lacking a matching verification record unless
  explicitly overridden.
