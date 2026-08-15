# Operator configuration

Penrose keeps scientific policy separate from operator configuration. The typed
operator schema is package-owned in `penrose.settings`; `penrose.config` remains
the unchanged runtime resolver. `penrose` CLI launches activate persisted values
through the existing environment seam before importing runtime configuration.

Precedence is deterministic: explicit run override, process environment,
project `.penrose-settings.json`, project `.env`, user
`$XDG_CONFIG_HOME/penrose/settings.json`, then the versioned default. Project
and user JSON files contain non-secret preferences only, reject unknown keys,
and carry a schema version plus content revision. They are operational files,
not `live.json`, decision, corpus, receipt, source-archive, or confirmation data.

Credentials are write-only. Penrose prefers an optional OS keyring when a usable
backend is installed. Otherwise it updates only its allowlisted credential names
in the project `.env`, atomically, with mode `0600`, a bounded backup, and a
warning. The optional keyring package is not required for clone-and-run.
`config show`, `config validate`, `config doctor`, schema exports, fingerprints,
and exceptions expose only configured/missing/source/safe-validation status.

Run `penrose configure` (or `make config`) for the interactive wizard. Automation
must use environment variables or provision the documented files; credentials
are deliberately not accepted as ordinary command arguments. Diagnostics are:

- `penrose config show` - redacted effective values and their source.
- `penrose config validate` - schema, persisted content, and cross-field checks.
- `penrose config doctor` - non-mutating permissions, precedence, path,
  provider/catalog, restart, and feature-state checks.
- `penrose config rollback` - restores the one bounded non-secret backup.

The shared-corpus field is a default-off stub. It has no transport, upload,
telemetry, or consent-to-transmit meaning. The generative-layer field remains
default-off and grants neither confirmation access nor P9 authority.

## models

Primary and optional verifier endpoints, models, and write-only credentials.

## runtime-budgets

Spend, timeouts, per-claim time budget, and bounded worker configuration.

## data-sources

Catalog location, auto-source and synthetic development toggles, and write-only
vendor credential status.

## dashboard

Loopback port and refresh metadata. Dashboard Settings UI work is deferred.

## support

Optional local email and default-off per-request contact suggestion. A future
support request must ask for consent independently.

## features

Default-off generative availability; this is not scientific or P9 authority.

## privacy-shared-corpus

Default-off, zero-network shared-corpus future-interest stub.
