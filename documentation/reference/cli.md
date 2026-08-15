# CLI reference

## Run claims

```bash
penrose run --claims claims.json [--json] [--force] [--workers N]
penrose run --paper source.pdf [--json] [--force] [--max-claims N]
```

## Inspect state

```bash
penrose verdicts -n 20
penrose triage [--json] [--source SOURCE_ID]
penrose data-requests
penrose status
penrose audit [RUN_ID] --verify
```

## Reproduce

```bash
penrose reproduce RECEIPT_ID
penrose reproduce RECEIPT_ID --no-replay
```

## Generate

```bash
penrose generate
PENROSE_GENERATIVE_LAYER=1 penrose generate claims -n 10
PENROSE_GENERATIVE_LAYER=1 penrose generate specs -n 10
```

The bare command reports live readiness for both modes. Generation remains discovery-only until
independent confirmation and human review.

## Dashboard

```bash
make dash
make dash-status
make dash-restart
make dash-stop
```

## Verification

```bash
make test
make eval
make calib-placebo
make smoke-generative
```

The exact available flags are authoritative in `penrose <command> --help` for the installed version.
