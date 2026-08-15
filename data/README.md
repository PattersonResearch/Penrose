# Local data catalog

This is Penrose's default optional data directory. Run `make init` from the repository root to create
an empty `catalog.yaml`. A minimal catalog is:

```yaml
series: {}
```

Add each scalar daily series under `series` with its file, domain, unit, provenance, aggregation, and
description. For example:

```yaml
series:
  example_close:
    file: files/example_close.csv
    domain: equity
    unit: price
    provenance: local-source:v1
    agg: last
    description: Example daily UTC close series.
```

The directory also needs a `loader.py` implementing `penrose.data.loader_protocol.CatalogLoaderProtocol`.
The runnable template in `examples/reference_loader/` shows the complete layout. Store series files in a
subdirectory such as `data/files/`, or set `PENROSE_DATA_DIR` to another catalog directory.

Everything in this directory except this README is ignored by Git. Do not force-add `catalog.yaml`,
`loader.py`, or data files; they are local inputs and are not part of the repository.
