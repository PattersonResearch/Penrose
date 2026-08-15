# Changelog

All notable changes to Penrose are documented here. Each release is a coherent batch of audited work.
Interfaces are stabilizing but this remains a research system.

## [1.0.0] - 2026-07-30

Everything shipped since the last published release (v0.8.0): the operator-grade workflow layer from
0.9.0, folded in below, plus this release's own work. **Penrose is a falsification referee for
quantitative trading claims** - it
ingests a claim, reconstructs it in a sandbox, runs it through a robustness-and-power stack, validates its
own detector, and returns a calibrated verdict. It is not a backtester and not an alpha generator, and it
makes no claim that any strategy is profitable. The repository ships **empty** - engine, adapters, docs, and
two example modules only; no corpus, data, or verdicts - so a fresh clone builds the system from scratch with
an agent. The human authorization boundary (P9) is unchanged: evidence can reach `watch` or
`research-supported`, but nothing promotes itself and nothing claims profitability.

### Added

- **Execution realism.** A per-claim, venue-aware all-in trading cost (`config.EXECUTION_COST_SCHEDULE`)
  resolved from a claim's declared execution contract. TAKER is the only survivable default - a maker
  *assertion* is not evidence (a daily bar cannot prove a passive fill) - so undeclared/maker claims resolve
  at taker plus an availability hazard. A strategy that fails the 2× cost gate at taker but would clear it at
  the venue's maker cost is not a clean kill: it routes to a **cost-contingent** `watch` (never
  `research-supported`) pending forward fill-validation.
- **Derived cleaned-data vintage.** Vendor bad prints are repaired as a versioned, content-addressed
  *cleaned* artifact (raw preserved + hashed, cleaned hashed, repair manifest recorded); the serve-time
  loader is a non-mutating **sentry** that flags residual anomalies rather than silently repairing them - a
  loader that silently repairs is a loader that disagrees with its own hash.
- **Human-readable presentation layer.** Clean source titles captured at ingest (`PENROSE_SOURCE_TITLER`), a
  presentation-overlay for retrofitting existing records, per-claim verbatim source quotes in the lineage,
  and a UI-humanization lint (`make lint-ui`). Every record field carries a human-readable UI form *without*
  ever mutating the immutable machine record - presentation lives in the presentation plane and can never
  affect a verdict, gate, or hash.
- **Signed, reproducible commons.** `penrose share` / `commons-pull` / `commons-verify` move a kill to
  another operator as a hashed, optionally-signed receipt the receiver re-derives and verifies; a corrupted
  receipt fails verification loudly.
- **Frozen-portfolio claims.** A fully-declared multi-instrument portfolio claim type (`frozen_portfolio`)
  with a semantic-completeness gate that refuses to default any leg, weight, or rule. Its verdict is
  asymmetric: a portfolio that fails is a clean `kill`, while survival requires an engine-managed cohort
  denominator and a post-freeze single-use holdout. Combination policies (require-all-legs,
  minimum-active-renormalize, minimum-active-hold-weight), weight-drift and concentration (HHI) diagnostics,
  and a referee perturbation battery (start-date jitter, one-bar execution lag, 1.5× costs, drop-best
  jackknife) attack the claim before any verdict, and verdicts are monotone-downward - never rescued.
- **Single-use confirmation reserve.** A claim is confirmed only by scoring it once, after freeze, on a
  held-aside data epoch discovery never saw. The burn is keyed on lineage × observed window with per-family
  deflation, so refereeing a published claim can refuse without ever consuming the reserve; a separate
  `FROZEN_PORTFOLIO_RESERVE` partition keeps refereeing third-party books from depleting the reserve used to
  confirm your own work. Promotion to `research-supported` is minted only at the human P9 boundary.
- **The bright line: no optimizer.** A continuous-integration invariant asserts the engine contains no
  optimizer and no portfolio-construction stage. Penrose replays and attacks any fully-specified book, but it
  will never rank, select, tune, or construct one - construction is the interested party's job and lives
  outside the referee.
- **Typed execution harness.** The engine is the single net-scoring authority: an execution report carrying
  full-index target and executed positions, a payoff binding, a fill ledger, and bit-exact parity between the
  two engine implementations. (A typed-execution quarantine gate ships present but disabled by default.)
- **Reusable adaptive holdout (shadow).** A reusable-holdout mechanism - a one-sided Thresholdout, a
  discovery-only query compiler, and a durable budget ledger - verdict-bearing for i.i.d. and clustered
  claim classes and shadow-only for daily time series pending a preregistered finite-sample contract.

### Changed

- **Dashboard reorganized around the falsification story.** The Overview now funnels *what's running → what
  died and why → what we learned → what's being tried → what survived*, with the operator queue demoted;
  Data Sources shows a corpus-wide source → claims → verbatim-quote lineage with a per-source summary; and an
  inbox drawer surfaces every waiting source.
- **Verdict vocabulary completed.** Added plain-language glosses for the `no_oos_edge` and `cost_contingent`
  kill reasons and the `needs_implementer` routing state, so no coded outcome reaches the UI without a
  human-readable form.
- **Dashboard credibility pass.** A fresh checkout with no live data now shows an explicit "example data"
  banner instead of unlabeled placeholder numbers; the verdict distribution leads with adjudicated outcomes
  (kills first) rather than pipeline queue states; per-claim backtest charts (cumulative return and drawdown)
  render on the verdict-archive decision view; and served pages carry no absolute filesystem paths.

## [0.9.0] - 2026-07-13

The theme: **Penrose becomes an operator-grade research system without relaxing the referee.** This release
turns corpus history, candidate generation, confirmation, and the dashboard into inspectable, recoverable
workflows while preserving the same human authorization boundary: evidence can reach `watch` or
`research-supported`, but nothing promotes itself through P9 and nothing claims profitability.

### Added

- **Cross-sectional-alpha claim support.** Penrose can referee a declared cross-sectional alpha specification
  through a deterministic executor and the same search-deflation, robustness, power, and evidence controls as
  the existing claim families.
- **Epoch-aware corpus operations and history.** Corpus views now distinguish the active epoch, legacy history,
  superseded decisions, and retained archives. Reset and replay machinery is guarded, resumable, fingerprinted,
  and operator-only; the public product exposes the resulting provenance without pretending old evidence is
  current.
- **A reconciled generation funnel.** Candidate runs report preregistered budget, emitted population, schema and
  capability admission, execution, discovery verdict, shortlist, and confirmation stages. Bounded repair may
  correct mechanical schema mistakes but cannot invent a series or rescue an unsupported candidate.
- **Confirmation power and lifecycle records.** Confirmation refuses before burning a reserve when the declared
  design cannot resolve the target effect, returns a distinct `cannot_confirm` state, and preserves immutable
  shortlist, checkpoint, result, failure, and semantic burn records.
- **Content-addressed original-source archive.** Every accepted source can retain its exact original bytes and
  identity separately from later extraction, reconstruction, or verdict artifacts.
- **Operator-focused dashboard and documentation.** The local UI now separates action-required work, current
  evidence, historical verdicts, candidate funnels, epoch status, data availability, reports, and the polished
  documentation tree, with plain-language labels and server-code freshness warnings.

### Changed

- **Decision and corpus projections are epoch- and supersession-aware.** Current counts use canonical latest-live
  identities rather than physical JSONL rows; historical records remain visible without inflating present
  evidence.
- **Evidence support is dependence-aware.** Evidence cards report claims, cohorts, and sources separately so many
  claims from one study do not masquerade as independent replications.
- **Generation persistence is immutable and recoverable.** A frozen base manifest plus hash-linked full-state
  snapshots, payload-stable recovery journals, operation locks, and create-once artifacts make crashes and exact
  retries auditable without shrinking the registered search population.
- **Pipeline and verdict internals were decomposed behind parity-tested services and typed rules.** Characterized
  outcomes, precedence, rationales, traces, and read order remain unchanged while the implementation becomes
  easier to audit and extend.
- **The dashboard is local-origin only by default.** Cross-origin reads and writes are denied, mutating requests
  require the dashboard token, and public errors do not expose private paths or tokens.

### Fixed

- Confirmation can consume only a frozen discovery-survivor shortlist and cannot accept caller-supplied engine
  authority, reset its denominator, reuse an epoch incorrectly, or silently bypass synthetic/fidelity filters.
- Interrupted or resumed generation cannot lose emitted-candidate counts, understate the effective search
  denominator, fork lifecycle history, follow a replaced artifact path, or accept malformed/non-finite JSON.
- Decision appends reject damaged tails; partial reruns supersede only identities they replace; process-safe
  storage prevents lost updates across decision, concept, corpus, and lifecycle writers.
- Replay distinguishes missing data from engine failure, preserves cost and capability fingerprints, journals
  commit uncertainty, and refuses corpus admission when replay fidelity is incomplete.
- Venue-aware binding stops cross-venue funding/price combinations from being treated as an executable match
  without review.
- Dashboard totals and history remain truthful after a corpus-epoch reset, including empty active epochs and
  explicitly labeled retained history.

### Notes

- The generative layer remains default-off. Its isolated smoke test proves discovery → confirmation → propose-only
  evidence → explicit human P9, but enabling it is an operator decision.
- Shared-corpus networking remains default-off and is not silent telemetry. Builder Pennie and the future visual
  Settings surface are not shipped as active capabilities in this release.
- `0.9.0` remains a pre-1.0 research release: public interfaces may still change. The scientific gates and verdict
  vocabulary remain falsification-oriented and make no profitability or trading recommendation.

## [0.8.0] - 2026-07-09

The theme: **the research platform closes the loop and starts to run itself.** Penrose now generates its own
candidate alpha grounded in what has already died, sources its own data on demand, catches results that are
too good to be true, and can pool invalidations across users - while every new capability stays behind the
same falsification firewall.

### Added
- **Implausibility gate.** A real tradeable edge does not have a Sharpe of ~18. A degenerate/leaky net series
  (near-zero volatility, look-ahead, or a modeling artifact) is highly *significant*, so the significance and
  tail gates never caught it - a corpus rerun found a funding-carry reconstruction reaching `watch` at an
  annualized Sharpe of 17.8. Such a result now routes to `needs_review` (never a survivor, never asserting a
  kill): an implausible result means the *test* is broken, not the claim falsified.
- **`formulaic_signal` claim type - the 10th executor.** A deterministic, `eval`-free DSL for signal→return
  claims (`returns`, `rolling_sum/mean/std`, `sign`, `lag`, `delta`, `zscore`, arithmetic) with structural
  one-bar look-ahead safety and explicit funding cash-flow. The signal math lives in one audited place instead
  of being re-derived (often unfaithfully) by an LLM per run.
- **Candidate-alpha synthesis closes the loop.** The synthesizer now emits its candidate signals *as the
  `formulaic_signal` DSL*, validated by the parser + a static arity check, so an admitted candidate is a
  runnable spec the pipeline backtests. A synthesized thesis, grounded in the corpus of invalidations, now
  runs end-to-end through the full falsification stack to a verdict.
- **Auto-source-and-archive data layer (opt-in).** On a catalog miss, resolve a series to a source (explicit
  hint or heuristic FRED/Tiingo/CoinGecko), fetch it, archive it locally, and register it - pull once, never
  re-query. Default-off keeps reproducibility-strict and offline runs byte-identical; no silent proxies.
- **Hierarchical composite strategy families.** A strategy can declare a structured `family_identity`
  `{components, method, driver}`; the distiller clusters at multiple granularities so a sparse composite still
  contributes to coarser principles - without lowering the support bar.
- **Corpus commons client (opt-in).** `penrose share` exports *kills only* (a dead strategy leaks no alpha) as
  portable records carrying a **reproducibility receipt** (spec + engine version + data footprint + per-series
  Merkle roots + verdict + gate outputs, hashed and optionally signed); `penrose commons-pull` validates,
  dedups, and ingests them as *advisory* priors - never verdicts. The receipt proves origin, integrity, and
  data-binding, not data genuineness (stated honestly).
- **Audit event log (run observability).** Every run now writes an append-only, hash-chained event stream
  (`reports/audit/<run_id>.jsonl`): a reproduction envelope (engine version, config fingerprint, resolved
  data sources + windows, seeds, platform) followed by per-stage and per-gate events, each linked by a
  SHA-256 chain that *excludes* wall-clock so it stays reproducible across reruns while still detecting any
  edit. `penrose audit` verifies the chain and summarizes stage timings, gate-fire counts, and drop-off.
  Observability only - it fails open and never feeds back into verdict logic.

### Fixed
- **Chen–Zimmermann literature numbers reconciled to the current taxonomy.** `make cz-referee` now reports
  *both* scope endpoints in one reproducible run, and `make cz-data` (`scripts/fetch_cz_data.py`) builds the
  panel so the experiment runs from a fresh clone. Under 0.8.0's power-aware evaluation, per-anomaly-alone
  survival is **28/212 (~13%)** and whole-corpus-deflated survival is **6/212 (~3%)**; the previously
  reported ~48% per-anomaly figure reflected an earlier taxonomy and is corrected across the README, papers,
  and docs. The finding is unchanged: the assumed search family, not the point estimate, dominates the
  conclusion.

### Notes
- Harness-integrity discipline is now documented (a gate ledger classifying every gate general-vs-incident;
  narrow guards fail *soft*). Every claim type still ships its own ground-truth calibration; the whole batch
  was adversarially audited before landing. Green bar: eval 132/132, pytest 514 passed, placebo + power calibrated.

## [0.7.0] - 2026-07-08

The theme: **the referee grows from a strategy backtester into a research platform.** Five new
non-strategy claim-type executors join the engine - each testing a different shape of empirical-finance
claim through the same falsification stack (deflation, single-use holdout, placebo/power calibration) -
plus the data layer and honesty surfaces that support them. Every new claim type ships with its own
ground-truth calibration and must prove it before landing: a planted null it rejects, a planted-real it
survives, and an in-sample-only case it kills. Green bar: eval 124/124, pytest 464 passed.

### Added
- **Prose→series binding layer (for `predictive_regression`).** A deterministic (no-LLM) resolver binds a
  claim's *prose* predictor/target descriptions to catalog series or derived quantities - fuzzy
  prefix-token matching (with full-name→ticker synonyms), a derived-series library (`realized_vol`,
  `returns`), and forward-windowed targets - recording binding provenance the fidelity check verifies. A
  measurement-conflict gate blocks a wrong bind (e.g. "volume" → a funding series) from auto-certifying.
 
- **Honest routing for uncertain bindings (`needs_review`).** A predictive-regression claim whose data
  binding cannot be *confirmed* now routes to `needs_review` - a non-verdict routing state, never
  certifiable - with an operator-readable *what / why / action* explanation, instead of mislabeling as
  `cannot_replicate`. The auto-implementation loop guard gains the same explanation. Implements #62
  (increment 1).
- **Data Acquisition Standard** (`docs/DATA_ACQUISITION_STANDARD.md`). The sourcing/quality bar above the
  wire contracts: a required-fields contract, the no-silent-proxy and no-look-ahead (incl. point-in-time /
  vintage) invariants, quality gates (granularity, staleness, survivorship, point-in-time, per-series
  fingerprints), capability-first vendor guidance, and demo-vs-production data tiers a verdict discloses.
- **Cross-sectional-sort claim type.** Characteristic-sorted top-minus-bottom spread claims now route to a
  trusted deterministic `cross_sectional_sort` executor over declared `Panel` tables - the first `Panel`
  consumer, via a reusable bundle→Panel loader (`data/panel_load.py`) that requires survivorship-corrected
  returns panels and routes a missing table to `needs_data`. The executor reuses `data.xsection.form_factor`
  (no-lookahead ranking), synthesizes bucket-membership positions for P7, charges declared
  characteristic/bucket breadth through deflation, and caps survivors as paper portfolios.
- **Event-study claim type.** Event-response / CAR claims now route to a trusted deterministic
  `event_study` executor over a declared return `Series` plus a new `EventCalendar` table loader. For each
  event it fits the mean-adjusted or market-model baseline on a fixed estimation window ending strictly
  before the event, emits per-event CAR as the P7 net series, annualizes by events/year, charges declared
  windows/baselines through deflation, and caps survivors as paper event-response evidence rather than
  tradeable strategies.
- **Forecast-skill claim type.** Model-vs-benchmark forecast-accuracy claims now route to a trusted
  deterministic `forecast_skill` executor over plain `Series` inputs: model forecast `F`, realized target
  `Y`, and optional explicit benchmark forecast `B`. When `B` is declared-implied, the executor constructs
  only strictly causal `random_walk` or `historical_mean` benchmarks from `Y` through `t-1`, emits the
  squared-loss differential `(B_t-Y_t)^2 - (F_t-Y_t)^2` into P7, charges declared model/benchmark breadth
  through deflation, and caps survivors as forecasting evidence rather than tradeable strategies.
- **Factor-spanning claim type.** Factor alpha claims now route to a trusted deterministic
  `factor_spanning` executor over plain `Series` inputs. It fits candidate factor returns on the
  declared benchmark factors in-sample only, freezes betas, emits the benchmark-hedged residual
  alpha series into P7, charges declared benchmark/candidate breadth through deflation, and adds
  FF3/FF5 Ken French default series keys through the generic adapter.
- **Predictive-regression claim type.** Regression/forecast claims now route to a trusted deterministic
  `predictive_regression` executor over two `Series` inputs. It aligns `X_t` with `Y_{t+h}`, freezes sign
  and z-score moments on the in-sample prefix, emits the standard P7 net/positions/bars_per_year triple,
  charges declared search breadth through existing deflation, and carries a survivor caveat that the
  confirmed relationship is not a tradeable strategy.

### Changed
- **Holdout burn-state relocated to `.holdout/`.** Per-claim single-use-holdout locks move out of the repo
  root into `.holdout/{burned,locks/}` (a one-shot idempotent migration relocates existing locks and
  strips a legacy leaked value). The burn check consults the new location then falls back to the legacy
  root pattern, so a previously-burned holdout stays burned forever.

## [0.6.0] - 2026-07-07

A release on one theme: the referee **learns across runs, becomes observable, and grows operable and
extensible**. Green bar: eval 106/106, pytest 416 passed.

### Added
- **Cross-run principle distillation → a propose-only store.** Recurring lessons are now distilled from
  the *whole* decision corpus (not only from ≥3 kills within a single run, a bar most papers never met),
  and persisted to a propose-only review surface. New `penrose distill` / `penrose proposals` commands.
  The human approval gate is intact: distilled principles are proposals only - nothing self-promotes into
  the trusted brain.
- **Composite strategy families.** Hybrid strategies (e.g. carry+trend regime blends) now carry a
  structured family identity and cluster *hierarchically* (exact combination → method → component), so a
  composite's failures form a meaningful principle instead of over-lumping into a generic bucket or
  starving the threshold.
- **Structured per-run traces + `penrose triage`.** A uniform trace of every claim (spec → data-requests
  → gate outcomes → verdict) plus a triage command that clusters recurring failure signatures: verdict
  distribution, per-stage drop-off, and the top failure clusters - where claims die, and why.
- **Bring-your-own-data contract + reference loader.** A typed `CatalogLoaderProtocol`, a runnable
  `examples/reference_loader/`, `docs/DATA_CONTRACT.md`, and an intraday→daily OHLC resample helper, so a
  newcomer can supply their own data by implementing an interface rather than reverse-engineering internals.
- **Agent surface additions (MCP).** `penrose_triage` (read-only failure-cluster analysis) and
  `penrose_mine_principles` (distill into the propose-only store, management-gated), keeping the
  "expose operations, not escape hatches" firewall - no tool can approve a verdict, write the approved
  corpus, run a model-written module outside the Docker sandbox, or touch the single-use holdout.
- **Auto-implementation loop-detection.** Reconstruction short-circuits to `needs_review` when it makes no
  progress (the same failure signature repeats) instead of burning model calls on a dead end.

### Changed
- **README rewritten** narrative-first (what a verdict means up top, how it validates itself, one worked
  result), and a documentation consistency pass across `docs/`: `GATES.md` now documents the
  parameter-robustness/fragility gate, and eval counts, routing-state vocabulary, and version references are
  reconciled across README/AGENTS/OPERATING and the systems paper.

## [0.5.0] - 2026-07-07

A capability release on one theme: the referee learns to adjudicate a new *kind* of claim, to judge a
strategy on a **neighborhood** of its parameters rather than one lucky configuration, and to evaluate a
batch of claims in parallel without loosening any statistical guarantee. Green bar: eval 106/106,
pytest 386 passed.

### Added
- **Event-market (bracket) adapter - a new data contract and strategy class.** Penrose can now referee
  strategies on resolution-outcome markets (Kalshi/Polymarket-style brackets), where each event is a
  strike range that settles win/lose. `EventMarketPanel` carries per-event decision-time prices, strikes,
  and settled outcomes; a deterministic `normal_bracket` executor prices each bracket and runs the standard
  backtest, so a bracket claim reaches a metric-bearing verdict through the same gates as any other
  strategy - no generated code between the claim and its verdict. See `docs/ADAPTERS.md`.
- **Parameter-robustness treatment (two parts).** (1) A claim's declared parameter grid is now *charged*
  to the multiple-testing denominator: declare a K-configuration search, and the deflation reflects a
  K-wide search - tuning is no longer free. (2) A new **parameter-fragility gate** re-runs a strategy
  across its declared grid and *kills* an edge that survives only at isolated parameter points; a genuine
  edge is robust to reasonable perturbation, a spurious one needs a magic point. The gate only ever
  downgrades a survivor, never rescues a kill.
- **Reconstructable synthesis candidates.** The candidate-generation layer now emits structured, buildable
  specifications (signal as a function of named series and parameters, with a declared prior grid) and
  admits a candidate only if it can actually be reconstructed - closing the gap where a self-generated
  hypothesis could be proposed but not tested.
- **Parallel claim execution.** Claims in a run can be evaluated concurrently (`--workers auto|N`, default
  `min(4, auto)` - hardware-aware and auto-reduced on small machines so a laptop is never swamped).
  Verdicts are **byte-identical** to a serial run (the multiple-testing denominator is pre-registered, not
  raced), so parallelism changes only speed, never the answer; near-linear speedup on the I/O-bound path.
  Live concurrency self-throttles when the model provider rate-limits.

### Changed
- The widow-maker / tail-risk gate (introduced in 0.4.2) is confirmed default-on in cap-and-warn mode.
- New module re-evaluation contract (`param_override`) lets deterministic modules be re-run at alternate
  parameter settings - the infrastructure powering the fragility gate.

## [0.4.2] - 2026-07-07

A capability-and-calibration release built around one theme: the referee should adjudicate a claim on
exactly what the claim asserts, and it should refuse to be fooled by a payoff that looks good on average
but is catastrophic in the tail. It completes the provided-series claim type introduced in 0.4.1, adds a
widow-maker gate, and closes several routing and self-correction gaps. Green bar: eval 101/101, pytest 340 passed.

### Added
- **Provided-series statistic path - complete build-out.** A claim that supplies its own pre-computed
  return/statistic series is now executed by a deterministic (non-LLM) module that pools the declared
  series and tests the stated statistic - no generated code stands between the claim and its verdict.
  A deterministic spec builder extracts the *declared decision inputs* from the claim's source text
  (and excludes context/benchmark/control series that are mentioned but not part of the decision), and a
  fidelity check judges the module against only the claim's stated contract. Because the construction is
  supplied rather than reproduced, these verdicts are provenance-capped: a provided series can be killed
  or held at watch, but never certified `research-supported` until it is reconstructed from primitives.
- **Tail-risk / widow-maker gate (default on).** The referee now flags bounded-up / unbounded-down
  (short-vol) payoffs - the canonical "looks great, then blows up" trade - using skew and a downside/upside
  tail ratio, with a severe-skew arm that fires on extreme skew alone (guarded by a minimum sample size).
  By default it caps an otherwise-supported survivor at `watch` (it never *certifies* a widow-maker) and
  always emits a visible `tail_asymmetric` warning, even when the verdict was already below the top tier;
  operators may opt into a hard kill. For provided-series claims it adds a caveat that a pre-aggregated
  series understates per-trade and cross-unit tail risk.

### Changed
- **Bounded self-correction across generation.** Both the spec generator and the implementation generator
  now self-correct when a fidelity check rejects their output: the specific divergence is fed back and the
  step retried within a bounded budget, instead of failing the run. This closes the last link in the
  generate → check → repair loop.
- **Deflation break decoupled from classification.** The reduced-deflation break for a single
  pre-registered cohort is now gated on an explicit pre-registration assertion in the claim, not on the
  (inherently spoofable) claim-type classifier. A data-derived hypothesis that merely *looks* like a
  provided series therefore receives normal, conservative deflation.
- **One authoritative claim type.** The resolved claim type is computed once and threaded through routing,
  fidelity, and deflation, removing an inconsistency in which different stages could classify the same
  claim differently and reach contradictory verdicts.

### Fixed
- **Missing data is `needs_data`, not `cannot_replicate`.** A run blocked purely by absent inputs now
  routes to `needs_data` (an honest, recoverable stop) instead of the stronger `cannot_replicate`.
- **Verbatim source-span gate tolerates real-world text.** The gate that requires a claim's quoted span to
  appear verbatim in its source now canonicalizes markdown and unicode punctuation and recovers
  non-contiguous verbatim spans via a guarded sentence-level fallback - ending a class of false
  zero-extraction `engine_error`s on otherwise-valid papers.

## [0.4.1] - 2026-07-04

Building on 0.4.0 (an internal-only milestone, documented below), this is the first public release
since 0.3.0. It is a correctness fix cycle: it hardens the append-only decisions log against a
data-loss path, makes a silent empty run a loud error, and adds a first-class claim type for claims
that supply their own statistics. Green bar: eval 97/97, pytest 267 passed.

### Added
- **First-class claim type for provided-series statistics.** A claim that supplies its own return or
  statistic series is now routed distinctly, checked before the descriptive and trading tally, so its
  verdict reflects what it actually asserts instead of being coerced into a descriptive or trading path.

### Fixed
- **Non-destructive, append-only supersession of decisions.** A re-run that superseded prior rows could
  truncate and rewrite the append-only `decisions.jsonl`, risking loss of earlier decisions when the new
  run then wrote nothing. Supersession is now strictly append-only (old rows are marked superseded, never
  deleted), and maintainer recovery tooling re-appends recovered rows under the engine's exclusive lock so
  it cannot interleave with a live run.
- **Loud failure on an empty run.** A run that extracts zero claims, or writes zero decisions, now routes
  to `engine_error` (a visible failure that needs attention) rather than completing silently. A silent
  empty run is treated as an engine fault, not a success.

## [0.4.0] - 2026-07-03 (internal-only; never published, superseded by 0.4.1)

A verdict-calibration release: the referee is now honest in both directions, and it enforces that
honesty as a permanent control. Monte-Carlo evidence (surfaced by refereeing an external code-complete
framework) showed the prior taxonomy inverted
at realistic effect sizes: it hard-killed true marginal edges as structurally dead while letting
best-of-K mined noise reach a survivor verdict. This release fixes both, adds honest error routing and
an edge-free offline fallback, and freezes the generative layer pending a corpus re-score. The two
calibration failure modes are now CI controls.

### Added
- **Enforcing power/mining calibration.** A Monte-Carlo control (`scripts/calibration_power_mining.py`)
  now gates both failure modes on every run: a true marginal edge (per-trade IC 0.05) must not
  structurally kill above 20 percent of seeds, and best-of-K mined noise submitted as a single claim
  must never reach a survivor verdict. Measured at the frozen realistic-edge floor, false-kill is
  10 percent and mined-noise-to-survivor is 0 percent. The config floor is frozen, so a breach means
  fix the gate, not the floor.
- **First-in-family deflation.** An external single claim is now deflated against a conservative
  Harvey-Liu-style effective-trials floor plus a variance prior, and paper-path multiple-testing
  families are canonicalized by domain, so a novel self-declared strategy class can no longer reset the
  deflation denominator. Best-of-500 mined noise routes to `underpowered`, not `watch`.
- **Post-sample survivor cap.** An external claim that declares its own evaluation window is capped at
  `watch` unless the bundle extends past that window, so a claim re-scored on its own mined sample
  cannot be certified.
- **`engine_error` routing state.** An internal engine or sandbox failure routes to a review queue as
  `engine_error` instead of masquerading as a data blocker; engine bugs no longer write phantom entries
  to the data shopping list, and a genuine `data_unavailable` reason is matched by prefix so an exception
  whose text merely contains those words is not misrouted.
- **BYO Tiingo IEX intraday adapter** for price-only OHLC bars, with explicit single-venue tagging when
  callers opt into IEX volume and no `DEFAULT_SERIES` wiring.
- **Cross-sectional reconstruction primitives:** provenance-carrying `Panel`, point-in-time `xsection`
  transforms, liquidity screens, and factor formation helpers, with no new dependencies.
- **Keyless SEC EDGAR fundamentals adapter** for point-in-time company filings, with disk caching and an
  optional `SEC_EDGAR_UA` contact override.
- **Opt-in MCP management surface** (`penrose-mcp --management` / `PENROSE_MCP_MANAGEMENT=1`) with guarded
  verdict fetch, deflation cohort registration, and claim/paper runs that return proposals only; the hard
  invariant holds that MCP cannot cross P9, write approved knowledge, bypass the Docker sandbox, or touch
  the holdout outside the guarded pipeline.

### Changed
- **Power-aware verdict taxonomy tested against a frozen floor.** The 3-fold consistency gate now asks
  whether the data could resolve a realistic edge (per-trade IC 0.05, the declared config floor), not
  whether it resolved the observed in-sample estimate. Using the upward-biased in-sample Sharpe as the
  power reference was circular and hard-killed true marginal edges that failed the consistency test by
  chance; a genuinely underpowered result is now labeled `underpowered` rather than a false `kill`. On a
  true annualized-0.8-Sharpe edge the structural false-kill rate falls from roughly 55 percent to
  roughly 10 percent (Monte-Carlo verified). The regime-fragility kill now requires a permutation-null
  confirmation before it fires, and the mislabeled `negative_dsr` reason is renamed `low_edge_t` and
  treated as an ambiguous, power-reclassifiable null.
- **Generative layer frozen by default.** `generate claims`, `generate specs`, and principle distillation are gated behind
  `PENROSE_GENERATIVE_LAYER` (default off) until the decision corpus is re-scored under the new taxonomy;
  the read-only surfaces and per-run record-keeping are unaffected.

### Fixed
- **Edge-free offline fallback.** The synthetic fallback used when a real catalog series is unavailable
  no longer contains a planted predictive signal (any edge found on it was a bug), and substitution warns
  loudly so a degraded run is visible.
- **Holdout no longer leaks its statistics.** The single-use holdout lock stores a digest and burn
  timestamp, not the burned Sharpe, so a later reader of the decisions log cannot recover the held-out
  result.
- **Monotonic trial ledger.** A re-registration can no longer shrink a strategy's declared search
  denominator or overwrite an already-scored row.
- **Fee gate uses the claimed edge.** The P4 fee-curve gate reads the claim's stated expected edge
  instead of a hardcoded constant, so it can actually fire, and records "not evaluated" when no numeric
  edge is stated.

## [0.3.0] - 2026-06-27

A robustness, agent-surface, and data release. Post-0.2.0 work, much of it surfaced by a fresh-clone
audit and by refereeing an external code-complete framework.

### Added
- **Tail-risk / widow-maker gate (default-off).** Every backtest now reports tail diagnostics (skew,
  CVaR-5/95, tail ratio, max loss vs gain, worst-vs-typical). An opt-in `TAIL_RISK_GATE` kills (or caps
  at `watch`) a stable, well-deflated strategy whose payoff is bounded-up / unbounded-down (negative
  skew, fat left tail) - the short-vol / positive-carry blind spot the other gates miss. Default-off, so
  no existing verdict moves; `tail_asymmetric` is a structural kill for principle formation.
- **Contrastive principles.** A second distiller learns from the survivor-vs-kill boundary: when a
  structural failure mode recurs in one domain but other domains yield survivors, it proposes an advisory
  contrastive principle (e.g. "regime_fragile is specific to trend-following; carry survives it").
  Additive (recurrence principles unchanged); surfaced via `views.principles()` and the read-only MCP.
- **Point-in-time futures data adapter** (`pysystemtrade`). A fail-open BYO local vendor that reads
  pysystemtrade adjusted-price CSVs, always resamples intraday→daily through the granularity gate before
  the data can reach verdict logic, and tags provenance back-adjusted + resampled. Instrument names are
  restricted to safe characters (no path traversal). Inactive/harmless when no futures dir is configured.
- **Agent-readable principle surface.** `views.principles()` and `views.proposals()` expose the
  distilled principle candidates and the propose-only store as structured read-only data, so an agent
  can pull and discuss "what candidates exist" without the dashboard. The read-only MCP routes its
  `penrose_principles` / `penrose_proposals` tools through these accessors (one read path, no drift);
  promotion to the approved brain still requires human P9.
- **`trend-following` domain** in cross-run principle inference, so trend / EWMAC claims cluster as
  trend-following instead of falling through to `other`.
- **Data-granularity verification** (`penrose.data.granularity`). Infers a series' empirical sampling
  frequency from its index and flags a mismatch with the expected frequency (e.g. intraday bars where a
  rule assumes daily, which silently corrupts every downstream statistic). The input-side analogue of
  the existing output `bars_per_year`-vs-span check. `DataBundle.granularity_warnings()` surfaces it;
  advisory and fail-open by default (no verdict change).

### Fixed
- **Trusted operator modules now ship in every clone.** The public `.gitignore` (`modules/*`) was
  dropping the reviewed `crypto_funding_carry` and `macro_vol_btc` modules from published clones, so a
  fresh clone failed the `PROVENANCE-SHELF` eval invariant (92/93) even though the README documents both.
  The two trusted modules now ship (generated `_auto` modules stay ignored); a cold clone passes 93/93.
- **Graceful capacity on low-turnover strategies.** `capacity_ci` raised `OverflowError` converting an
  infinite modeled capacity (a strategy that barely trades drives turnover toward zero) into an integer,
  crashing the entire backtest. It now drops non-finite resamples and reports capacity as undefined,
  consistent with the fail-visibly contract. Regression-tested.
- **Public test bar.** A `test_cli` check read `Makefile.public`, which the public build renames to
  `Makefile`, so the shipped test failed in the distribution it ships to. It now reads whichever exists;
  the public pytest bar is a clean 137 passed / 2 skipped.

### Docs
- Quickstart uses the real clone URL and surfaces the process-conditional worked example as the
  recommended first reproduction; eval count corrected to 93/93 in AGENTS.md / CLAUDE.md.
- Companion-paper bibliographies verified against publisher / arXiv records.

## [0.2.0] - 2026-06-25

A correctness-and-coverage release. The evaluation-invariant suite, the calibration battery
(null + placebo + injection), and the unit tests are green. The headline is two verdict-lane
correctness fixes plus a real data unblock.

### Verdict integrity
- **Order-independent deflation denominator (5c).** The Deflated Sharpe multiple-testing count is now
  pre-registered as a per-family cohort before evaluation, instead of a running tally read at backtest
  time. Previously the same strategy could get a different verdict depending on whether it ran 1st or
  8th in its family (early members were under-deflated). Now every member deflates by the full family
  size, uniformly and race-free. This can only tighten verdicts (it closes a selection-bias hole); no
  existing eval outcome moved.
- **Module generation learns to be faithful (6c).** Claims are routed by type
  (descriptive-statistical / trading-strategy / structural-proposition) so a descriptive claim (e.g. an
  unconditional mean) is implemented as a statistic test, not a trading backtest. A pre-backtest
  fidelity gate flags unfaithful specs before the expensive run, and a fidelity-rejection memory feeds
  past divergences back into generation. Fidelity only ever demotes or blocks, never promotes.
- **Regime-scope declaration.** A claim can pre-register a declared regime and be tested fairly within
  it (adherence-gated), instead of being falsely killed as regime-fragile for concentrating where it
  intends to trade.
- **CPCV / overfitting kill-lens.** Combinatorial purged cross-validation (Lopez de Prado) added as an
  independent robustness axis next to the bootstrap, permutation, and walk-forward gates.
- **Actionable `underpowered` verdicts.** A verdict that can't resolve a realistic edge now reports how
  much more would resolve it, the marginal OOS trades still needed (or the cross-sectional breadth
  alternative), turning a dead-end label into a sequential next step.
- **Independent fidelity verifier (optional).** The fidelity refuter can route to a genuinely
  independent second LLM provider (configurable via `PENROSE_LLM_VERIFIER_*`), reducing the correlated
  blind spots of a model checking its own work; it falls back to the same provider by default, and each
  result records whether the check was independent.

### Data ("works out of the box" for more than crypto)
- **Catalog-derived domain awareness.** The relevance gate and spec generator read the data catalog at
  runtime, so adding a new-domain series (equities, rates, inflation, commodities) makes those theses
  testable and lets the generator request real series names instead of inventing them. Fail-open to the
  built-in behavior when no catalog is present.
- **Keyless long-history adapter (Stooq).** A 6th out-of-the-box data adapter: decades of daily
  equity/index data with no API key, filling the gap where the free Alpha Vantage tier (~100 bars)
  flipped equity theses to `insufficient_data`.
- **Conservative name-resolution.** Near-miss series names resolve only on a unique high-confidence
  match; ambiguous names miss (never a wrong-series resolution).
- **Auto-fetch the `needs_data` loop.** When a claim needs a series an enabled vendor can supply
  unambiguously, Penrose fetches it once and re-tests, instead of only logging the request. Bounded and
  conservative (never supplies a wrong/ambiguous series).
- **Panel adapter.** A `panel` catalog adapter type for resolution-outcome / microstructure data
  (daily event-date aggregation), the framework for the largest class of data-blocked theses.

### Learning surface (P9 firewall intact)
- **Cross-run principle distillation.** Structural-kill principles are now distilled across the whole
  decision corpus, not just within a single run, so recurring failure modes actually surface.
- **Propose-only read store.** An agent-readable record of "what Penrose has learned" (`status:
  proposed`), strictly separate from the approved brain, promotion still requires human P9 approval.

### Robustness & honesty
- Output directories are created on startup (fresh/CI/sandboxed clones no longer fail on a missing
  `reports/`).
- A fidelity-refuter network timeout degrades to "fidelity unknown" and continues, instead of killing
  the run; LLM timeouts are configurable per role; optional `--max-claims`.
- Re-running an unchanged source is idempotent (atomic supersede by source identity), instead of
  appending duplicate decisions.
- Strategy-class alias collisions no longer log spurious warnings.

### Agentic surface & tooling
- **Read-only MCP server** (`pip install penrose[mcp]`, `penrose-mcp`). Five read-only tools let an
  agent query verdicts, proposed principles, open data-requests, and pipeline status over the Model
  Context Protocol. It exposes operations, not escape hatches: nothing over MCP can approve a verdict
  (P9 stays human), write the corpus, or run anything. `mcp` is optional; the core never requires it.
- `penrose run --json` emits a single machine-readable result object (verdicts + principle), so callers
  no longer have to tail a log; `penrose run --claims <claims.json>` injects pre-built structured claims
  and bypasses the lossy P2 re-extraction round-trip.
- Make targets honor a `PY` override (e.g. `make eval PY=./.venv/bin/python`); `.PHONY` completed;
  stress-testing docs linked.
- The public-build pipeline is hardened: tracked-files-only staging (gitignored operator artifacts can
  never ship), fund-specific leak markers, a symlink guard, and a dry-run-by-default sync.

## [0.1.0] - 2026-06-24

- Initial public release of Penrose: an independent, power-aware falsification referee for
  quantitative trading claims (the full pipeline, the Deflated-Sharpe statistical core, a
  self-calibrated detector, data adapters over a bring-your-own contract, and two companion papers).
