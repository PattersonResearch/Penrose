# Penrose: Competitive Landscape & Academic Foundation

This document records the tools, papers, and theoretical frameworks relevant to
Penrose's development. It is a reference for understanding where Penrose fits
in the quantitative validation landscape.

Last updated: 2026-07-26.

---

## Table of contents

1. [What Penrose does](#1-what-penrose-does)
2. [Competitive landscape](#2-competitive-landscape)
3. [Key academic papers](#3-key-academic-papers)
4. [What Penrose does that others don't](#4-what-penrose-does-that-others-dont)
5. [What others do that Penrose doesn't](#5-what-others-do-that-penrose-doesnt)
6. [How Penrose fits into a broader research process](#6-how-penrose-fits-into-a-broader-research-process)

---

## 1. What Penrose does

Penrose is a falsification-first research engine. It is **not** a backtester and
**not** an alpha generator. Given a quantitative claim (from a paper, a note, or a
tweet), it reconstructs the claim into a runnable test and then tries to **kill** it,
reporting what survived and what did not and why.

- Reconstructs a claim into a frozen, auditable test module (claim to module), with
  an independent fidelity verifier checking that the reconstruction matches the claim.
- Scores the out-of-sample result with a **deflated Sharpe ratio** (a multiple-testing
  correction) against a family-scoped search denominator.
- Issues a **power-aware verdict** that separates "no edge" from "not enough data to
  tell": `kill`, `underpowered`, `watch`, `research-supported` (plus routing states
  such as `needs_review` and `needs_data`).
- Applies robustness and realism gates: placebo and power calibration, 3-fold
  sign-stability, walk-forward, purged / combinatorial cross-validation, regime
  partitions, tail / widow-maker and implausibility gates, and a cost / execution-realism
  gate.
- Confirms promising survivors on a **single-use locked holdout** that burns after one
  consultation, so the confirmation sample cannot be reused.
- Records a reproducibility receipt for every verdict and gates promotion behind a
  **human firewall** (P9): nothing enters the corpus without a human approver.
- Builds a **corpus of invalidations** (what did not survive), not a corpus of alpha.

The pipeline runs in nine stages (P1 to P9). See [GATES.md](GATES.md) and
[OPERATING.md](OPERATING.md) for the stage map and the full list of safety invariants.

---

## 2. Competitive landscape

### 2.1 Academic gold standard: López de Prado's stack

**Deflated Sharpe Ratio (DSR)**
- Corrects Sharpe for selection bias under multiple testing + non-normality.
- Paper: Bailey & López de Prado (2014).
- The single most important correction for multiple testing. Penrose uses it as its
  core out-of-sample scoring statistic.

**Probability of Backtest Overfitting (PBO)**
- Measures whether IS-optimal strategies systematically underperform OOS.
- Paper: Bailey et al. (2014). Defines PBO and CSCV.
- The foundational paper for measuring overfitting probability.

**Optimal Number of Clusters (ONC)**
- Estimates effective number of independent trials when strategies are correlated.
- Paper: López de Prado & Lewis (2018).
- Enables DSR computation without knowing the exact trial count. Penrose instead uses
  a conservative, family-scoped search denominator.

**CPCV (Combinatorial Purged Cross-Validation)**
- Gold standard for time-series cross-validation with embargo periods.
- Paper: López de Prado (2018). Penrose runs a purged / combinatorial CV pass.

### 2.2 Open-source tools

**backtest-audit** (Python library)
- URL: `github.com/Aliipou/backtest-audit`
- Implements DSR, PBO (CPCV), Monte Carlo permutation, walk-forward validation,
  regime-conditional audit (LOW_VOL/NORMAL/HIGH_VOL), 7 stress scenarios,
  economic significance testing, parameter sensitivity.
- Returns PASS/WARN/FAIL + continuous risk score.
- Closest to Penrose in intent, but audits a supplied backtest rather than
  reconstructing a claim, and has no power-aware verdict or single-use holdout.

**backtester-mcp** (MCP-native engine)
- URL: `github.com/bcosm/backtester-mcp`
- Bootstrap Sharpe CI, DSR, PBO (perturbation-based), walk-forward,
  3 execution scenarios.
- AI-agent-native interface (unique).

**Keystone** (research-grade framework)
- URL: `github.com/pancakes9798/Keystone`
- Pre-registered experiments, DSR, PBO, CPCV, locked holdout, honest reporting.
- ~20 experiments on survivorship-free S&P 500 universe.
- Shares Penrose's emphasis on pre-registration and a kill-log.

**deflated-sharpe** (Python library)
- URL: `github.com/mnemox-ai/deflated-sharpe`
- Pure Python DSR, min backtest length, Benjamini-Hochberg FDR.
- Live `RegimeDecayDetector` (Bayesian win rate decay + drawdown exceedance +
  Mahalanobis OOD detection).

**quant-backtest-framework** (yakub268)
- URL: `github.com/yakub268/quant-backtest-framework`
- Walk-forward optimization, Monte Carlo permutation, CPCV, DSR,
  stress testing against 6 historical crises, GO/NO-GO gate.

**AlphaSuite** (rsandx)
- URL: `github.com/rsandx/AlphaSuite`
- Full platform with walk-forward analysis, Bayesian optimization,
  ML integration (LightGBM), Streamlit UI.

### 2.3 Commercial tools

**Build Alpha**
- URL: `buildalpha.com`
- Monte Carlo permutation testing for trading strategies.
- Closest to Penrose's placebo test concept. Commercial, not open.

**aligrithm.com**
- 25-metric validation panel including regime-conditional analysis,
  capacity/volume testing.

### 2.4 Narrative drift detection

These tools work on linguistic drift, a different problem from Penrose's quantitative
falsification. Included for context.

**FilingDrift**
- URL: `filingdrift.com`
- Detects linguistic drift in SEC filings (10-K/10-Q).
- Corpus-normalized scoring of year-over-year language change.
- Flags distress early (flagged SVB 14 days before collapse).

**InvestMate**
- Tracks living investment theses, detects when actions contradict stated
  rationale, grades positions on process quality.

---

## 3. Key academic papers

### Backtesting & Overfitting

| Paper | Authors | Year | Key contribution |
|-------|---------|------|------------------|
| "The Probability of Backtest Overfitting" | Bailey, Borwein, López de Prado, Zhu | 2014 | Defines PBO and CSCV |
| "The Deflated Sharpe Ratio" | Bailey & López de Prado | 2014 | Corrects Sharpe for multiple testing |
| "Detection of False Investment Strategies" | López de Prado & Lewis | 2018 | ONC algorithm |
| "Pseudo-Mathematics and Financial Charlatanism" | Bailey et al. | 2014 | Min backtest length |
| "Backtesting" | López de Prado | 2015 | Most published backtests are flawed |

### Multiple Testing & False Discoveries

| Paper | Authors | Year | Key contribution |
|-------|---------|------|------------------|
| "p-Hacking: Evidence from Two Million Trading Strategies" | Chordia, Goyal, Saretto | 2020 | ~20% of data-mined strategies have \|t\| > 2.0 by chance |
| "Spurious Predictability in Financial Machine Learning" | Nikolopoulos | 2026 | Falsification audit testing |
| "False Discoveries in Financial Economics" | Harvey, Liu, Zhu | 2016 | t-statistic threshold of 3.0 |
| "A Backtesting Protocol in the Era of Machine Learning" | Harvey et al. | - | 10-category protocol |

### Skill vs Luck

| Paper | Authors | Year | Key contribution |
|-------|---------|------|------------------|
| "Hedge Funds: The Good, the Bad, and the Lucky" | Chen, Cliff, Zhao | 2017 | Only ~2.7% of hedge funds are truly skilled |
| "False Discoveries in Mutual Fund Performance" | Barras, Scaillet, Wermers | 2010 | 0.6% skilled, 24% unskilled, 75.4% zero-alpha |
| "Luck versus Skill in Evaluating Hedge Fund Managers" | Malladi | 2020 | 2.68% skilled, 33.20% unskilled |

---

## 4. What Penrose does that others don't

| Differentiator | Penrose | Closest competitor |
|---|---|---|
| Reconstructs a claim from a paper/note into a runnable test (claim to module) | Yes | Others audit a backtest you supply |
| Independent fidelity verifier (checks the reconstruction matches the claim) | Yes | No equivalent |
| Power-aware verdict: separates "no edge" from "underpowered" | Yes | Others return pass/fail without a power axis |
| Two-axis verdict: statistical survival kept distinct from execution realism | Yes | Usually collapsed into one score |
| Single-use locked holdout that burns after one consultation | Yes | Keystone has a locked holdout; single-use burn is unique |
| Human firewall: nothing enters the corpus without a human approver | Yes | No tool enforces this |
| Reproducibility receipt per verdict | Yes | Rare |
| Builds a corpus of invalidations (what did not survive) | Yes | Others build alpha libraries |

---

## 5. What others do that Penrose doesn't

| Gap | Who does it | Why it matters |
|---|---|---|
| Live / online decay monitoring | deflated-sharpe (`RegimeDecayDetector`) | Penrose is offline falsification; it does not monitor a live strategy for degradation |
| ONC-style clustering for effective trial count | López de Prado & Lewis | Penrose uses a conservative family-scoped search denominator instead of clustering correlated trials |
| Broad optimization / ML tooling (Bayesian opt, LightGBM) | AlphaSuite | Penrose deliberately does not optimize; searching for the best fit is the failure mode it guards against |
| Narrative / linguistic drift detection | FilingDrift, InvestMate | A different problem (language, not statistics); out of scope for Penrose |

---

## 6. How Penrose fits into a broader research process

```
Research sourcing
        │
        ▼
    ┌──────────────┐
    │ Qualitative   │  qualitative theses: does the story check out?
    │ referee layer │  kill-first, pre-registration, pattern library
    └──────┬────────┘
           │ numeric sub-claims delegated to Penrose
           ▼
    ┌──────────────┐
    │   Penrose     │  quantitative claims: does the math survive falsification?
    │               │  reconstruct, deflate, power-aware verdict, confirm
    └──────┬────────┘
           │ verdicts flow back as evidence
           ▼
    Qualitative roll-up → thesis outcome → human allocation decision
```

- A qualitative referee layer handles mechanisms, narratives, and causal claims.
- Penrose handles quantitative validation: reconstructing claims, deflating for
  multiple testing, and issuing power-aware verdicts.
- The qualitative layer delegates numeric sub-claims to Penrose, and Penrose verdicts
  flow back as evidence in the qualitative adjudication.
- The combined system enforces rigor in both reasoning and numbers.
