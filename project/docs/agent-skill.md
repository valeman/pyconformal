# AI Agent Skill

`pyconformal` ships an open-standard **Agent Skill** ([`skills/pyconformal/SKILL.md`](https://github.com/valeman/pyconformal/tree/main/skills/pyconformal)) so AI coding agents—**Claude Code**, **Cursor**, **Codex**, **Antigravity**, **Gemini CLI**, and **GitHub Copilot**—know exactly which of the 80 conformal methods to pick for a given dataset, regime, and guarantee.

## Install

=== "Universal (`npx skills`)"

    ```bash
    npx skills add valeman/pyconformal
    ```

=== "Claude Code"

    ```bash
    git clone --depth 1 https://github.com/valeman/pyconformal.git /tmp/pyconformal
    cp -r /tmp/pyconformal/skills/pyconformal ~/.claude/skills/pyconformal
    ```

=== "Antigravity / Codex / Workspace"

    ```bash
    git clone --depth 1 https://github.com/valeman/pyconformal.git /tmp/pyconformal
    # Project workspace (Antigravity, Codex, Gemini CLI)
    mkdir -p .agents/skills
    cp -r /tmp/pyconformal/skills/pyconformal .agents/skills/pyconformal
    # Or global for Antigravity:
    # mkdir -p ~/.gemini/config/skills && cp -r /tmp/pyconformal/skills/pyconformal ~/.gemini/config/skills/pyconformal
    ```

=== "Cursor"

    ```bash
    git clone --depth 1 https://github.com/valeman/pyconformal.git /tmp/pyconformal
    mkdir -p .cursor/skills
    cp -r /tmp/pyconformal/skills/pyconformal .cursor/skills/pyconformal
    ```

## What is inside

The skill uses **progressive disclosure** so it adds minimal tokens to your agent's context window:

- **`skills/pyconformal/SKILL.md`** — top-level task router, uniform `fit` / `calibrate` / `predict_*` / `run` pattern, 7 non-negotiable guarantee & pitfall rules (calibration leakage, drift vs. exchangeability, `clip=True`, IQR collapse, small strata), and a verification snippet.
- **`skills/pyconformal/references/tabular-regression.md`** — decision matrix for Split, Mondrian, Normalized, `QB-Mondrian`, `RLCP`/`LCP`/`RW-LCP`, `ConditionalConformalRegressor`, Weighted, CV+/Jackknife+, Full, CQR, `AS-MQCQR`/`MS-MQCQR`, CIR/CTI, Copula/Ellipsoidal, Survival, and Causal ITE.
- **`skills/pyconformal/references/classification-and-prob.md`** — Split, Mondrian, Class-conditional, Clustered, Label-shift, Graph (`DAPS`/`CF-GNN`), 5 scores (`LAC`/`APS`/`RAPS`/`SAPS`/`SOCOP`), `VennAbers`, `CPS`, and distribution-valued outcomes.
- **`skills/pyconformal/references/timeseries-and-panels.md`** — decision matrix across all 45 time-series classes (`CSPAuto`, `RCI`, `DtACI`, `AgACI`, `ConformalPID`, `DynaMQCQR`, `MultiQT`, `EnbPI`/`SPCI`/`KOWCPI`, multi-step) plus `WeightedTQA` and `PanelPredictiveSystem`.
- **`skills/pyconformal/references/risk-xai-vision-llm.md`** — `ConformalRiskControl`, `LearnThenTest`, `ConformalDecisionControl`, `ConformalSelector`, `ConformalEPredictor`, `ConformalLanguageFilter`, `ConformalObjectDetector`, anomaly/martingales, `CalibratedExplainer`, and `pyconformal.evaluation` diagnostics.

## Drift-proof by CI

Every pull request runs `project/tests/test_agent_skill.py`, which validates the skill's YAML frontmatter, checks all relative links, and asserts that every public estimator class in `pyconformal.__all__` is documented in the skill with zero stale or hallucinated symbol names.

See also [`llms.txt`](llms.txt) for a single-file LLM summary.
