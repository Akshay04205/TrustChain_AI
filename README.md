# TrustChain AI (SNH-AI-05)

A self-auditing decision engine for DevOps incidents. It recommends an action (ROLLBACK, RESTART or IGNORE), shows the evidence **for and against** it, admits when it is unsure, hands risky cases to a human, and updates how much it trusts each data source after it learns the outcome. Every decision is saved as a machine-readable trace that can be replayed.

## What it does

| Area | What is implemented |
|---|---|
| Evidence provenance | Every signal has a source, a trust score, a stance (supports / contradicts / neutral / missing) judged against the recommended action, and a trust-weighted influence value |
| Decision score | Random Forest probability adjusted for conflicts, missing data, contradicting evidence and source trust (a transparent heuristic, **not** a calibrated probability) |
| Missing data and conflicts | Missing signals and disagreeing signals lower the score and can trigger human review |
| Policy gates | Four gates (score, missing data, conflicts, payments restart rule). Any failed gate sends the case to a human |
| Feedback learning | FIXED / FAILED updates source trust once per source per incident. Duplicate feedback is blocked |
| Audit and replay | One JSON trace per decision, including the trust scores and model version used. Replay re-runs the saved input and checks that the same decision comes out |
| Reliability | Input validation, atomic file writes, recovery from a damaged trust file, clear errors if the model cannot load |

TrustChain **recommends only**. It does not execute any rollback or restart.

## Setup

Tested on Python 3.12 with the versions pinned in `requirements.txt` (scikit-learn 1.8.0, pandas 2.2.3, joblib 1.5.3, Streamlit 1.68.0).

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Windows PowerShell may block activation. If so, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The included `model.pkl` was built with the pinned scikit-learn version. If you use a different version, rebuild it with `python model.py` (silent; metrics appear in the **Model Metrics** tab).

## Tests

```bash
python -m unittest -v test_trustchain.py
```

15 tests cover validation, duplicate feedback, trust updates, stance labels, damaged files, and replay (identical, edited trace, changed model, unusable trace).

## 3-minute demo

1. **Decision tab.** Select *Bad deploy* and analyze. Show the green banner, the "Why" sentence, the evidence table (stance and influence) and the evidence graph.
2. Select *Conflicting signals*. Show the red banner, the conflict and the blocked policy gate.
3. Select *Missing telemetry*. Show that absent signals lower the score and force human review.
4. Back on *Bad deploy*, click **Mark FAILED**. Show the trust table (before → after) and that a second click is blocked.
5. Analyze *Bad deploy* again. The score is lower because the supporting sources are trusted less.
6. **Audit Replay tab.** Click **Replay all decisions** and show that every saved decision replays identically.
7. **About tab.** Show the comparison with a plain ML model and the "today vs next" table. State the limits below.

## How the score is built

`final score = (model probability - conflict penalty - missing penalty - contradiction penalty) x evidence factor`

The evidence factor combines average source trust and how well the evidence agrees with the recommendation. The exact numbers for every decision are in the **Decision-score breakdown** table and the JSON trace.

## Limitations

- Training and evaluation data are **synthetic**. The metrics (including 100% accuracy) do not show real-world performance.
- The decision score is a heuristic, not a calibrated probability that the action is correct.
- Feedback attribution is heuristic: sources that supported a failed action lose trust. Sources that contradicted it are not rewarded.
- Signal rules are hand-written. For example, a healthy database counts as pointing to IGNORE, so it shows as "contradicting" a ROLLBACK recommendation.
- Replay proves a saved decision is reproducible from its saved input, trust scores and model version. It does not prove the decision was correct.
- JSON / JSONL storage is for a single-process demo, not concurrent production use.
- Only load a trusted `model.pkl`: joblib/pickle files can execute code.

## Files

| File | Job |
|---|---|
| `app.py` | Streamlit dashboard (Decision, Model Metrics, Audit Replay, About) |
| `audit.py` | Decision pipeline, plain-language explanation, JSONL traces, replay, evidence graph |
| `evidence.py` | Evidence rules, trust scores, conflicts, missing data, score breakdown, policy gates, validation |
| `feedback.py` | Outcome recording, duplicate blocking, trust updates |
| `model.py` | Trains and loads the calibrated Random Forest, saves held-out metrics |
| `data.py` | Generates the synthetic incident data |
| `test_trustchain.py` | Unit tests |
