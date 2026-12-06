# Customer Opportunity Desk

**An agentic decision-support prototype for customer growth teams.** Every week, AI agents find which shoppers of one store are likely to start buying at another store in the same retail group, design how to reach them, and, once a manager approves, measure whether it worked against a control group.

**[Live demo](https://customer-opportunity-desk.streamlit.app/)** · **[Concept note](https://claude.ai/artifact/DEZTMMYhQquuuJ8VY1Vr5U)**

> All data is synthetic. Al Waha Retail and its six stores (Fashion, Home, Sports, Beauty, Kids, Electronics) are fictional.

---

## The problem

Multi-brand retail groups in the GCC run many stores under one loyalty programme, yet most customers shop at just one. Each store team optimises its own customers, so nobody owns moving a shopper from one store to the next. Spotting the right store pairs is slow manual analysis, and cross-store campaigns are rarely measured properly, often with discounts that give the margin away.

## What it does

| Step | Who | What happens |
|---|---|---|
| 1. Find | **Analyst agent** (Claude) | Ranks store pairs by how much more likely one store's shoppers are to buy at the other, and explains the evidence |
| 2. Design | **Strategist agent** (Claude) | Compares channels and offers, message first and a discount only if it earns more margin, then drafts the customer message in English and Arabic |
| 3. Check | **Engine** (code) | Every number, consent and contact-frequency rules, discount ceiling, budget, control-group size |
| 4. Decide | **The manager** | Approves, edits or rejects in an inbox. Nothing is sent without approval |
| 5. Measure | **Engine** (code) | Simulated send; test vs control conversion, incremental gross margin, ROI, projected 12-month customer value |
| 6. Learn | **Memory** (code) + agents | Each measured result updates what the desk believes about every channel and discount; rejections and their reasons are remembered; the Strategist reads the history and says what it changed |

**It is not a chatbot.** It moves from information (what changed) to decision support (what to do, and why) to action (an approved, executed and measured campaign).

## Product decisions worth noting

- **Agents reason and write; code calculates.** Agents call engine tools for every figure, and an automatic check flags any number in their output that didn't come from a tool. In the first live run it caught the Strategist doing its own subtraction. The fix was a new `compare_options` tool, not a prompt tweak.
- **Incremental gross margin is the north star**, not revenue, so the system can't buy results with discounts.
- **Control groups are sized by a power calculation.** In simulation a fixed 10% control missed real lifts up to half the time. Most single cross-store campaigns are too small to read alone, so a permanent **10% global holdout** measures the programme as a whole.
- **Human approval for every action in v0.** More autonomy for low-risk actions is a roadmap step, earned through evaluation results.
- **Synthetic data with known answers.** Planted store affinities and true campaign effects let the evaluation test whether the agents find the signal and whether the measurement recovers the truth.

The full reasoning, evaluation framework, business case and roadmap are in the [concept note](https://claude.ai/artifact/DEZTMMYhQquuuJ8VY1Vr5U).

## The learning loop

A traditional recommender plans with fixed assumptions forever. The desk updates its assumptions from its own results.

- **The engine learns; the agents explain.** Expected uplift = *pair message effect* + *channel effect* + *store discount sensitivity* × discount. Each campaign's measured lift (with its standard error) updates these with Bayesian linear regression, so small noisy campaigns move beliefs less than big clean ones. Before any campaign it is exactly the planning assumption.
- **One test a week, at most.** A test is an option the desk is unsure about, with at least a 15% chance of beating the best-known option and an expected cost of no more than 40% of its margin. Tests are labelled for the manager. This is the explore-vs-exploit trade-off made explicit and budgeted.
- **Manager feedback is memory too.** Reject with a reason (discount too high, wrong channel for this store, timing); future options that repeat it are flagged and dropped.
- **Proof: 12 simulated weeks, learning vs a traditional recommender** (`python -m desk.simulate`). The simulated world has facts the plan doesn't know: Beauty shoppers barely respond to discounts, Home and Electronics shoppers respond strongly, and channels differ. A simulated manager has preferences the desk only learns through rejections.

| Over 12 weeks (200k synthetic customers) | Traditional | Learning desk |
|---|---|---|
| True net margin (median of 5 random worlds) | AED 611,916 | **AED 630,125 (+AED 18,209, +3%)** |
| Extra margin, range across 5 worlds | | +AED 152 to +AED 48,289, positive in 5 of 5 |
| Average share of the best possible margin each week | 83% | **86%** |
| Forecast error on campaigns sent (predicted vs true uplift) | 0.39 pts | **0.22 pts** (last 4 weeks) |

What it learned: Home is more discount-sensitive than planned (learned 0.16, true 0.16) and Beauty less (0.08 and falling, true 0.03), so it stopped discounting where discounts only give margin away.

**A finding about scale.** With 50k customers (about 2,000 people per campaign), one campaign's result is mostly noise: forecasts still improved, but the margin gain averaged only AED 1.8k and was negative in 2 of 8 worlds. At 200k it was positive every time. Learning loops need enough volume per test, or pooling across similar campaigns. That is a real design constraint for a retailer deciding whether this is worth building.

Simplifications: each week's audience is a fresh cohort of the same size; the stand-in agents in the simulation follow the same rules as the Claude agents (`--live` runs the real agents for about $2-3).

## First results

- The Analyst's top 3 were the **3 store affinities planted in the data**, found without access to the answer key.
- **Zero unsupported numbers** in agent output after the compare tool was added.
- Measured ranges contained the true planted effect in about **9 of 10** simulated campaigns.
- A weekly agent run takes **about 1 minute and roughly $0.20**.

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                  # 19 tests, no API key needed
export ANTHROPIC_API_KEY=...               # for live agent runs
python -m desk.agents                      # weekly agent run (starts from the desk's 12-week history)
python -m desk.simulate                    # 12-week learning simulation, mock agents, ~5 min
python -m desk.simulate --live             # same, with real Claude agents in the learning arm (~$2-3)
streamlit run app/streamlit_app.py         # the desk
```

`DESK_MOCK=1 python -m desk.agents` runs an offline stand-in with no API calls.

## Project layout

```
desk/synthetic.py   fictional retail group: 200k customers, purchases, consent, planted affinities and effects
desk/engine.py      deterministic engine: affinity, margin estimate, policy rules, control groups, measurement
desk/learning.py    campaign memory: Bayesian updating, weekly test budget, manager feedback
desk/agents.py      Analyst and Strategist agents (Claude tool use), number check, saved runs
desk/evals.py       scoring against the answer key: analyst picks, share of best possible action
desk/simulate.py    12-week simulation, learning desk vs traditional recommender
app/                Streamlit app: weekly inbox, performance dashboard, learning results
tests/              engine, agent loop, number-check and learning tests
```

## Assumptions to replace with real data

Messaging costs (AED 0.01 per email, 0.12 per SMS, 0.25 per WhatsApp message), AED 500 setup per campaign, and the planning-estimate uplift parameters are working assumptions. Only the test-vs-control comparison counts as a result.

---

Built by [Chandni Purswani](https://www.linkedin.com/in/chandni-purswani/) · Not affiliated with any real retailer.
