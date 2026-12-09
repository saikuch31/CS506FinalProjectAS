Video: https://www.youtube.com/watch?v=KffYCajxMFw

# Skill or luck? Who wins on Polymarket

CS506 Final Project · Alex Chappuis and Sai Kuchulakanti

Polymarket sells itself two ways: as a place to make money, and as a "source of truth" whose prices forecast better
than polls or the news. Both claims rest on one question: are the people who win there good at forecasting, or is it
a casino where a few get lucky?

Research question: Is winning on Polymarket skill or luck, and can the way a wallet trades tell us in advance who has skill?

| # | Goal |
|---|---|
| 1 | Are the prices accurate? |
| 2 | Is there skill beyond luck? |
| 3 | Can trading behavior predict skill? |

Main notebook: [`polymarket_all.ipynb`](polymarket_all.ipynb).

---

## Results summary

- Prices are accurate. Brier score 0.126 for trades made a day or more before close (0.25 = always guessing 50/50),
  and the calibration curve sits close to the diagonal. The money appears to be highly concentrated: the top 1% of wallets hold
  86% of all gains.
- The standard skill test is biased. The coin-flip test from Gómez-Cram et al. labels 36% of simulated *no-skill*
  favorite-buyers as "skilled." Our main test, the fair-price test, gives the expected 5%. On real wallets that trade
  mostly at extreme prices, the coin-flip test calls 38% skilled and the fair-price test 2%.
- No crowd of skilled traders, but a small group repeats. 3.2% of wallets pass the fair-price test (luck alone
  gives 5%). Wallets that pass in the first half are 2.7x as likely to pass again in the second half.
- Losing is the steadier pattern. 18% of wallets lose to the prices they pay by more than bad luck explains
  (anti-skilled), takers more often than makers. Removing linked bets barely changes the share (18.5% with every
  bet counted, 18.0% with one bet per event).
- Behavior predicts losers much better than winners. The same features predict who will be skilled next half with
  AUC 0.659, and who will be anti-skilled with AUC 0.759 (the gap is significant). The strongest behavior sign of a
  future loser is trading both sides of the same market.

---

## Repository layout

| Path | What it is |
|---|---|
| `Makefile`, `requirements.txt` | Build and run targets and pinned Python dependencies |
| `build_dataset.py` | Data collection: downloads markets and trades and writes `data_big/` (see [Data](#data)) |
| `polymarket_all.ipynb` | Main notebook: cleaning, skill tests, features, models, figures, results |
| `polymarket_nonsports.ipynb` | Same analysis restricted to politics, culture, tech and finance markets |
| `other notebooks/` | Side explorations, kept for reference: `polymarket_forensics.ipynb` and `polymarket_forensics_sai.ipynb` (insider-style wallets), `maker_taker_analysis.ipynb` and `group_pnl.ipynb` (makers vs. takers; profit by wallet group). They were written to run from the repository root, so move one up a level to re-run it |
| `tests/test_build_dataset.py` | Tests for the data builder: schema, trade reconciliation, zero-sum profit, paper formula |
| `figures/` | Figures. The main notebook writes `final_01` to `final_12` here; the numbered figures `01` to `11` and the `group_pnl/` and `maker_taker/` folders come from the notebooks in `other notebooks/` |
| `results/` | Saved tables and `final_results.json`, which holds every number in the summary; `group_pnl_summary.json`, `maker_taker_summary.json` and `summary.json` come from the notebooks in `other notebooks/` |
|  |

`data_big/`, `data/` and `.venv/` are not in git (they're in `.gitignore`).

---

## Build and Reproduce Instructions

These commands should be run in the repository root. Our virtual environment was created with Python 3.14 on MacOS.
Initially, the data build requires internet access to the Polymarket Gamma API and Hugging Face.

```bash
make setup
make
```

- `make setup` creates or updates `.venv` and installs the pinned dependencies. If you have an existing virtual environment, you can use `make`instead.
- `make data` builds the November 2025 dataset in `data_big/`. It downloads about 60 daily trade files.
  Use `make -B data` to fetch the data again. If there are any missing trade days, you can check `data_big/cleaning_log.json` for
  profit reconciliation before comparing results.
- `make run` executes `polymarket_all.ipynb` with the project Python kernel and writes
  `results/polymarket_all.executed.ipynb`, `results/final_results.json`, and the 12 figures in `figures/`.
- `make test` runs the data-builder tests.

The first analysis run performs 1,000 simulations per wallet for each skill test. For better efficiency, later runs can reuse
`results/final_v2_wallets.parquet`, `results/final_v2_calibration.parquet`, and `results/final_v2_meta.json`.
Set `REBUILD = True` in the notebook's setup cell before running after a data refresh or changing cleaning or
skill-test settings. The analysis uses seed 506. Compare `results/final_results.json` with the results below.

---

## Data

Source: The public Polymarket dataset released by Akey et al. (2026) on Hugging Face
(`vgregoire/polymarket-users`)-- which reconciles on-chain trades, plus market and event information from Polymarket's
Gamma API-- The trade files contain execution prices, quantities, and maker and taker addresses needed to
measure wallet behavior. Gamma supplies the event grouping and settled outcomes needed to score those trades.
`build_dataset.py` collects and joins the two sources:

1. Events, markets and outcome tokens from the Gamma API for events active in November 2025 (sports, politics,
   culture, tech). A market's winner is recorded only if it settled cleanly at $1 / $0; otherwise it is left empty.
2. Trades for those markets from the Hugging Face daily files, from 30 days before the start (so markets that
   opened in October have their full history) through the end of November.
3. Match trade records to selected outcome tokens or market IDs. The builder logs unreadable daily files and
   stops if it cannot read any.
4. Per-wallet profit: each trade becomes two rows, one for the taker and one for the maker. Settled
   positions are paid out at $1 / $0; open positions are valued at their last price. Profit sums to zero across
   wallets, which is checked in `data_big/cleaning_log.json` and in the tests.

For our project scope, our initial dataset consisted of 7,523,893 trades, 28,414 markets in 7,374 events, 304,198 wallets before cleaning. This dataset consisted of mostly sports trades.

---

## Data cleaning

Section 2a of the main notebook (`load_and_clean`, `fair_price_test`) and `build_dataset.py`.

| Step | Rows affected |
|---|---|
| Drop trades under 0.01 shares | 85 trades |
| Drop trades where maker = taker | 0 trades |
| Drop markets that opened before our first day of data | 502 markets, 805,459 trades |
| Split the month at the median market end date (2025-11-17 03:23 UTC) | 3,214,845 / 3,503,504 trades |
| Leave out unresolved markets from calibration and skill tests |
| Leave out market makers from skill tests (100+ markets, 70%+ of volume as maker, both sides in 70%+ of markets; 65 and 85 wallets) |
| Test a wallet only with 10+ resolved events |
| Fair test: score only positions held to resolution |
| Fair test: keep one bet per event (the wallet's largest) |
| Clip prices paid to 0.005–0.995 |

### Additional Data Handling

- Skewed sizes: trade size and trades per day are log-scaled before modeling.
- Extreme scores: the first-half skill score is capped at ±5 so a few wallets don't dominate.
- Missing feature values (for example, no resolved trades for `excess_hit_rate`) are filled with the median
  inside each cross-validation fold.
- About a third of the model's wallets (3,064 of 9,644) have no first-half skill score, because they had fewer than
  10 events then. We checked that they are not a different group: their second-half skilled and anti-skilled rates are
  about the same as everyone else's.
- Noisy label: "skilled in the next two weeks" is a noisy target. Its score correlates only 0.33 between halves.
  We report how much that limits any model (see [Limitations](#limitations-and-failure-cases)).

---

## Feature extraction

Each wallet is described by its first-half trades only. We selected eight behavior features from 34 candidates
(the full set moved AUC by less than 0.01) and added the first-half fair-price score as a ninth input.
The behavior features follow Akey et al. (2026).

| Feature | Definition | Why it might matter |
|---|---|---|
| `frac_extreme_price` | Share of trades at prices under 10¢ or over 90¢ | Distinct styles of betting |
| `avg_price_traded` | Volume-weighted average price paid | Cheap "low-chance" vs. expensive favorites |
| `avg_trade_volume` | Average trade size in shares (log-scaled) | Bigger bets may mean more conviction or more money |
| `trades_per_day` | Trades per active day (log-scaled) | Bots and professionals trade often |
| `frac_maker_volume` | Share of volume from posted limit orders | Akey et al.: makers earn the spread, takers pay it |
| `frac_both_sides` | Share of markets where the wallet traded both outcomes | Hedgers and flippers do this; bettors pick a side |
| `frac_held_to_end` | Share of positions still open when the market resolved | Betting on the outcome vs. trading the price |
| `excess_hit_rate` | Volume-weighted average of (won − price paid), trades restated as buys | Track record: did it beat the odds so far? |
| `z_fair_train` | First-half fair-test score: profit divided by its standard deviation under fair outcomes | Track record that accounts for price and bet size |

Labels (second half, fair-price test, one bet per event): skilled if p < 0.05, anti-skilled if p > 0.95,
and the continuous skill score z.

---

## The skill tests

Both tests ask: if this wallet had no skill, how often would it do this well by chance? A wallet is skilled if it
beats 95% of 1,000 no-skill replays (p < 0.05) and anti-skilled if 95% of the replays beat it (p > 0.95). With no
skill anywhere, 5% of wallets land in each group by luck.

- Coin-flip test (Gómez-Cram et al.): keep each event's profit but give it a random sign. This treats every bet
  as 50/50. A wallet buying favorites at 95¢ wins almost every time, so the test reads that as skill.
- Fair-price test (our main test; Gómez-Cram et al. use it as a robustness check in their Appendix B.2): replay
  each position with the market resolving Yes at exactly the probability the wallet paid. Section 4b proves the
  difference with a simulation of no-skill wallets.

---

## Model training and evaluation

| Piece | Choice |
|---|---|
| Wallets | 3+ trades in the first half and fair-tested (10+ events) in the second half: 9,644 wallets |
| Inputs | The 9 features above, first half only |
| Targets | Skilled next half (2.9% of wallets); anti-skilled next half (19.1%); skill score next half |
| Pipeline | Median imputation → standardization → model, fit inside each fold |
| Models | Logistic regression (C = 0.5) for skilled and for anti-skilled; gradient boosting (300 trees, learning rate 0.05, 31 leaves, 40 wallets per leaf) as a check for curves and interactions; ridge regression (alpha = 10) for the skill score |
| Baselines | Past profit; past skill (first-half fair-test p-value); taker share (for anti-skilled) |
| Validation | 5-fold cross-validation across wallets (stratified for the classifiers). Each out-of-fold prediction uses first-half features from a held-out wallet. Training labels come from the second half of the other wallets |
| Metrics | ROC AUC for the classifiers (suited to rare positives); rank correlation and R² for the skill score; hit rate in each tenth of wallets ranked by score |
| Uncertainty | 1,000 bootstrap resamples of wallets for 95% intervals; a gap between two models counts as real only if its paired interval excludes 0 |

Why these models? We need to know which behaviors matter and in which direction, so the main model is logistic
regression: one readable weight per feature. With only about 280 skilled wallets, a flexible model has too little to
learn from; gradient boosting tests that, and it didn't do any better. Ridge regression uses every wallet's score instead of a
yes/no label. The anti-skilled target has about 1,800 positive examples, which is why it can be predicted much better.

We first tried predicting the top 20% of wallets by return. The same features predicted the bottom 20% just as well
(AUC 0.666 vs 0.663), so that target actually measured risk-taking, not skill (Section 5a).

---

## Results

### Are the prices accurate? Yes.

- Brier score: 0.157 on all trades and 0.126 on trades made 24h+ before close (0.25 = a constant 50/50 guess).
  The calibration curve tracks the diagonal.
- Concentration: the top 0.1% of wallets hold 64% of gains and the top 1% hold 86%; 51% of wallets ended the month
  with a profit.
- Gains follow the money: in the second half, the top 1% of wallets by money bet place 84% of all dollars, and the
  top 1% by profit hold 87% of gains. The first half's top 1% earners pass the fair test in the second half 6.8% (±2.5)
  of the time, against 2.9% of all wallets: some edge, but not clearly above the 5% luck gives (Section 3b).

### Is there skill beyond luck? Much less than we thought.

| Test | Skilled, 1st / 2nd half | Anti-skilled, 1st / 2nd half |
|---|---|---|
| Coin-flip | 7.4% / 7.3% | 5.9% / 6.1% |
| Fair-price, every bet counted | 3.3% / 3.0% | 18.5% / 17.8% |
| Fair-price, one bet per event (main) | 3.2% / 3.1% | 18.0% / 17.4% |
| Luck alone | 5% | 5% |

- Does passing repeat? Wallets skilled in the first half are skilled again 7.3% (±3.1) of the time, against 2.7%
  for any wallet: 2.7x as likely. The fair-test score's rank correlation between halves is 0.33 (coin-flip test: 0.14).
- The whole crowd leans toward losing. 63% of tested wallets did worse than their prices predicted (50% if prices
  were fair), and the median skill score is −0.39. The histogram of fair-test p-values slopes up toward p = 1. That lean is why the p-value spread cannot count skilled wallets (Section 4e), so repetition is our evidence for
  skill.
- Who loses? 20.5% of pure takers are anti-skilled, against 11.3% of pure makers, as Akey et al. found. But even
  pure makers, who earn the spread, are anti-skilled more than twice as often as luck gives, and taker share alone barely
  predicts who will lose (AUC 0.526), so paying the spread is not the whole story.

### Can trading behavior predict skill? Modestly. It predicts losers much better.

| Model (second half) | Skilled: AUC (95% CI) | Anti-skilled: AUC (95% CI) |
|---|---|---|
| Past profit | 0.546 | |
| Past skill | 0.613 | 0.674 |
| Taker share | | 0.526 |
| Logistic, behavior only | 0.621 | 0.734 |
| Logistic, behavior + track record | 0.659 (0.628–0.691) | 0.759 (0.747–0.772) |
| Gradient boosting | 0.640 | |

- Skilled: the model beats past skill alone, but its top 10% are skilled only 6.5% of the time (vs 2.9% overall).
  It works as a filter, not a label.
- Anti-skilled: the lose model beats the win model on the same wallets (paired bootstrap) and beats taker share
  alone. Its top 10% are anti-skilled 58% of the time, against 19% overall, and its bottom 10% only 5%. Largest weights:
  trading both sides of a market (+0.52), past fair-test score (−0.63), maker share (−0.28), holding to resolution
  (−0.27).
- Skill score: ridge regression reaches rank correlation 0.347 (0.327–0.365) against 0.238 for the past score
  alone, and explains 17% of the variation. Ranked by the model, the bottom tenth average a score of about −1.8 next
  half and the top tenth about 0, so this model also mainly sorts wallets by how much they will lose.

### Outside sports (`polymarket_nonsports.ipynb`)

Same analysis on politics, culture, tech and finance markets in the same November data. The coin-flip bias is even
larger: 37% of tested wallets look "skilled" under it, against 2.6% under the fair test. The losing crowd mostly
disappears (7.1% anti-skilled, close to luck), so it is largely a sports pattern. With only 463 tested wallets and 10
skilled ones, the models there are too noisy to read.

---

## Visualizations

The main notebook saves 12 figures to `figures/`. Compare observed win rates with traded prices in the
calibration curve, then use the no-skill simulation to see how often each test flags wallets that only buy
favorites. The AUC plot compares models with baselines and shows 95% confidence intervals. The decile
plots show how often wallets actually pass the skill test at different model scores.

| File | Shows |
|---|---|
| [final_01_prices_and_gains](figures/final_01_prices_and_gains.png) | Calibration curve; share of gains held by the top x% of wallets |
| [final_02_test_bias_simulation](figures/final_02_test_bias_simulation.png) | No-skill simulation: coin-flip vs. fair-price test, by trading style |
| [final_03_skill_tests_real_data](figures/final_03_skill_tests_real_data.png) | Skilled rate by extreme-price trading; does skill repeat? |
| [final_04_makers_vs_takers](figures/final_04_makers_vs_takers.png) | Skilled and anti-skilled share by maker share |
| [final_05_p_value_spread](figures/final_05_p_value_spread.png) | Histogram of fair-test p-values against the flat line fair prices would give |
| [final_06_return_target_check](figures/final_06_return_target_check.png) | Why "top 20% by return" is the wrong target |
| [final_07_model_auc](figures/final_07_model_auc.png) | AUC with 95% CIs for every skill model and baseline |
| [final_08_model_deciles](figures/final_08_model_deciles.png) | Skilled rate in each tenth of wallets ranked by the model |
| [final_09_model_weights](figures/final_09_model_weights.png) | Logistic regression weights |
| [final_10_skill_score_model](figures/final_10_skill_score_model.png) | Predicted vs. actual skill score by tenth |
| [final_11_who_will_lose](figures/final_11_who_will_lose.png) | Win vs. lose AUC; anti-skilled rate by lose-model score |
| [final_12_gains_vs_money](figures/final_12_gains_vs_money.png) | Gains vs. money bet; do first-half top earners pass the test next half? |

---

## Limitations and failure cases

- One month, mostly sports. Skill "repeating" means two weeks to the next two weeks.
- A wallet is not a person. One trader can run many wallets.
- Noisy label. The fair-test score correlates only 0.33 between halves, so much of next half's label is luck and
  no model can predict it closely.
- The skill classifier is wrong most of the time. In its top 10%, skilled and non-skilled wallets look alike on
  every feature (Section 5g): behavior narrows the search but does not identify skill.
- One bet per event discards information. It removes linked bets but ignores smaller ones, so the test has less
  power to find small edges.
- The fair test only scores positions held to resolution, not buy-low/sell-high trading gains, and it is cautious
  for wallets with few heavy-favorite bets.
- Trading profit only. Polymarket's liquidity rewards to market makers are not in the data.


Next steps: model how markets inside one event move together, so the test can use every bet; more months, to see
whether the repeat passers last; score trading gains, not only outcomes.

---

## References

- Gómez-Cram, Guo, Jensen and Kung (2026). *Prediction Market Accuracy: Crowd Wisdom or Informed Minority?* SSRN 6617059.
- Akey, Grégoire, Harvie and Martineau (2026). *Who Wins and Who Loses in Prediction Markets? Evidence from Polymarket.*
  SSRN 6443103. Dataset: Hugging Face `vgregoire/polymarket-users`.
- InGenius (YouTube). How 0.1% of Users Win 65% of the Money on Polymarket. https://www.youtube.com/watch?v=CTUqmUHvd2Y
