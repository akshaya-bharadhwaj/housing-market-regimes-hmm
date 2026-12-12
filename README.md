# Housing-Market Regimes with Hidden Markov Models

**DATA 275P Final Project** · Akshaya Bharadhwaj, Ana Nguyen, Nisarga Patil, Shrinidhi Prasanna · December 2026

Do housing markets shift "mood" *before* home prices turn? This project fits a pooled Gaussian Hidden Markov Model (HMM) to seller-behavior indicators from Zillow for 50 large U.S. metros (April 2018 – September 2026) and tests whether switches between hidden market regimes come before turning points in Zillow Home Value Index (ZHVI) growth.

## Research question

> Do latent housing-market regimes, inferred from seller-behavior indicators, shift before turning points in ZHVI growth, and if so, by how many months?

Secondary question: do individual indicators (inventory, days to pending, price cuts, sale-to-list) lead ZHVI growth on their own?

## Key findings

| | Result |
|---|---|
| Regimes found | 3 persistent regimes: **hot sellers' market** (2020 – mid-2022), **cooling / balanced** (mid-2022 – mid-2025), **slow / buyer-leaning** (2018–2020 and July 2025 onward) |
| Persistence | 95–96% monthly chance of staying in the same regime (about 2 years per spell) |
| HMM vs memoryless GMM | HMM wins on held-out future months (−4.73 vs −5.63 log-likelihood per observation) and held-out metros (−3.84 vs −4.63) |
| Early warning? | **No.** Cooling signals: 72% precision / 43% recall vs 73% / 40% for random timing (p = 0.19). Switches arrive about 3 months *after* growth peaks |
| Indicator timing | Days to pending and price cuts move with prices (0 months); sale-to-list lags by about 2 months; inventory growth leads by about 4 months but is too noisy to be useful |
| Hidden regions | A stable cluster of 5 metros (New York, Chicago, Bridgeport, Hartford, Rochester) gained 25% since June 2022 vs 6% for the rest |
| Where things stand (Sep 2026) | 29 of 50 metros are in the slow, buyer-leaning regime |

**Bottom line:** seller-behavior regimes describe and confirm the housing cycle well, but they do not forecast its turning points.

## Method in brief

- **Features (4):** inventory growth, log days to pending, share of listings with a price cut, sale-to-list ratio. ZHVI growth is never a model input; it is used only for evaluation.
- **Preprocessing:** pooled seasonal adjustment, within-metro z-scores, clipping at about ±4 SD. All parameters are estimated on training data only.
- **Model:** Gaussian HMM with full covariance, **implemented from scratch in NumPy** (forward-backward + Baum-Welch EM). All 50 metros share parameters, but each metro is its own sequence. Many random starts are run and the best likelihood is kept.
- **Validation of our implementation:** recovers true parameters on simulated data, and matches `hmmlearn`'s log-likelihood on the real data (−15,293.9 vs −15,293.8 for K = 3).
- **Choosing K:** fit on 2018–2022, score on 2023–2024, pick the smallest K where another state adds < 0.05 log-likelihood per observation → K = 3.
- **Evaluation:** real-time *filtered* probabilities only (no smoothing with future data), refitted each year 2020–2025, compared against random-timing signals, a Gaussian mixture model, and a simple threshold rule.
- **Train / test split:** train April 2018 – December 2024; test January 2025 – September 2026.

## Repository contents

```
.
├── DATA275P_housing_hmm_final.ipynb   # the full analysis (single notebook)
└── README.md
```

Running the notebook also creates:

- `data/` – cached Zillow CSVs and `results_summary.json` with the headline numbers
- `figures/` – all plots used in the report (learning curve, regime boxplots, regimes over time, lead-lag, hidden regions, …)

### Notebook outline

| Part | Contents |
|---|---|
| A | Data loading, metro selection, EDA |
| B | Preprocessing (seasonal adjustment, z-scores, clipping) |
| C | Our Gaussian HMM with EM, plus correctness checks (simulation, `hmmlearn` cross-check) |
| D | Choosing the number of regimes; HMM vs GMM |
| E–F | Final model, learned structure, report figures |
| G | Rolling out-of-sample early-warning evaluation |
| H | Model-free lead-lag correlations |
| I | Hidden regions (clustering metros by regime behavior) |
| J | Detailed analysis: regime spells, event study, where each metro stands now |
| K | Exploratory: inventory growth as a standalone signal |
| L | Summary numbers |

## Data

All data come from [Zillow Research](https://www.zillow.com/research/data/) (metro level, all homes, monthly):

| File | Series |
|---|---|
| `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv` | ZHVI (smoothed, seasonally adjusted) |
| `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_month.csv` | ZHVI (raw, for a robustness check) |
| `Metro_invt_fs_uc_sfrcondo_sm_month.csv` | For-sale inventory |
| `Metro_med_doz_pending_uc_sfrcondo_sm_month.csv` | Median days to pending |
| `Metro_perc_listings_price_cut_uc_sfrcondo_sm_month.csv` | Share of listings with a price cut |
| `Metro_median_sale_to_list_uc_sfrcondo_sm_month.csv` | Median sale-to-list ratio |
| `Metro_market_temp_index_uc_sfrcondo_month.csv` | Market Heat Index (secondary lead-lag check) |

**You do not need to download these manually.** The notebook looks for each file in the working folder or `data/`, and if it is not there it downloads it from Zillow and caches it in `data/`. Zillow updates these files monthly, so rerunning later may give slightly different numbers than the report (which uses data through September 2026).

## How to run

Requires Python 3.9+.

```bash
git clone https://github.com/<your-username>/housing-market-regimes-hmm.git
cd housing-market-regimes-hmm
pip install numpy pandas scipy scikit-learn matplotlib hmmlearn jupyter
jupyter notebook DATA275P_housing_hmm_final.ipynb
```

Then run all cells top to bottom. `hmmlearn` is used only as a cross-check of our own EM implementation, never for the main results. The notebook also runs in Google Colab (upload it and run `!pip install hmmlearn` first).

## References

- Cañizares Martínez, C. (2025). Dating housing booms fueled by credit: A Markov switching approach. *Journal of Financial Stability*, 78, 101412. https://doi.org/10.1016/j.jfs.2025.101412
- Huang, M. (2021). The more, the better? Forecasting gains from high-frequency housing prices in a Markov-switching dynamic factor model. *Macroeconomic Dynamics*, 27(1), 93–110. https://doi.org/10.1017/s1365100521000304
- Tsai, I.-C. (2019). Dynamic price–volume causality in the American housing market: A signal of market conditions. *The North American Journal of Economics and Finance*, 48, 385–400. https://doi.org/10.1016/j.najef.2019.03.010
- Zillow. Housing Data. https://www.zillow.com/research/data/
