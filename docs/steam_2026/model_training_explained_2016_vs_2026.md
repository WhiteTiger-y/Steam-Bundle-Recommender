# How we trained the 2016 and 2026 Steam recommendation models

**Training and evaluation guide · December 12, 2026**

Both versions use **implicit alternating least squares (ALS)**. The biggest change is the question we ask during evaluation. In the 2016 experiment, can we recover a hidden game for a player whose other interactions helped train the model? In the 2026 experiment, can we do that for someone the model has never seen?

This distinction explains why the two test scores cannot establish which version is better. It also explains why we keep the 2016 run as the graded experiment and use the 2026 model for the live Steam demo.

## 1. What changed at a glance

| Decision | 2016 historical model | 2026 live model |
|---|---|---|
| Player data | UCSD Australian Steam libraries and reviews | Updated public Steam libraries from the original cohort |
| Catalog | Historical Steam metadata | FronkonGames snapshot with a December 6, 2026 release cutoff |
| Signal preparation | PySpark, reviewed game mappings and preference rules | Pandas, shared game rules and reviewed mappings |
| Positive interaction strength | Review and playtime evidence | Natural logarithm of one plus hours played |
| Training engine | Spark MLlib implicit ALS | Spark MLlib implicit ALS |
| Main split | Hide games within a player's history | Hold out entire accounts before training |
| Rating rows in the evaluation fit | 3,055,776 | 1,057,196 |
| Rating rows in the deployed fit | 3,055,776 | 1,324,179 |
| Game vectors in the deployed fit | 9,685 | 26,829 |
| Test players | 59,356 | 702 |
| Main use | Controlled historical comparison | Live personalization for public Steam profiles |

**Recorded runs.** The historical run is `20261205T005712Z_d4e4107d`. The 2026 snapshot is `2026-02faff9dc0d1`. The years identify the datasets.

## 2. How we turned libraries into training data

A library tells us what someone owns. It does not tell us whether they enjoyed each title. Both pipelines keep owned games out of recommendations, including games with zero minutes. Only positive evidence contributes to the learned preference signal.

The [historical cleaning pipeline](../../cleaning/03_user_cleaning.py) combines playtime with explicit reviews. The [2026 catalog builder](../../steam_2026/catalog_2026.py) joins current libraries to the newer catalog by AppID, merges reviewed editions and sums their playtime. It reuses [product classification rules](../../cleaning/game_rules.py) and [reviewed mappings](../../cleaning/reference/) from the original project.

Of 7,981 successful library fetches, 7,122 players had usable playtime after mapping. Their interactions produced 26,829 game vectors in the serving model. We require at least ten sampled players for a title to enter the recommendation pool. That leaves **9,995 eligible games**, including 5,793 released after 2016.

The newer model has fewer interactions spread across more titles. As a rough measure of available evidence, the historical fit averages 316 rating rows per learned game, compared with 49 in the 2026 serving fit. These averages hide substantial differences between popular and rarely played games.

### 2016 — weighted preference evidence

| Evidence | Training weight |
|---|---:|
| Explicit positive review | 1.00 |
| Both playtime signals support a preference | 0.70 |
| Long playtime or high relative engagement alone | 0.40 |
| Played with little additional evidence | 0.15 |
| Owned but unplayed | 0.00 |
| Explicit negative review | 0.00 |

For example, a player may spend 50 hours in a game and still leave a negative review. In the selected 2016 configuration, that review prevents the playtime from becoming positive evidence. A zero weight does not train an active penalty against similar titles.

### 2026 — log-transformed playtime

The Steam library endpoint supplies ownership and playtime without equivalent review labels. We calculate the positive interaction strength with the same transformation during [training](../../steam_2026/train_live_2026.py) and [live scoring](../../models/recommend_steam_id.py).

```python
rating = np.log1p(playtime_minutes / 60)
```

| Hours played | Interaction strength |
|---:|---:|
| 0 | 0.00 |
| 1 | 0.69 |
| 10 | 2.40 |
| 100 | 4.62 |
| 500 | 6.22 |
| 2,000 | 7.60 |

A 2,000-hour game has 20 times the raw playtime of a 100-hour game. After transformation, its interaction strength is about 1.65 times as large. This reduces the influence of a single heavily played title. It cannot distinguish enjoyment from frustration or tell us whether the player wants a sequel.

## 3. What ALS learns

ALS represents each player and each game with a vector of 64 learned values. During training, it alternates between updating player vectors while holding game vectors fixed and updating game vectors while holding player vectors fixed.

The predicted score for player $u$ and game $i$ is their dot product.

$$
s(u,i) = x_u^\top y_i
$$

The dimensions capture patterns in interaction data. We do not assign individual dimensions to genres such as RPG or FPS. Metadata helps filter and organize the results later.

| Spark ALS setting | 2016 | 2026 | Purpose |
|---|---:|---:|---|
| Rank | 64 | 64 | Number of dimensions per vector |
| Alpha | 20 | 10 | Scales confidence in observed interactions |
| Regularization | 0.05 | 0.05 | Limits the magnitude of fitted vectors |
| Iterations | 10 | 10 | Number of alternating training passes |
| Seed | 42 | 42 | Controls random initialization |
| Implicit feedback | Enabled | Enabled | Treats behavior as evidence of preference |

### Why alpha changed

For a positive interaction with strength $r_{ui}$, the confidence is $c_{ui}=1+\alpha r_{ui}$. The model uses confidence to weight its training error. The interaction strength is neither a star rating nor a probability.

| Example | Input strength | Alpha | Confidence |
|---|---:|---:|---:|
| 2016 explicit like | 1.000 | 20 | 21.00 |
| 2026 with 100 hours | 4.615 | 10 | 47.15 |
| Same 100 hours with the historical alpha | 4.615 | 20 | 93.30 |

The smaller alpha moderates the larger scale of log-hours. It does not make the confidence distributions identical. We fixed alpha at 10 for the 2026 run. The validation search described below did not establish that 10 is optimal.

## 4. How the evaluation split changed

### 2016 — hide games from known players

For eligible players with at least five played games, we reserve one validation game and one test game. Other visible interactions contribute to fitting the player's vector. The historical pipeline protects groups of games that are always owned together and computes preference signals from training-visible data.

For a five-game example, the model might train on *GTA V*, *CS:GO* and *Portal 2*. We use *Skyrim* for validation and reserve *Fallout 4* for the final test. A hit occurs if the hidden target appears in the first 20 recommendations.

The project also includes a [separate cold-start experiment](../../models/02_als_cold_start.py) that tests how predictions change with one, three, five, ten or all available games. Its results are separate from the main historical test.

### 2026 — hold out entire accounts

The [split function](../../steam_2026/train_live_2026.py) selects validation and test accounts from players with at least five played titles. Each group receives approximately 10% of that eligible population. Players with shorter histories stay in training.

| Group | Active accounts | How the data is used |
|---|---:|---|
| Pilot training | 5,718 | Learn game factors and calculate training popularity |
| Validation | 702 | Select ranking parameters |
| Test | 702 | Evaluate the selected configuration |
| Total | 7,122 | Available for the separate serving fit |

Consider a test player who has played *Elden Ring*, *Cyberpunk 2077*, *Baldur's Gate 3*, *The Witcher 3* and *Black Myth: Wukong*. The pilot model sees none of this account during training. At evaluation time, we hide *Black Myth: Wukong* and use the other four games to estimate the player's vector. The task is to recover the hidden title.

This simulates a new account with existing play history. All 702 test accounts had usable history. The experiment does not measure personalization for someone with an empty library.

## 5. How fold-in handles a new Steam profile

The [fold-in implementation](../../models/als.py) solves one ALS user update against fixed game vectors. Loading a profile does not retrain the catalog.

1. Fetch the player's public library and map AppIDs to canonical games.
2. Retain the full ownership set for filtering. Select played titles that have learned game vectors.
3. Calculate interaction strengths using the active model's transformation.
4. Solve for one player vector, then score eligible games and remove owned or excluded titles.
5. Apply the selected ranking strategy and build bundles under the player's constraints.

For the positive-only case, the implementation solves this linear system.

$$
(Y^\top C_u Y + \lambda n_u I)x_u = Y^\top C_u p_u
$$

Here $Y$ contains the fixed game vectors, $C_u$ contains confidence weights, $p_u$ records positive interactions, and $n_u$ counts the positive interactions used in the solve. Scaling regularization by $n_u$ follows the Spark user update. With no recognized positive interaction, the app falls back to popularity.

## 6. How we ranked the candidates

### Discovery boost

Popular games often dominate recommendations. To expose more lesser-known games, we multiply positive ALS scores by a factor that decreases as the number of training players increases.

$$
m_i=1+\frac{S k}{N_i+k}
$$

$S$ controls boost strength, $k$ controls how quickly it fades, and $N_i$ is the number of training players for game $i$.

| Setting | 2016 | 2026 |
|---|---:|---:|
| Strength $S$ | 4 | 1 |
| Fade constant $k$ | 100 | 10 |
| Mid-popularity band starts at | 100 players | 10 players |
| Popular band starts at | 1,000 players | 100 players |
| Multiplier at 10 players | 4.64× | 1.50× |
| Multiplier at 100 players | 3.00× | 1.09× |
| Multiplier at 1,000 players | 1.36× | 1.01× |

The live configuration gives a smaller boost to titles with limited evidence. It cannot introduce games that lack trained factors or fail the candidate threshold.

### Blend

Blend combines discovery-boosted ALS with popularity. Both source lists use a depth of 200. A title at one-based rank $j$ receives the normalized score $1-(j-1)/200$. A missing title receives zero from that source.

$$
w=\frac{n}{n+K}, \qquad s_{blend}=w s_{discovery}+(1-w)s_{popular}
$$

The historical experiment counts visible played games. The live model counts played titles with known factors. The history constant $K$ is the number of games needed for a 50% ALS weight.

| Usable games | 2016 ALS weight, K = 10 | 2026 ALS weight, K = 20 |
|---:|---:|---:|
| 0 | 0% | 0% |
| 5 | 33.3% | 20.0% |
| 10 | 50.0% | 33.3% |
| 20 | 66.7% | 50.0% |
| 100 | 90.9% | 83.3% |

The 2026 model gives popularity more influence at the same history length. These percentages are ranking weights. They do not prescribe how many popular games appear in each bundle.

## 7. Why we trained two 2026 models

| Artifact | Pilot fit | Serving fit |
|---|---:|---:|
| Active training players | 5,718 | 7,122 |
| Positive interactions | 1,057,196 | 1,324,179 |
| Learned game vectors | 25,582 | 26,829 |
| Eligible candidates at the selected threshold | 8,872 | 9,995 |
| Used for reported validation and test scores | Yes | No |
| Used for live Steam profiles | No | Yes |

The [training script](../../steam_2026/train_live_2026.py) produces both sets of factors. The [evaluation script](../../steam_2026/evaluate_live_2026.py) uses only the pilot factors to compare 36 ranking configurations on the validation accounts.

| Ranking parameter | Values tested | Selected |
|---|---|---:|
| Minimum training players per game | 5, 10, 20 | 10 |
| Discovery strength | 1, 2, 4 | 1 |
| Blend history constant | 2, 5, 10, 20 | 20 |

The 36 combinations reuse the same pilot fit. We selected the highest validation Blend NDCG@20, using boosted coverage to break ties. The winning validation NDCG@20 was **0.1119**.

The [exporter](../../steam_2026/export_live_2026.py) pairs those settings with the serving factors. Because the serving fit includes the held-out accounts, evaluating it on those same accounts would compromise the independence of the test.

## 8. What the test results show

**Hit@20** measures how often the hidden game appears in the first 20 recommendations. **NDCG@20** rewards placing the hidden game closer to the top. **Coverage** measures the share of eligible games that appear in at least one top-20 list.

### Historical test — 59,356 players

| Model | Hit@20 | NDCG@20 | Coverage |
|---|---:|---:|---:|
| Popularity | 27.15% | 0.1413 | 1.64% |
| Genre popularity | 23.66% | 0.1215 | 2.58% |
| ALS | **38.13%** | **0.1901** | 14.34% |
| ALS + gem boost | 35.96% | 0.1784 | **23.26%** |
| Blend | 37.11% | 0.1847 | 22.78% |

ALS led on both ranking metrics. Blend traded 1.02 percentage points of Hit@20 for 8.44 percentage points of additional coverage relative to ALS.

### New-account test — 702 players

| Model | Hit@20 | NDCG@20 | Coverage | Hit@20 on post-2016 targets |
|---|---:|---:|---:|---:|
| Popularity | 17.52% | 0.0882 | 1.36% | 11.80% |
| ALS | 23.79% | 0.0997 | 14.78% | 21.24% |
| ALS + discovery | **23.93%** | 0.0986 | **17.30%** | **22.71%** |
| Blend | 22.51% | **0.1083** | 15.67% | 18.88% |

The final column covers 339 hidden targets released after 2016. ALS + discovery recovered 77 of them, compared with 40 for popularity. Ineligible targets count as misses.

**Why the demo defaults to Blend.** It achieved the highest overall 2026 NDCG@20 and adapts to the amount of usable history. When the priority is recovering newer titles, ALS + discovery performed better on this test. The live interface lets players compare both strategies with Popular.

### Why the scores differ across years

The two tests change several conditions at once. The newer dataset has fewer interactions per learned game, lacks explicit review labels and uses a different player population. The 2026 pilot also has to infer each test user's vector without training on that account. These are plausible contributors to the gap. The experiments cannot isolate their individual effects.

A more informative comparison is the relative improvement over popularity **within each experiment**, calculated from the unrounded scores as `(model Hit@20 / baseline Hit@20 − 1) × 100%`.

| Model | 2016 relative lift | 2026 relative lift |
|---|---:|---:|
| ALS | +40.4% | +35.8% |
| ALS + discovery | +32.4% | +36.6% |
| Blend | +36.7% | +28.5% |

All three personalized methods beat their own popularity baseline on Hit@20. These tests measure recovery of played games. They do not measure purchase intent, satisfaction or willingness to buy a recommended bundle.

## 9. When do we need to retrain ALS?

| Change | Retrain ALS? | What changes |
|---|---|---|
| Incorporate new interaction data into the learned game factors | Yes | Training matrix |
| Replace preference weights with log-hours | Yes | Training signal |
| Change rank, alpha or regularization | Yes | ALS optimization |
| Learn a vector for a newly released title | Yes, with enough behavioral data | Item factors |
| Load a new player's existing library | No | One user vector through fold-in |
| Adjust discovery strength, Blend weight or eligibility thresholds | No | Candidate selection and ranking, which should be revalidated |
| Exclude a series or favor a genre | No | Filtering and bundle priorities |
| Change budgets, price tiers or bundle counts | No | Bundle construction |

The [live ranking code](../../app/live.py) preserves the first 200 Blend results and extends the remaining ranking for bundle selection. The [bundle builder](../../app/live_bundles.py) then applies style, price and uniqueness constraints. This extension supports flexible shopping preferences without changing the individual top-20 evaluation.

## 10. Reproducing the comparison

The historical metrics come from `final_test/final_test.csv` in the frozen run. The selected historical ALS parameters are recorded in `chosen_models.json`. The 2026 run stores training parameters in `pilot/params.json` and `serving/params.json`, the validation search in `validation_grid.json` and the held-out scores in `results.json`. These large run directories are local artifacts and are excluded from Git.

See the [project guide](../project_guide.md#8-running-and-rebuilding-the-project) for setup and rebuild commands, the [short comparison](model_training_2016_vs_2026.md) for a presentation reference, and the [frontend guide](../frontend.md) for the live demo.
