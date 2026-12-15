# Traffic Accident Severity Prediction — Project Report (version 2)

*MLST 2026/2027, ETF Sarajevo, project 09. Retrospective study of police-recorded collisions in Great Britain, 2025.*

## 1. Objective and research question
Estimate the severity class (Slight / Serious / Fatal) of a **police-reported injury collision** from
conditions known **immediately before impact**, and answer: *Which features best predict collision
severity, and how well does the model transfer to a geographical area excluded from training?*
The model is conditional on a reported injury collision; it does not predict whether a collision happens.

## 2. Verified sources
1. DfT, *Road safety open data* (STATS19): https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
2. DfT, *Road Safety Open Dataset data guide 2025* (code lists): https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx
3. DfT, *Reported road casualties GB: notes, definitions, symbols and conventions* (Fatal = death within 30 days).
4. DfT, *Guide to severity adjustments for reported road casualties GB* (injury-based reporting, IBRS).
5. DfT, *STATS19: initial impacts of transition to the 2024 specification* (junction detail discontinuity).
6. Obasi & Benson (2023), *Heliyon* 9(8), e18812, https://doi.org/10.1016/j.heliyon.2023.e18812
7. Le (2026), *PLOS ONE* 21, e0347873, https://doi.org/10.1371/journal.pone.0347873
8. Roberts et al. (2017), *Ecography* 40(8), 913–929, https://doi.org/10.1111/ecog.02881
9. Saito & Rehmsmeier (2015), *PLOS ONE* 10(3), e0118432, https://doi.org/10.1371/journal.pone.0118432
10. Open Government Licence v3.0: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
11. Saerens, Latinne & Decaestecker (2002), *Neural Computation* 14(1), 21–41, https://doi.org/10.1162/089976602753284446 (EM prior adjustment)

(Links and abstracts checked on 7 Dec 2026; full table in notebook 01, section 2.)

## 3. Data and licence
Final 2025 collision file (`dft-road-casualty-statistics-collision-2025.csv`, SHA-256 `e699c19bdb82e47e…`),
101,525 collisions, one row per collision, no rows dropped. Class mix: Slight
73.8%, Serious 24.8%, Fatal 1.43%
(1,453 collisions). Licence: Open Government Licence v3.0. *Contains public sector
information licensed under the Open Government Licence v3.0.* The raw files are in `data/raw/`;
`src/prepare_data.py` can also download them from DfT.

## 4. Target quality
Severity is police-recorded. Records from injury-based reporting systems are 25.6% Serious vs
19.8% for officer-judged records, so the label depends on the recording system. Police Scotland
records 100% of collisions with IBRS. Fatal means death within 30 days. Under-reporting of non-fatal
injuries to the police is a known limitation of STATS19, so the data describe recorded collisions only.

## 5. Feature eligibility
23 predictors, all known before impact: 20 nominal categorical codes (day_of_week, first_road_class, road_type, junction_detail, junction_control, second_road_class, pedestrian_crossing, light_conditions, weather_conditions, road_surface_conditions, carriageway_hazards, urban_or_rural_area, trunk_road_flag, veh_pedal_cycle, veh_motorcycle, veh_car, veh_light_goods, veh_heavy_goods, veh_bus, veh_other) and
3 numeric (speed_limit, hour, month). Excluded: outcome fields (number of casualties, enhanced/adjusted
severity), number of vehicles (fixed by the crash itself), police attendance, IDs and geographic codes.
Coordinates are used only for the map. Full audit: `data/prepared/feature_audit.csv`.

**Vehicle types (new in version 2).** 7 flags from the DfT vehicle table: `'1'` if any vehicle of that
type was involved (pedal cycle, motorcycle, car/taxi, light goods, heavy goods, bus/minibus, other). They describe the
road users about to collide, so they are available before impact; the *number* of vehicles stays excluded because it
can grow after the first impact (e.g. pile-ups). Their contribution is measured in section 12.

## 6. Geographic split
Rule fixed before modelling: hold out the whole nation with the fewest collisions that still has at least 100
Fatal collisions → **Scotland** (police force [99]).
England + Wales were split 80/20, stratified by severity, seed 42: development 77,936,
familiar-area test 19,485, unseen-area test 4,104.
Assignments: `data/prepared/split_assignments.csv`.

## 7. Models and validation
Five families, each with and without balanced class weights:
- DummyClassifier (most frequent class), the floor any useful model must beat;
- multinomial logistic regression (one-hot + scaled speed + cyclic splines for hour and month), C ∈ {0.1, 1};
- Random Forest (200 trees, one-hot), min_samples_leaf ∈ {1, 2, 5, 10};
- HistGradientBoosting (scikit-learn, 300 iterations, learning rate 0.05, native categorical splits), max_leaf_nodes ∈ {15, 31, 63};
- XGBoost (400 trees, learning rate 0.05, row/column subsampling 0.8, one-hot input), max_depth ∈ {4, 6, 8, 10};
  balanced weights are passed as per-row sample weights.

All 27 configurations were compared with 5-fold `StratifiedGroupKFold` grouped by police force on the
development set only (minimum 123 Fatal per validation fold). Because class weighting shifts
the argmax boundary by a different amount in each family, every configuration was scored after the same decision-rule
tuning (section 10). Rule: highest mean tuned macro-F1; a simpler family wins if within 0.005
(Dummy < logistic regression < Random Forest < HistGradientBoosting < XGBoost).
The selected pipeline was refit on all development data, saved (SHA-256 `b75c0e51d342883f…`) together with its
decision rule, reloaded and evaluated on each test set.

## 8. Metrics
Primary: macro-F1 (each class counts equally). Also per-class precision/recall/F1, one-vs-rest average
precision (AP; a random model scores the class prevalence), balanced accuracy, Fatal recall with a Wilson 95% interval,
and probability quality: multiclass Brier score and log loss, each compared with a model that always predicts
the development class shares.

## 9. Model comparison (grouped CV on development data, best setting per family)
| family | params | macro_F1_tuned_rule | sd_tuned | macro_F1_argmax | macro_AP | Fatal_recall_argmax | fit_s |
|---|---|---|---|---|---|---|---|
| Dummy | {} | 0.2817 | 0.0078 | 0.2817 | 0.3333 | 0.0000 | 0.4763 |
| LogisticRegression | {"C": 0.1, "class_weight": null} | 0.4169 | 0.0134 | 0.3109 | 0.4059 | 0.0000 | 1.5976 |
| RandomForest | {"min_samples_leaf": 5, "class_weight": null} | 0.4106 | 0.0146 | 0.3223 | 0.4077 | 0.0000 | 6.4755 |
| HistGradientBoosting | {"max_leaf_nodes": 15, "class_weight": null} | 0.4144 | 0.0153 | 0.3314 | 0.4103 | 0.0016 | 4.3273 |
| XGBoost | {"max_depth": 4, "class_weight": null} | 0.4165 | 0.0138 | 0.3299 | 0.4128 | 0.0008 | 4.7325 |

**LogisticRegression** was selected (tuned macro-F1 0.417); the best other family was XGBoost
(0.416), and the dummy baseline scored 0.282.
At plain argmax the best configuration was RandomForest {"min_samples_leaf": 5, "class_weight": "balanced_subsample"} (macro-F1 0.401),
the version 1 style of model; with the decision rule it reached only 0.407.
Macro average precision, which does not depend on any threshold, ranks the probability outputs:
XGBoost 0.413, HistGradientBoosting 0.410, RandomForest 0.408, LogisticRegression 0.406, Dummy 0.333.
3 of 4 model families (LogisticRegression, HistGradientBoosting, XGBoost) are within 0.005 of the best, so the choice of
family matters little; the predeclared tie-break picks the simplest of them.
In 4 of 4 families the best configuration was trained **without** class weights.
Training without weights keeps the probabilities honest, and the decision rule then moves the class boundary;
this worked better than building the class balance into training and using plain argmax (version 1:
RandomForest with balanced weights, CV macro-F1 0.359). At plain argmax, unweighted models
almost never predict Fatal and rarely predict Serious, so they look much weaker than they are until the decision rule is applied. Full grid: `tables/cv_summary_all_configs.csv`; figure:
`figures/model_comparison.png`.

## 10. Decision rule (development data only)
Plain argmax is not a good way to turn these probabilities into classes: the rare classes almost never have the
largest probability, so an unweighted model predicts almost only Slight. Predicted class =
argmax(p × w) with weights w = (Slight 1.00, Serious 2.35, Fatal 11.69), chosen by grid search over the
out-of-fold grouped-CV probabilities of the selected configuration (search: `tables/decision_rule_search.csv`,
figure: `figures/decision_rule_search.png`).

| decision_rule | macro_f1 | recall_Slight | recall_Serious | recall_Fatal | precision_Fatal | predicted_pct_Fatal |
|---|---|---|---|---|---|---|
| argmax | 0.3109 | 0.9853 | 0.0483 | 0.0000 | 0.0000 | 0.0000 |
| tuned | 0.4169 | 0.7843 | 0.3505 | 0.1346 | 0.1029 | 2.0825 |

Grouped-CV macro-F1 rose from 0.311 to 0.417; the share of collisions
predicted Fatal rose from 0.0 to 2.1%.
These CV numbers are slightly optimistic because the weights were tuned on the same folds; the test sets give the
unbiased estimate.

## 11. Test results (frozen model and decision rule)
| test_set | n | macro_f1 | macro_avg_precision_ovr | balanced_accuracy | accuracy | fatal_recall | fatal_recall_95ci |
|---|---|---|---|---|---|---|---|
| familiar_area | 19485 | 0.4104 | 0.4123 | 0.4097 | 0.6858 | 0.0789 | [0.052, 0.118] |
| unseen_area | 4104 | 0.4148 | 0.4232 | 0.4284 | 0.5365 | 0.1905 | [0.131, 0.268] |

| test_set | class | support | prevalence | precision | recall | f1 | ovr_average_precision |
|---|---|---|---|---|---|---|---|
| familiar_area | Slight | 14516 | 0.745 | 0.789 | 0.808 | 0.799 | 0.837 |
| familiar_area | Serious | 4703 | 0.241 | 0.371 | 0.342 | 0.356 | 0.350 |
| familiar_area | Fatal | 266 | 0.014 | 0.075 | 0.079 | 0.077 | 0.050 |
| unseen_area | Slight | 2302 | 0.561 | 0.648 | 0.548 | 0.594 | 0.666 |
| unseen_area | Serious | 1676 | 0.408 | 0.469 | 0.547 | 0.505 | 0.505 |
| unseen_area | Fatal | 126 | 0.031 | 0.118 | 0.190 | 0.145 | 0.098 |

**Comparison with version 1 and with plain argmax** (same test sets):

| version | test_set | macro_f1 | balanced_accuracy | fatal_recall | fatal_precision |
|---|---|---|---|---|---|
| v1: RandomForest, argmax | familiar_area | 0.3727 | 0.4264 | 0.2669 | 0.0463 |
| v1: RandomForest, argmax | unseen_area | 0.3775 | 0.3964 | 0.1825 | 0.0723 |
| v2: LogisticRegression, argmax | familiar_area | 0.3078 | 0.3418 | 0.0000 | 0.0000 |
| v2: LogisticRegression, argmax | unseen_area | 0.3110 | 0.3618 | 0.0000 | 0.0000 |
| v2: LogisticRegression, tuned rule (final) | familiar_area | 0.4104 | 0.4097 | 0.0789 | 0.0750 |
| v2: LogisticRegression, tuned rule (final) | unseen_area | 0.4148 | 0.4284 | 0.1905 | 0.1176 |

## 12. Uncertainty, model differences and vehicle features
**Bootstrap 95% intervals** (2,000 resamples of each test set; the v2 − v1 difference resamples the same rows for both versions):

| test_set | metric | estimate | ci_low | ci_high |
|---|---|---|---|---|
| familiar_area | macro_f1 | 0.4104 | 0.3992 | 0.4214 |
| familiar_area | balanced_accuracy | 0.4097 | 0.3987 | 0.4213 |
| familiar_area | fatal_recall | 0.0789 | 0.0496 | 0.1103 |
| familiar_area | macro_f1_v2_minus_v1 (paired) | 0.0377 | 0.0260 | 0.0498 |
| unseen_area | macro_f1 | 0.4148 | 0.3946 | 0.4367 |
| unseen_area | balanced_accuracy | 0.4284 | 0.4037 | 0.4555 |
| unseen_area | fatal_recall | 0.1905 | 0.1231 | 0.2627 |
| unseen_area | macro_f1_v2_minus_v1 (paired) | 0.0373 | 0.0163 | 0.0587 |
| unseen - familiar | macro_f1_difference | 0.0044 | -0.0185 | 0.0289 |

Familiar-area macro-F1 is 0.410 [0.399, 0.421], Scotland 0.415 [0.395, 0.437].
Against version 1 the paired difference is 0.038 [0.026, 0.050] (familiar) and 0.037 [0.016, 0.059] (Scotland); an interval that excludes 0 means the change is larger than test-set noise.

**Are the model families really different?** Per-fold tuned macro-F1 minus that of LogisticRegression, on the same five grouped folds:

| family | mean_difference_vs_selected | sd | min | max | folds_better_than_selected |
|---|---|---|---|---|---|
| Dummy | -0.1352 | 0.0200 | -0.1561 | -0.1061 | 0 |
| RandomForest | -0.0063 | 0.0022 | -0.0091 | -0.0043 | 0 |
| HistGradientBoosting | -0.0025 | 0.0056 | -0.0090 | 0.0047 | 2 |
| XGBoost | -0.0004 | 0.0038 | -0.0070 | 0.0022 | 3 |

RandomForest is -0.0063 on average and better in 0 of 5 folds; HistGradientBoosting is -0.0025 on average and better in 2 of 5 folds; XGBoost is -0.0004 on average and better in 3 of 5 folds.
A gap that keeps its sign in every fold is real (e.g. a family that is lower in all folds); a gap of a few thousandths that
changes sign between folds is noise. HistGradientBoosting, XGBoost beat LogisticRegression in some folds and not in others, so
the tie-break (simplest model within 0.005) chose LogisticRegression: model family is not what limits performance here.

**Vehicle features (ablation).** Adding the 7 vehicle flags to LogisticRegression (each variant with its own tuned decision rule)
changes grouped-CV macro-F1 by +0.0336 and macro AP by +0.0290; with the flags, macro-F1 is higher in
5 of 5 folds and macro AP in 5 of 5 (`tables/vehicle_ablation.csv`).

## 13. Confusion matrices (rows = recorded, columns = predicted, tuned rule)
Familiar area:

| recorded | pred_Slight | pred_Serious | pred_Fatal |
|---|---|---|---|
| true_Slight | 11735 | 2629 | 152 |
| true_Serious | 2989 | 1607 | 107 |
| true_Fatal | 145 | 100 | 21 |

Unseen area (Scotland):

| recorded | pred_Slight | pred_Serious | pred_Fatal |
|---|---|---|---|
| true_Slight | 1262 | 960 | 80 |
| true_Serious | 660 | 916 | 100 |
| true_Fatal | 26 | 76 | 24 |

Figure: `figures/confusion_matrices.png`.

## 14. Rare-class errors and error costs
- Familiar area: **245 of 266** Fatal
  collisions were predicted as less severe (145 as Slight). Fatal recall
  0.079, 95% CI [0.052, 0.118].
- Unseen area: **102 of 126**
  (26 as Slight). Fatal recall 0.190, 95% CI [0.131, 0.268].
- Fatal precision is 0.075 (familiar) and 0.118 (unseen). The model
  predicted Fatal for 1.4% of familiar-area collisions (plain argmax: 0.0%)
  while 1.4% were Fatal.
- 2,989 of 4,703 Serious collisions in the
  familiar area were predicted Slight.
- Fatal recall in the familiar test set was 0.112 for rural collisions (n = 170) and 0.021 for urban
  collisions (n = 96): the model mostly recognises fatal collisions on rural roads and misses urban ones.

**Severity is ordered.** Slight < Serious < Fatal, so a Fatal collision predicted as Slight is a worse mistake than
one predicted as Serious, and missing severity is worse than over-estimating it. Macro-F1 treats every mistake
alike, so the errors are also counted by distance, with an illustrative cost (one step = 1, two steps = 2,
under-estimation counted double, so Fatal→Slight = 4):

| test_set | model | correct_% | under_by_1_% | under_by_2_% | over_by_1_% | over_by_2_% | fatal_predicted_slight | mean_cost |
|---|---|---|---|---|---|---|---|---|
| familiar_area | v2 tuned (final) | 68.581 | 15.853 | 0.744 | 14.042 | 0.780 | 145 | 0.503 |
| familiar_area | v2 high Fatal recall (>= 0.3 in CV) | 66.928 | 15.638 | 0.657 | 13.108 | 3.669 | 128 | 0.543 |
| familiar_area | v1 RandomForest, argmax | 59.128 | 14.139 | 0.534 | 21.180 | 5.019 | 104 | 0.616 |
| unseen_area | v2 tuned (final) | 53.655 | 17.934 | 0.634 | 25.828 | 1.949 | 26 | 0.681 |
| unseen_area | v2 high Fatal recall (>= 0.3 in CV) | 48.782 | 17.593 | 0.682 | 25.195 | 7.749 | 28 | 0.786 |
| unseen_area | v1 RandomForest, argmax | 49.781 | 19.761 | 0.731 | 25.999 | 3.728 | 30 | 0.759 |

**A second operating point.** The final rule maximises macro-F1, which keeps Fatal recall low. If missing a Fatal
collision is judged much worse than a false alarm, the same model can run with weights chosen for the highest
CV macro-F1 subject to CV Fatal recall ≥ 0.30 (weights in `models/decision_rule.json`, trade-off curve in
`figures/operating_points.png`):

| test_set | rule | macro_f1 | fatal_recall | fatal_precision | predicted_Fatal_% |
|---|---|---|---|---|---|
| familiar_area | tuned (final) | 0.4104 | 0.0789 | 0.0750 | 1.4370 |
| familiar_area | high Fatal recall (>= 0.3 in CV) | 0.4052 | 0.2932 | 0.0636 | 6.2972 |
| unseen_area | tuned (final) | 0.4148 | 0.1905 | 0.1176 | 4.9708 |
| unseen_area | high Fatal recall (>= 0.3 in CV) | 0.3900 | 0.4683 | 0.0845 | 17.0078 |

On the familiar test set this raises Fatal recall from 0.079 to
0.293 while macro-F1 fell from 0.410 to 0.405
and the share of collisions flagged Fatal rose from 1.4 to 6.3%.
Which point to use is a policy choice about error costs, not a modelling result; macro-F1 stays the predeclared primary metric.

## 15. Geographic transfer
Macro-F1 rose from 0.410 to 0.415 from the familiar area to Scotland. Per class, Slight recall
fell from 0.808 to 0.548, Serious recall rose from 0.342 to 0.547
and Fatal recall rose from 0.079 to 0.190 (95% intervals do not overlap;
126 Fatal cases only). Balanced accuracy rose from 0.410 to 0.428
and accuracy fell from 0.686 to 0.537. Scotland records 40.8%
Serious vs 24.1% in the familiar area; the model predicted Serious for
47.6% of Scottish collisions. Because Scotland uses injury-based reporting for all
records, part of the difference is a **recording (label) shift**, not only a change in road conditions.
Serious and Fatal AP in Scotland (0.505, 0.098)
must be compared with their own no-skill baselines (0.408, 0.031), and the familiar-area
values (0.350, 0.050) with theirs
(0.241, 0.014). Figure: `figures/geographic_transfer.png`.

**Would re-weighting for Scotland's class mix help?** The decision weights were tuned for the England & Wales class mix.
Three versions of the Scottish probabilities, all with the same frozen weights:

| probabilities | uses_test_labels | macro_f1 | recall_Slight | recall_Serious | recall_Fatal | predicted_Serious_% |
|---|---|---|---|---|---|---|
| as frozen | no | 0.4148 | 0.5482 | 0.5465 | 0.1905 | 47.5634 |
| EM prior adjustment (Saerens et al.) | no | 0.0840 | 0.0000 | 0.1277 | 0.9444 | 15.2534 |
| oracle prior (true Scottish class mix) | YES - diagnostic only | 0.2490 | 0.0130 | 0.8848 | 0.3492 | 89.3031 |

The EM prior adjustment (Saerens et al., 2002) estimates Scotland's class mix from the model's own predictions,
without labels; the oracle row uses the true Scottish class mix, which a real deployment would not know (diagnostic only).
Frozen: macro-F1 0.415; EM: 0.084; oracle: 0.249.
Both adjustments make the result worse. The decision weights already
push predictions towards the rarer classes, so scaling the probabilities by a higher Serious/Fatal share on top of them
over-predicts those classes (the EM estimate collapsed to a Slight share of 0, a known failure of EM when the probabilities are only weakly informative).
A prior correction would have to be tuned jointly with the weights, which needs Scottish labels. With
0.004 [-0.018, 0.029] as the Scotland − familiar macro-F1 difference, the frozen model shows
no measurable loss from the geographic transfer in this version.

## 16. Temporal validation (train 2024, test 2025)
The selected configuration was refit on all 2024 England + Wales collisions (same features, same frozen decision weights) and applied to the 2025 test sets:

| model | test_set | macro_f1 | balanced_accuracy | fatal_recall | macro_avg_precision | mean_P_Fatal | observed_Fatal |
|---|---|---|---|---|---|---|---|
| trained on 2024 (all England + Wales) | familiar_area | 0.4033 | 0.4025 | 0.0789 | 0.4103 | 0.0136 | 0.0137 |
| trained on 2024 (all England + Wales) | unseen_area | 0.4083 | 0.4133 | 0.1349 | 0.4235 | 0.0235 | 0.0307 |
| trained on 2025 development (main model) | familiar_area | 0.4104 | 0.4097 | 0.0789 | 0.4123 | 0.0136 | 0.0137 |
| trained on 2025 development (main model) | unseen_area | 0.4148 | 0.4284 | 0.1905 | 0.4232 | 0.0255 | 0.0307 |

A model trained only on the previous year performs about as well as the main model on the 2025 familiar test set, so the relationship between conditions and recorded severity was stable from 2024 to 2025.

## 17. Probability calibration
| test_set | brier | brier_prior_baseline | log_loss | log_loss_prior_baseline | mean_P_Fatal | observed_Fatal | mean_P_Serious | observed_Serious |
|---|---|---|---|---|---|---|---|---|
| familiar_area | 0.3679 | 0.3866 | 0.5901 | 0.6210 | 0.0136 | 0.0137 | 0.2411 | 0.2414 |
| unseen_area | 0.5138 | 0.5797 | 0.7847 | 0.8775 | 0.0255 | 0.0307 | 0.3168 | 0.4084 |

On the familiar test set the probabilities match the observed rates on average:
mean predicted P(Fatal) 0.0136 vs 0.0137 observed
(ratio 0.99), P(Serious) ratio 1.00. This is expected for a model trained without class weights.
In Scotland the ratios are 0.83 (Fatal) and 0.78 (Serious): the model under-estimates the severe classes there,
the same recording shift seen in section 15.
Brier score and log loss are lower than for the class-share baseline in both test sets, so the probabilities carry real information.
Matching the mean is only a first check: the reliability diagrams show the full picture per probability bin.
Figure: `figures/calibration.png`. Correcting the Scottish probabilities would need labelled data from Scotland,
which would remove it as an unseen test area.

## 18. Feature importance and model coefficients (no test data)
| feature | drop_in_macro_AP | folds_positive | drop_in_macro_F1 |
|---|---|---|---|
| veh_motorcycle | 0.0219 | 1.0000 | 0.0149 |
| veh_car | 0.0094 | 1.0000 | 0.0169 |
| speed_limit | 0.0076 | 1.0000 | 0.0043 |
| junction_control | 0.0075 | 1.0000 | 0.0013 |
| veh_pedal_cycle | 0.0063 | 1.0000 | -0.0042 |
| road_type | 0.0036 | 1.0000 | 0.0008 |

With the ranking-based score (macro one-vs-rest AP), the top six features were veh motorcycle, veh car, speed limit, junction control, veh pedal cycle, road type; each was positive in all validation folds.
All effects are small (largest drop 0.0219 AP), so no single condition dominates.
Macro-F1 importances are noisier; veh_pedal_cycle, junction_detail, veh_light_goods had negative mean macro-F1 importance.
Importance shows what the model **uses**, not what **causes** severe outcomes; correlated features (speed limit, urban/rural,
road class) share credit. Figure: `figures/feature_importance.png`.
Vehicle flags among the top six: veh_motorcycle, veh_car, veh_pedal_cycle.

**Logistic regression coefficients** (refit on all development data; log-odds of Fatal vs Slight, one-hot codes,
speed limit standardised). Largest increases and decreases:

| feature | fatal_vs_slight | odds_ratio_fatal_vs_slight |
|---|---|---|
| carriageway_hazards = Other object in carriageway | 0.577 | 1.780 |
| hour (spline 1) | 0.485 | 1.623 |
| pedestrian_crossing = Pedestrian light crossing (pelican or puffin or toucan or similar) | 0.474 | 1.606 |
| pedestrian_crossing = Central refuge - no other controls | 0.466 | 1.594 |
| carriageway_hazards = Permanent road signing or markings defective or obscured or inadequate | 0.466 | 1.593 |
| carriageway_hazards = (no label) | 0.462 | 1.587 |
| road_type = Single carriageway | 0.443 | 1.557 |
| hour (spline 2) | 0.405 | 1.499 |
| pedestrian_crossing = unknown (self reported) | -0.732 | 0.481 |
| veh_motorcycle = Not involved | -0.736 | 0.479 |
| hour (spline 3) | -0.785 | 0.456 |
| hour (spline 5) | -0.821 | 0.440 |
| pedestrian_crossing = Data missing or out of range | -0.895 | 0.408 |

An odds ratio of 2 means the odds of Fatal rather than Slight are twice as high when that condition holds, with the
other inputs fixed. These are associations in police-recorded data, not causal effects. Full table:
`tables/lr_coefficients.csv`; figure: `figures/lr_coefficients.png`.

## 19. Limitations, bias and responsible use
- **Test-set reuse (version 2):** the wider model search and the decision rule were added after version 1 had been
  evaluated on the test sets. Every choice was still made on development data only, but the test sets are not
  completely unseen any more, so the version 2 test numbers may be slightly optimistic.
- **Representativeness and under-reporting:** only injury collisions reported to the police in one year (2025);
  non-fatal injuries are more likely to go unreported, so the recorded mix is probably more severe than reality.
- **Reporting bias:** severity depends on the recording system (IBRS vs officer judgement), which differs by force;
  the unseen-area result mixes geography with recording practice.
- **Missing causes:** vehicle types are included, but not actual speed, occupant protection, driver behaviour or medical response.
- **Ordinal target:** the main metric (macro-F1) ignores the order of severity; section 14 reports distance-based errors.
- **Probabilities** match observed rates on average only in the familiar area; in Scotland the severe classes are under-estimated (section 17).
- **Small counts:** 126 Fatal cases in the unseen test set give wide intervals.
- **Privacy:** the map shows only aggregates (force areas and grid cells with at least 25 collisions); error
  examples in the notebooks have no IDs, coordinates or force.
- **Responsible use:** a retrospective teaching prototype, not field-validated. It must not be used to decide
  emergency response, enforcement or insurance, and it does not predict whether a collision will occur.

## 20. Conclusion
**Which features best predict severity?** The six features with the largest permutation importance (veh motorcycle, veh car, speed limit, junction control, veh pedal cycle, road type)
were used consistently by the selected LogisticRegression, but each contributes little on its own; pre-impact conditions carry only weak
information about severity. Gradient boosting (XGBoost 0.416, HistGradientBoosting
0.414) did not beat LogisticRegression (0.417) in grouped CV:
with these 23 coarse conditions there are few interactions left for a more flexible model to find, and the
paired fold comparison shows the gaps between logistic regression and gradient boosting are within noise. What did help was better information: adding
vehicle types raised CV macro-F1 by +0.0336 (better in 5 of 5 folds), far more than any change of model.
**How well does the model transfer?** With the tuned decision rule, macro-F1 was 0.410 in the familiar area and
0.415 in Scotland (version 1: 0.373 and 0.378); both beat the dummy level
(0.282 in CV), but performance is weak in absolute terms. Fatal recall was 7.9% (familiar) and
19.0% (Scotland), and most Fatal predictions were still false alarms; a higher-recall operating point is
available if missed Fatal collisions are judged costlier (section 14). The Scotland − familiar macro-F1 difference is
0.004 [-0.018, 0.029], and a model trained on 2024 performs about as well on 2025 data
(section 16), so the result is stable across one region and one year, even though Scotland records more Serious collisions.
