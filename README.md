# Ecoli_kaggle

## 1. Project title

“Predicting Antibiotic Resistance in *E. coli* Urinary Infections”

## 2. Name

Romy Thomas, November 2026

## 3. Problem Statement

Bacterial infections are among the leading causes of death worldwide. In 2019, 33 common bacterial pathogens were associated with an estimated 7.7 million deaths, or 13.6% of all global deaths, with E. coli among the five pathogens responsible for more than half of them \[1\]. Antibiotics remain the main treatment, and since penicillin entered clinical use in the 1940s \[2\], infectious disease mortality has fallen sharply \[3\]. Urinary tract infections (UTIs) affect an estimated 150 million people each year, and E. coli is their most common cause \[4\]. At the same time, antimicrobial resistance (AMR) increasingly threatens the effectiveness of antibiotics: in 2019, AMR directly caused an estimated 1.27 million deaths, with E. coli as the leading pathogen \[5\], and 39 million AMR deaths are forecast between 2025 and 2050 \[6\]. Because urine cultures take 24 to 72 hours \[7\], clinicians usually have to choose an antibiotic before results are available. Hospital antibiograms support this choice but ignore patient-specific factors \[8\]. The wrong choice either delays effective treatment or, if broad-spectrum antibiotics are used by default, accelerates resistance.

This project develops machine learning models that predict, for an individual patient, the probability that an E. coli urinary isolate is resistant to a given antibiotic, using only information available before culture results. Such predictions could support better-informed prescribing in the window before results arrive.

## 4. Objectives and Goals

The objective of this project is to predict whether an *E. coli* isolate from an urine culture will be resistant to a given antibiotic, to support antibiotic choice before culture results are reported.

1.  **Build the dataset.** Extract *E. coli* urine cultures with a clear susceptible or resistant label, giving 767122 culture–antibiotic pairs across 21 antibiotics. Use demographics, care setting, and the antibiotic as features.

2.  **Compare models.** Train one pooled classifier across all antibiotics, comparing eight approaches from a dummy baseline to gradient boosting and a neural network, and explain why some work better than others.

3.  **Avoid data leakage.** Split the data by patient so the model is always tested on unseen patients.

4.  **Evaluate per antibiotic.** Report AUROC, AUPRC, and Brier score for each antibiotic as well as overall, aiming for a per-antibiotic AUROC of at least 0.70 for first-line drugs.

5.  **Beat the antibiogram baseline.** Show whether patient-level predictions add value over each antibiotic's overall resistance rate.

## 5. Methodology

The project was implemented in Python 3.11 in a Jupyter notebook, using pandas and NumPy for data handling, scikit-learn for the classical models, TensorFlow/Keras for the neural network, and matplotlib for graphs. The dataset was downloaded from Kaggle with the kagglehub library. Resistance prediction was framed as a supervised binary classification task, with the laboratory susceptibility result as the label (1 = resistant, 0 = susceptible). A single pooled model was trained across all antibiotics, with the antibiotic as an input feature, using only information available before the culture result. The data was split by patient (80% training, 20% test), so every model is evaluated on patients it has not seen, and age was standardized using the training set only. Eight models, from a dummy baseline to gradient boosting and a neural network, were evaluated on the same test set using AUROC, AUPRC, and Brier score, both overall and per antibiotic.

## 6. Dataset

The project uses the Antibiotic Resistance Microbiology Dataset (ARMD), a de-identified dataset from Stanford Health Care published in *Scientific Data* in 2025 \[9\]. It covers adult patients from two academic-affiliated hospitals over more than 15 years, with microbiological cultures, susceptibility results for 55 antibiotics, and clinical and demographic information. The Kaggle version used here contains four of the original tables: cultures, demographics, laboratory values, and vital signs. The cultures table has 2,241,050 rows, one per culture, organism, and antibiotic tested, with identifiers, timestamps, and categorical variables (culture type, organism, antibiotic, care setting, susceptibility result). For privacy, ages are grouped into bands, gender is an anonymized binary variable, and timestamps are shifted.

The dataset was filtered in several steps:

| **Step**                                                 | **Rows remaining** |
|----------------------------------------------------------|--------------------|
| E. coli isolates                                         | 875,226            |
| Urine cultures only                                      | 812,308            |
| Clear label (susceptible or resistant)                   | 792,081            |
| Duplicates removed (one row per culture–antibiotic pair) | 790,563            |
| Conflicting labels removed (1,503 pairs)                 | 789,060            |
| Missing care setting or gender removed                   | 769,185            |
| Antibiotics with at least 1,000 tests (21 of 38)         | **767,122**        |

The final dataset covers about 57,000 cultures from about 37,000 patients, with 14% of culture–antibiotic pairs labeled resistant. ARMD was chosen because it is peer-reviewed, large enough for a pooled model with a held-out test set, contains real clinical data with patient identifiers for a patient-level split, and was designed for research on susceptibility prediction.

## 7. System Diagram/Block architecture

The pipeline consists of eight steps (Figure 1). The raw ARMD tables were filtered to E. coli urine cultures with clear labels, merged with demographics, and cleaned. Features were then encoded, and the data was split by patient into a training set (616,292 pairs) and a test set (150,830 pairs). Nine models were trained on the same training set and evaluated on the same test set.

![Figure 1. Pipeline Diagram](pipeline_diagram.png)

*Figure 1. Pipeline Diagram*

## 8. Data Visualization

Resistance rates differ greatly between antibiotics (Figure 2). Ampicillin has the highest rate (46%), followed by ampicillin/sulbactam (40%), tetracycline (36%), and trimethoprim/sulfamethoxazole (28%). Ciprofloxacin and levofloxacin are at about 22%, ceftriaxone at 12%, and nitrofurantoin below 2%, while resistance to carbapenems and amikacin is almost zero. These differences explain why pooled metrics are misleading, since knowing only the antibiotic already separates resistant from susceptible results well. They also leave carbapenems with too few resistant cases to evaluate reliably.

![Figure 2. Resistance Rate per Antibiotic](fig2_resistance_per_antibiotic.png)

*Figure 2. Resistance Rate per Antibiotic*

Resistance to the four first-line antibiotics was fairly stable between 2015 and 2023 (Figure 3). Trimethoprim/sulfamethoxazole declined slightly from about 30% to 25–27%, ciprofloxacin stayed at 21–23%, ceftriaxone rose slightly from about 8% to 12%, and nitrofurantoin remained below 3%. Before 2015, ceftriaxone was not routinely tested, so those years are not shown.

![Figure 3. Resistance over time.](fig3_resistance_trend.png)

*Figure 3. Resistance over time.*

Most cultures come from patients aged 55 to 84, with the largest group between 65 and 74 (Figure 4). The dataset is imbalanced: about 86% of culture–antibiotic pairs are susceptible and 14% resistant. For this reason, AUPRC was reported alongside AUROC, and accuracy was not used.

![Figure 4. Age distributon and class balance.](fig4_age_class_balance.png)

*Figure 4. Age distributon and class balance.*

## 9. Feature Engineering and Selection

The final model uses four inputs: age, gender, care setting (outpatient/inpatient), and the antibiotic being tested.

- **Age** was converted from bands to numbers using the midpoint of each band, then standardized. Age is a known risk factor for resistance, as older patients tend to have more healthcare contact and antibiotic exposure.

- **Gender** was used as the provided binary variable.

- **Care setting** was one-hot encoded as hospitalized patients are more likely to carry resistant organisms.

- **Antibiotic** was one-hot encoded into 21 columns because resistance rates range from about 0.1% for carbapenems to 46% for ampicillin.

Patient and culture IDs were excluded because they carry no clinical meaning and could let a model memorize patients. The organism name was excluded because some names contain the resistance result itself, for example "E. coli (carbapenem resistant)," which would leak the label. Results for other antibiotics from the same culture were excluded, since they are not available before testing. The strongest known predictors, prior antibiotic exposure and prior resistant infections, are not included in the Kaggle version of ARMD. The logistic regression coefficients (Figure 5) show that inpatients had about 21% higher odds of resistance than outpatients, and that older age slightly increased the risk (about 17% higher odds per 21 years). Gender had the largest patient effect, with about 1.7 times higher odds for the group coded 1, but since gender is anonymized, the group cannot be identified. All patient effects were much smaller than the differences between antibiotics.

![Figure 5. Logistic regression coefficients.](fig5_logreg_coefficients.png)

*Figure 5. Logistic regression coefficients.*

## 10. Machine Learning Models used

| Model               | Settings                                                                         | Why included                                                                                        |
|---------------------|----------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| Dummy baseline      | Each antibiotic's resistance rate in the training set                            | Represents the hospital antibiogram clinicians use today; reference for all other models            |
| Linear regression   | Default settings; predictions clipped to 0–1                                     | Shows why a regression model is unsuited to classification                                          |
| Logistic regression | max_iter = 1000                                                                  | Simple, interpretable classification baseline                                                       |
| k-nearest neighbors | k = 5                                                                            | Distance-based model                                                                                |
| Decision tree       | max_depth = 6, min_samples_leaf = 100                                            | Interpretable rule-based model                                                                      |
| Random forest       | 100 trees                                                                        | Ensemble of trees, reduces variance                                                                 |
| Gradient boosting   | HistGradientBoosting, learning rate 0.1, early stopping (103 trees used)         | Strong model for tabular data                                                                       |
| Naive Bayes         | BernoulliNB, default settings                                                    | Probabilistic model that assumes features are independent; tests how much that simplification costs |
| Neural network      | One hidden layer (64 ReLU units), sigmoid output, Adam optimizer, early stopping | Tests whether a flexible model finds additional patterns                                            |

## 11. Experiments

Three main experiments were carried out.

*Pooled versus per-antibiotic evaluation.* The dummy baseline, which only knows each antibiotic's resistance rate, already reached an overall AUROC of 0.803, so pooled metrics mainly reflect differences between antibiotics, not between patients. All models were therefore also evaluated per antibiotic.

*Comparison of model types.* Random forest, gradient boosting, the neural network, and an unlimited decision tree all reached almost the same performance (overall AUROC about 0.815, mean per-antibiotic AUROC about 0.60). Since very different models reached the same result, the limiting factor is the information in the features, not the choice of model.

*Effect of model complexity.* Decision trees of increasing depth showed no overfitting, as training and test AUROC stayed almost identical. With only four inputs, there are few feature combinations, each with many training examples, so even a deep tree cannot memorize noise.

## 12. Evaluation Metrics

AUROC measures how well a model ranks resistant isolates above susceptible ones (0.5 = chance, 1.0 = perfect). AUPRC focuses on the resistant class and is more informative for imbalanced data; its baseline is the share of resistant cases, about 14% here. The Brier score is the mean squared difference between predicted probabilities and outcomes (lower is better) and reflects both ranking and calibration. Accuracy was not used, since always predicting "susceptible" would already reach 86%. Because the overall AUROC is inflated by differences between antibiotics, the main metric was the mean per-antibiotic AUROC across the 17 antibiotics with at least 50 resistant test cases. The best models, gradient boosting and the neural network, reached an overall AUROC of 0.815 and a mean per-antibiotic AUROC of 0.60, compared with 0.803 and 0.50 for the dummy baseline. AUPRC improved from 0.352 to 0.385 and the Brier score from 0.1013 to 0.0996. The models add some patient-level information, but the improvement is small, and the per-antibiotic AUROC stayed below the 0.70 target.

## 13. Comparison Tables and Graphs

| **Model**               | **Overall AUROC** | **Mean per-antibiotic AUROC** | **AUPRC** | **Brier** |
|-------------------------|-------------------|-------------------------------|-----------|-----------|
| Dummy baseline          | 0.803             | 0.500                         | 0.352     | 0.101     |
| Linear regression       | 0.810             | 0.593                         | 0.377     | 0.100     |
| Logistic regression     | 0.812             | 0.592                         | 0.376     | 0.100     |
| k-nearest neighbors     | 0.710             | 0.524                         | 0.256     | 0.121     |
| Decision tree (depth 6) | 0.758             | 0.518                         | 0.344     | 0.102     |
| Random forest           | 0.815             | 0.600                         | 0.385     | 0.100     |
| Gradient boosting       | 0.815             | 0.603                         | 0.385     | 0.100     |
| Naive Bayes             | 0.811             | 0.588                         | 0.374     | 0.101     |
| Neural network          | 0.814             | 0.605                         | 0.382     | 0.100     |

![Figure 6. Model comparison.](fig6_model_comparison.png)

*Figure 6. Model comparison.*

Random forest, gradient boosting, and the neural network performed best and almost identically (Figure 6). Logistic regression, linear regression, and Naive Bayes were only slightly behind, so the simple models captured almost all of the available information. kNN with k = 5 and the depth-6 decision tree performed worst, for the reasons described in section 14.

The per-antibiotic heatmap (Figure 7) shows clear differences between drugs. The models were best for the cephalosporins, aztreonam, tobramycin, and the fluoroquinolones (AUROC about 0.62–0.66) and weakest for ampicillin, trimethoprim/sulfamethoxazole, and tetracycline (about 0.52–0.56). A likely explanation is that resistance to these older drugs is common in the community regardless of age or hospital contact, whereas cephalosporin resistance is more often linked to healthcare exposure, which care setting and age partly capture.

![Figure 7. Pre-antibiotic AUROC heatmap.](fig7_heatmap.png)

*Figure 7. Pre-antibiotic AUROC heatmap.*

## 14. Optimization Results

| **Experiment**    | **Setting**                                                          | **Test AUROC** | **Mean per-antibiotic AUROC** |
|-------------------|----------------------------------------------------------------------|----------------|-------------------------------|
| Decision tree     | max_depth = 2                                                        | 0.633          | 0.502                         |
|                   | max_depth = 6                                                        | 0.758          | 0.518                         |
|                   | max_depth = 15                                                       | 0.813          | 0.579                         |
|                   | no limit                                                             | 0.815          | 0.604                         |
| kNN               | k = 5                                                                | 0.710          | 0.524                         |
|                   | k = 25                                                               | 0.788          | 0.555                         |
|                   | k = 100                                                              | 0.809          | 0.587                         |
| Gradient boosting | 6 combinations of learning rate (0.05–0.3) and max_depth (3 or none) | 0.814–0.815    | 0.602–0.604                   |

For the decision tree, depth had the largest effect (Figure 8). Shallow trees used their splits to separate antibiotics and never reached the patient features, so their per-antibiotic AUROC stayed at about 0.5, no better than the baseline; without a depth limit, it rose to 0.604. For kNN, more neighbors improved performance considerably: with k = 5, predicted probabilities can only take six values (0, 0.2, ..., 1), which makes them coarse and noisy, while with k = 100 kNN approached the other models. For gradient boosting, tuning had almost no effect, as smaller learning rates needed more trees but reached the same performance. This confirms that, with the available features, about 0.60 per-antibiotic AUROC is the upper limit.

![Figure 8. Decision tree depth.](fig8_tree_depth.png)

*Figure 8. Decision tree depth.*

## 15. Testing Graphs

The ROC curves across all antibiotics (Figure 9) are almost identical for all models, including the dummy baseline, because the pooled curve is dominated by differences between antibiotics. For ciprofloxacin alone, the dummy baseline lies on the diagonal, while the trained models are clearly above it (AUROC about 0.63). The precision-recall curves show a similar small improvement; the dummy baseline's curve has only a few points, since it predicts only 21 different probabilities.

![Figure 9. ROC and precision recall curves.](fig9_roc_pr_curves.png)

*Figure 9. ROC and precision recall curves.*

The calibration plot (Figure 10) shows that all models are well calibrated: predicted probabilities closely match the observed resistance rates. However, no prediction is higher than about 45%, so with a standard threshold of 0.5, every isolate would be classified as susceptible. The predictions are therefore useful as risk estimates rather than yes/no decisions, and stronger features would be needed for confident predictions.

![Figure 10. Calibration plot.](fig10_calibration.png)

*Figure 10. Calibration plot.*

## 16. Standards and Constraints

To keep the results trustworthy and reproducible, the data has been split by patient, fitted the scaler on the training data only, used only information available before the culture result, and fixed the random seeds. The model is a retrospective proof of concept. Before being used with real patients, a tool like this would need testing in practice and, depending on the country, regulatory approval. The main practical constraints were the data, computing power, and time. The Kaggle version of ARMD is missing the tables on prior antibiotic use and prior infections, which limited the features that could be used for the scope of this project. The focus was put on one only organism, one culture type, and a small set of features.

## 17. Bias, Ethics and Fairness

The data comes from a single health system in California, so it may not represent other hospitals or countries. About two thirds of ARMD patients are female (66.9%) \[9\], which is expected for urinary infections but means the model has seen fewer male patients. Gender is anonymized, and the Kaggle version contains no information on race, ethnicity, or income, so fairness could only be checked in a limited way. \[Placeholder: add subgroup results, e.g. "Performance was similar across gender groups, age groups, and care settings."\]

Because age is a feature, older patients get higher predicted risks, which could lead to more broad-spectrum antibiotics for older patients as a group. Missing a resistant infection can delay effective treatment, while overestimating resistance leads to unnecessary broad-spectrum use, so a model like this should only support clinical decisions and never replace laboratory testing.

## 18. Limitations

- **Limited features:** the strongest predictors of resistance, prior antibiotic use and prior resistant infections, are missing from the Kaggle version. This is the most likely reason the per-antibiotic AUROC stayed below the 0.70 target.

- **Rare resistance:** for carbapenems, resistance is so rare that the test set contains too few resistant cases to evaluate them reliably.

- **Coarse data:** age is only available in bands, and care setting only distinguishes inpatient from outpatient.

- **Single center, retrospective:** the model was not tested on other hospitals, on future data, or in clinical practice.

- **Known organism:** the model assumes the organism is already identified as *E. coli*, which isn't always the case when treatment starts.

## 19. Demo or Video

No demo or video was produced for this project.

## 20. Conclusion and Future Work

This project built a complete pipeline to predict antibiotic resistance in E. coli urinary infections and compared nine models. The best models reached a mean per-antibiotic AUROC of 0.60, compared with 0.50 for the antibiogram baseline, with well-calibrated predictions. Since very different models reached the same result and tuning had almost no effect, the main limit was the features, not the model. Pooled metrics proved misleading, as the baseline already reached an overall AUROC of 0.803 just by knowing the antibiotic. The predictions improved only slightly on the antibiogram and are not yet strong enough to guide treatment. Future work should add patient history features, such as prior resistant cultures and prior antibiotic use, from the full ARMD dataset, develop the recommendation rule, validate the model on future data and other hospitals, and extend the approach to other organisms such as *Klebsiella pneumoniae.*

## References

\[1\] GBD 2019 Antimicrobial Resistance Collaborators. Global mortality associated with 33 bacterial pathogens in 2019: a systematic analysis for the Global Burden of Disease Study 2019. *The Lancet*. 2022;400(10369):2221–2248. doi:10.1016/S0140-6736(22)02185-7

\[2\] American Chemical Society. Discovery and Development of Penicillin. International Historic Chemical Landmark. <https://www.acs.org/education/whatischemistry/landmarks/flemingpenicillin.html>

\[3\] Armstrong GL, Conn LA, Pinner RW. Trends in infectious disease mortality in the United States during the 20th century. *JAMA*. 1999;281(1):61–66. doi:10.1001/jama.281.1.61

\[4\] Flores-Mireles AL, Walker JN, Caparon M, Hultgren SJ. Urinary tract infections: epidemiology, mechanisms of infection and treatment options. *Nature Reviews Microbiology*. 2015;13:269–284. doi:10.1038/nrmicro3432

\[5\] Antimicrobial Resistance Collaborators. Global burden of bacterial antimicrobial resistance in 2019: a systematic analysis. *The Lancet*. 2022;399(10325):629–655. doi:10.1016/S0140-6736(21)02724-0

\[6\] GBD 2021 Antimicrobial Resistance Collaborators. Global burden of bacterial antimicrobial resistance 1990–2021: a systematic analysis with forecasts to 2050. *The Lancet*. 2024;404(10459):1199–1226. doi:10.1016/S0140-6736(24)01867-1

\[7\] Using routine laboratory tests to perform early prediction of urine culture results. *medRxiv* preprint, 2025. doi:10.1101/2025.11.24.25340905

\[8\] Machine Learning–Based Prediction of Antimicrobial Susceptibility: A Step Towards Precision Antimicrobial Stewardship. PubMed Central, PMC12919605.

\[9\] Nateghi Haredasht F, et al. Antibiotic Resistance Microbiology Dataset (ARMD): A Resource for Antimicrobial Resistance from EHRs. *Scientific Data*. 2025;12:1299. doi:10.1038/s41597-025-05649-7
