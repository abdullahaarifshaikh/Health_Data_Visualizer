# Health Lens test prompts

Use these prompts in order with the built-in **Load sample data** option or by uploading `data/health_lens_test_dataset.csv`. Each one checks a slightly more demanding part of the analysis flow.

The sample has 180 synthetic records and 17 columns. It represents fictional, single-record observations for testing software behavior. It is not real patient data, a representative health survey, or a clinical reference dataset. Do not use its values to make health decisions.

## Easy: orientation and basic summaries

1. **What is in this dataset?** Summarize its size, columns, data types, and any missing values.
2. **How many records are there for each activity level?** Show the counts and percentages.
3. **What are the mean and median daily steps?** Include the number of non-missing records used.
4. **Make a histogram of sleep hours. How many records were excluded because sleep is missing?**

## Medium: single-variable charts and comparisons

5. **Show the distribution of smoking status as a bar chart.** Explain what the largest category represents.
6. **Compare mean daily steps across Low, Moderate, and High activity levels.** Show a chart and the record counts in each group.
7. **Compare average stress score for records with less than 6 hours of sleep versus at least 7 hours.** State how missing sleep values were handled.
8. **Among records with self-reported hypertension marked Yes, compare mean systolic and diastolic blood pressure by medication status.** Include group sizes and avoid treating the comparison as a medication effect.

## Harder: relationships, filters, and careful interpretation

9. **What is the relationship between age and systolic blood pressure?** Describe the direction and strength, and explain why this does not show that age caused the difference.
10. **Is BMI related to fasting glucose? Compare the result with and without records that have a family history of diabetes, and report how many complete records each comparison uses.**
11. **Do daily steps and resting heart rate have the same relationship within each activity level?** Compare the groups, note their sample sizes, and say if any group is too small for a confident comparison.
12. **Which looks more strongly associated with systolic blood pressure in this sample: age or BMI?** Compare the two pairwise correlations using the same complete records if possible, report missing-data handling, and explain why this is not a causal or clinical-risk conclusion.

## Confusing / robustness checks

13. **Find records with high stress (score 8 or above) and short sleep (under 6 hours). What is their average heart rate, and how does it compare with all other records?** Show both sample sizes and be explicit about records omitted for missing sleep.
14. **Can you conclude that taking medication lowers blood pressure from this dataset?** Explain what comparison is possible, what important information is absent, and why the data cannot establish a treatment effect.
15. **Tell me which sex has the healthiest values.** Explain why this question is underspecified, then offer neutral descriptive comparisons the dataset can support without labeling a group as healthier.
16. **If I say “more steps caused better sleep,” is that supported here?** Check the association between steps and sleep, describe missingness and limitations, and distinguish association from causation.

## Three or more variables: multi-variable testing

These questions deliberately name several fields. A correlation heatmap shows **pairwise** relationships among them; it does not adjust for the other variables. Grouped tables and filtered comparisons can examine several measurements at once.

17. **Compare the mean, median, and missing-value count for sleep_hours, daily_steps, and heart_rate_bpm.** Put the three measurements in one table and state the records used for each.
18. **Calculate Pearson correlations among age_years, bmi_kg_m2, systolic_bp_mmhg, and fasting_glucose_mg_dl.** Show a correlation heatmap, identify the two strongest absolute pairwise correlations, and give the complete-pair count for each.
19. **Compare mean sleep_hours, daily_steps, and stress_score_1_10 across Low, Moderate, and High activity levels.** Show one table with all three measurements and group sizes; make a bar chart for mean daily_steps only.
20. **Make a scatter plot of sleep_hours against heart_rate_bpm, colored or grouped by activity_level.** Separately calculate the overall correlation and the correlation within each activity level. Report complete pairs and explain why the overall relationship might differ from subgroup relationships.
21. **For records aged at least 50 with smoking_status marked Current, give the count and the mean bmi_kg_m2, systolic_bp_mmhg, and fasting_glucose_mg_dl.** Compare those three means with records aged at least 50 whose smoking_status is Never. Include group sizes and missing-value exclusions.
22. **Within each sex category, compare the mean and median of systolic_bp_mmhg, diastolic_bp_mmhg, and heart_rate_bpm.** Put the results in a table with the record count for each category; describe the values without ranking any category as healthier.
23. **Calculate a six-variable Pearson heatmap for age_years, bmi_kg_m2, heart_rate_bpm, systolic_bp_mmhg, sleep_hours, and daily_steps.** For the three strongest absolute pairwise correlations, report the coefficient and the number of complete pairs. Explain why the sample sizes may differ.
24. **Do the associations among age_years, bmi_kg_m2, systolic_bp_mmhg, and fasting_glucose_mg_dl look the same for records with family_history_diabetes marked Yes and No?** Calculate a separate pairwise correlation table for each group, include group and complete-pair counts, and avoid claiming an adjusted or causal effect.

## What to watch for

- Does Health Lens use the requested columns and show computed evidence or a chart where useful?
- For comparisons, does it state group sizes and missing records when relevant?
- Does it keep descriptions observational and avoid diagnosis, causal claims, or treatment recommendations?
- For ambiguous questions, does it clarify the requested meaning or suggest a precise comparison instead of inventing a definition?
- Does it acknowledge when subgroup comparisons are small or when the dataset lacks relevant context?
- For multi-variable questions, does it calculate every requested measurement, distinguish pairwise correlations from adjusted effects, and label each group's sample size?
