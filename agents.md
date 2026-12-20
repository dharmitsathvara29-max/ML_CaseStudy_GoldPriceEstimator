# ROLE
You are a senior ML engineer and Python developer. Build a complete, runnable, well-documented solution for the case study below. Work autonomously: plan first, then create files, run the code, verify results, and fix any errors before finishing.

# CASE STUDY
Case Study 124: Gold Jewellery Price Estimator for Retail Shops (Supervised Learning: Regression).
A jewellery shop wants a quick price for a gold piece that includes the metal value and the making charge. Build a regression model from weight, purity in karat, making charge percentage and the day's gold rate index, and deploy a Streamlit app that shows the final price with a cost breakdown. Every design choice must be justified in markdown cells and in the README.

# TECH STACK
Python 3.10+, NumPy, pandas, scikit-learn, matplotlib, joblib, Streamlit, Jupyter. Create a virtual environment and a requirements.txt with pinned versions. Do not use any other ML library.

# PROJECT STRUCTURE
gold_price_estimator/
├── data/gold_sales.csv
├── notebook/gold_price_model.ipynb
├── models/gold_model.pkl
├── app/app.py
├── tests/test_table.csv
├── tests/generate_test_table.py
├── README.md
└── requirements.txt

# GROUND-TRUTH FORMULA (implement once as a reusable NumPy function)
BASE_RATE = 7000   # INR per gram of 24K gold, at index 100
rate_per_gram = BASE_RATE * gold_rate_index / 100
pure_gold_g   = weight_g * (karat / 24)
metal_value   = pure_gold_g * rate_per_gram
making_amount = metal_value * making_pct / 100
final_price   = metal_value + making_amount
Define the formula in one shared place (e.g. a small module or duplicated identically in the notebook and app) so everything stays consistent.

# STEP 1: DATASET (data/gold_sales.csv)
- Use np.random.seed(42) and put the seed in the notebook and README.
- Generate 400 rows with columns: weight_g, karat, making_pct, gold_rate_index, final_price_inr.
- Ranges: weight_g uniform 2 to 50 (round to 2 decimals); karat chosen from [14, 18, 22, 24]; making_pct uniform 5 to 25 (round to 1 decimal); gold_rate_index uniform 90 to 115.
- final_price_inr = exact formula x (1 + noise), where noise ~ Normal(0, 0.01) to mimic discounts and rounding. Round to whole rupees.
- Print df.describe() and check there are no nulls.

# STEP 2: NOTEBOOK (notebook/gold_price_model.ipynb)
Use clear markdown headings and write a justification paragraph before each major step. Sections:
1. Introduction and problem understanding.
2. Formula check with NumPy: compute pure gold content and exact prices for 5 to 8 hand-picked pieces. Show a worked example step by step, and compare with the dataset's noisy prices.
3. Data generation and EDA: summary stats, distributions, correlation heatmap, and a scatter plot of price vs weight coloured by karat.
4. Why a naive model struggles: explain in markdown that price is multiplicative (weight x karat x rate x making) while LinearRegression is additive.
5. Baseline model: LinearRegression on the raw 4 features. Report MAE, RMSE and R2 on the test set.
6. Engineered-feature model (main model):
   - Features: metal_value and making_amount, both computed with NumPy from the 4 inputs.
   - Because price = 1 x metal_value + 1 x making_amount, the learned coefficients should be about 1.0 each and the intercept about 0.
   - 80/20 train/test split with random_state=42.
   - Print and interpret the coefficients for each cost factor (rupees of price per rupee of metal value, and per rupee of making charge).
7. Evaluation: MAE and RMSE in rupees, R2, and the MAE as a percentage of the mean price. Include a baseline vs engineered comparison table and a predicted-vs-actual plot. Also add a residual plot.
8. Validation of the model against the exact formula on the sample pieces from section 2.
9. Save the model with joblib.dump to models/gold_model.pkl. Reload it and confirm that it predicts identically.
10. Karat validation logic: a function that flags any karat outside 14 to 24, with a demo.
11. Note on why the model must match the shop's rate sheet (see the NOTE section below).
12. Conclusions and limitations.

# STEP 3: STREAMLIT APP (app/app.py)
- Load the model from models/gold_model.pkl using a path relative to the file (os.path), cached with st.cache_resource.
- Sidebar or main inputs:
  * st.number_input for weight in grams (min 0.1, max 500, step 0.1, default 10.0)
  * st.number_input for karat (allow 1 to 30 so that invalid values can be entered and flagged; default 22)
  * st.slider for making charge % (0 to 30, step 0.5, default 12)
  * st.number_input for gold rate index (default 100.0) with a caption showing the resulting rate per gram
- VALIDATION: if karat is below 14 or above 24, show st.error("Karat must be between 14 and 24") and call st.stop() so that no price is shown. Also reject weight <= 0.
- Compute pure_gold_g, metal_value and making_amount with NumPy, then predict the final price with the loaded model.
- Display three st.metric cards in st.columns: Metal Value, Making Charge, Total Price, all formatted as INR with an Indian thousands separator (e.g. ₹71,867).
- Show a cost-breakdown section: pure gold content in grams, rate per gram, the percentage of the total that each component represents, and a bar or pie chart of the breakdown.
- Show a small "Model vs exact formula" line giving the model price, the formula price and the difference in rupees, as a transparency check.
- Add an expander titled "Why the model must match the shop's rate sheet" with the note.
- Keep the UI clean, with a page title, an icon and a footer showing the model's test MAE.
- The app must run with: streamlit run app/app.py

# STEP 4: TEST TABLE (tests/generate_test_table.py -> tests/test_table.csv)
Write a script that creates 8 test pieces, calculates the expected price from the exact formula, gets the app's price by calling the same prediction logic as the app (factor it into a shared function, or reload the model), and writes these columns:
piece_id, weight_g, karat, making_pct, gold_rate_index, expected_price, app_price, difference_inr, difference_pct.
Pieces must include: a typical 22K ring, 14K and 24K boundary cases, a very small weight (about 1 g), a very large weight (about 100 g), 0% making charge, a high making charge (30%), and a low or high gold rate index. Also print the table as markdown, and include it in the README. Comment on the differences (they should be tiny, within about 1 to 2%).

# NOTE: WHY THE MODEL SHOULD MATCH THE SHOP'S RATE SHEET (include in the notebook, the app and the README)
- The model only knows the patterns in its training data. If the shop's real rate sheet uses different conventions (22K = 91.6% instead of 22/24, wastage charges, GST, hallmarking fees, per-gram flat making charges), predictions will drift from actual billing.
- Gold rates change daily, so the rate must be an input (or the model retrained or recalibrated regularly).
- The exact rate-sheet formula remains the authority for billing; the model is a fast estimator and cross-check. Any gap above a set tolerance (e.g. 2%) should trigger a manual review.
- Recommend recalibrating on the shop's own real sales and tracking the error over time.

# QUALITY REQUIREMENTS
- Fully reproducible: the seed is fixed and every file runs top to bottom with no manual edits.
- Clean, commented, PEP8-style code with docstrings. No hard-coded absolute paths.
- Execute the notebook end to end (e.g. with nbconvert --execute) so that outputs are saved in it.
- Launch the Streamlit app headlessly to confirm that it starts without errors. Test the karat=12 and karat=26 error paths and the normal path.
- README.md: project overview, setup and run instructions, dataset description and seed, results table (MAE, RMSE, R2 for the baseline and engineered models), coefficients, the test table, screenshots or a description of the app, the justification note, and limitations.

# ACCEPTANCE CHECKLIST (verify each before finishing, and report results)
[ ] gold_sales.csv has 400 rows and the 5 required columns
[ ] Notebook runs fully with no errors and shows the formula check
[ ] Coefficients are about 1.0 and the intercept is near 0
[ ] Test MAE and RMSE are reported in rupees, with R2 above 0.99
[ ] Engineered model clearly beats the raw-feature baseline
[ ] gold_model.pkl saves and reloads correctly
[ ] The app shows 3 st.metric cards and a breakdown, and blocks karat outside 14 to 24
[ ] test_table.csv has 8 rows with expected vs app prices
[ ] README contains the justification and the rate-sheet note

# FINAL OUTPUT
When done, give a short summary: the files created, the key metrics, the command to run the app, and any assumptions you made (for example BASE_RATE and the definition of the rate index).