# RoomSense · Room occupancy estimation

RoomSense estimates **0, 1, 2 or 3 people** from 16 readings across seven sensor nodes. Choose a sample, inspect the room and compare the predictions of five classifiers. Random Forest is selected by default because it ranked first by tuned cross-validation macro F1.

**To open the website, run [app.py](app.py)** after installing the dependencies. Flask loads the original models directly from [results.zip](results.zip). Leave the archive zipped. Opening the website never trains a model.

## Where to find the code

| File | Purpose |
|---|---|
| [ML_Project.ipynb](ML_Project.ipynb) | The whole study, from cleaning and exploratory charts to cross-validation, tuning, evaluation, feature importance and model export. The final cell checks the website independently. |
| [app.py](app.py) | The Flask server, data validation, model loading, training on request, evaluation and prediction. |
| [index.html](index.html) | All seven pages in one Jinja template. Styles are inside `<style>`. The script at the bottom handles the room view, sensor controls, charts and forms. Search for `request.endpoint` to jump to a page. |

The remaining project files are [dataset.csv](dataset.csv), [results.zip](results.zip), [requirements.txt](requirements.txt), [render.yaml](render.yaml) and this guide. Git uses `.gitignore` to exclude local environments, temporary files and new notebook results.

[Run locally](#run-locally) · [Run the notebook](#run-the-notebook) · [Screenshots and video](#screenshots-and-video) · [Deploy with Render](#deploy-with-render)

## Run locally

Use Python 3.12. On GitHub, choose **Code → Download ZIP** and extract the outer archive once, or clone this repository. Open a terminal in the directory containing [app.py](app.py).

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Stop the server with Ctrl+C. If port 5000 is occupied, set the `PORT` environment variable to another free port. On macOS, XGBoost may require the OpenMP runtime from `brew install libomp`. Linux x86-64 uses the smaller CPU-only XGBoost wheel. The other platforms use the standard XGBoost wheel.

Start with **Prediction**, load an example and select **Predict occupancy**. Use the Flask address above because the server fills in the sensor values and calls the model.

## Run the notebook

You can read the saved tables and figures on GitHub. To repeat the analysis, use the environment from the local installation steps and install Jupyter if you need it.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install notebook
.\.venv\Scripts\python.exe -m notebook ML_Project.ipynb
```

**macOS or Linux with the virtual environment active**

```bash
python -m pip install notebook
python -m notebook ML_Project.ipynb
```

Run the cells in order from the project directory. The notebook reads `dataset.csv`, trains all five classifiers and checks that each saved classifier reproduces its predictions. The export creates **`new_results.zip`** with the outputs of this run. A repeat run replaces this file. The original **`results.zip`** stays unchanged, so re-running the study has no effect on the website.

The optional last cell can run by itself. It uses the Flask test client to check all seven pages and submit four examples to each saved classifier. These checks exercise the site. Section 10 of the notebook evaluates the models on the held-out test data.

## Screenshots and video

Open `results.zip` and look in **`demo/`** for `screenshots.pdf` (nine screen captures), `walkthrough.mp4` (captioned demo) and `home.png`. You can copy these files out for submission and leave the archive in place.

The same archive stores the application's resources.

- `occupancy_outputs/` contains the cleaned CSV, original stratified split, scaling transformer and exploratory charts.
- `model_outputs/` contains the fitted classifiers, metadata, evaluation tables, predictions and figures. The comparison table reads `final_results.csv`.
- `assets/` contains the meeting room photo, floor plan, logo, fonts and font license.

## Try the app

1. **Home** lets you inspect any of the 4,868 saved test samples. Enter its row number or use the arrows. Select S1–S7 in the photograph, the floor plan or the sensor menu. **All 16 readings** shows the complete input. **Predict occupancy** carries that sample to the prediction form. The comparison table below the room always shows the saved project results, even when an upload is active.
2. **Dataset** shows the cleaned data, a ten-row preview, descriptive statistics, class balance and seven exploratory plots. Expand **Preprocessing preview** to inspect the saved cleaning transform. Use **Select or upload CSV** to switch sources.
3. **Training** lets you load a saved model immediately or explicitly train one model at a time on the selected data. Repeat with another model to build a comparison. Full training can take several minutes on a small CPU.
4. **Evaluation** separates **Saved results**, **Project retraining** and the current **Upload**. Choose a model to inspect the best parameters, confusion matrix and ROC curves. Session runs include a download link for the fitted pipeline.
5. **Prediction** opens with the selected sample or the first project test row by default. Choose a labeled example or edit all 16 readings. Select a saved or session model and click **Predict occupancy**. The label comes from the estimator's decision. The bars come from `predict_proba` when available. SVM probability calibration can rank classes differently from its decision.
6. **Feature importance** displays the original Random Forest and XGBoost charts with explanations. New runs also support Decision Tree, Naive Bayes and SVM.
7. **About** covers scope, the dataset reference, synthetic data, evaluation limits and future work.

## Reading the sensor view

The photograph and floor plan show an illustrative meeting room. The sensor positions are schematic. The supplied data has no sensor coordinates or room images. The application uses the numeric readings only.

- S1 through S4 each provide temperature, light and sound readings. S5 records the CO₂ level and its slope. S6 and S7 detect motion.
- A miniature histogram shows the distribution of each continuous feature across the saved test set. Each bar covers an equal range of values, with its height relative to the most populated bin. Hover over a bar for the range and count. The green line marks the selected reading.
- These charts are descriptive. They do not show a time series or enter training. The labels on the project test rows are used for evaluation, never as features.

## CSV format

Download **Example CSV** from Dataset for a 48-row practice file. It consists of project observations and is unsuitable as independent validation. Use a comma-separated UTF-8 file with these exact columns in any order.

```csv
S1_Temp,S2_Temp,S3_Temp,S4_Temp,S1_Light,S2_Light,S3_Light,S4_Light,S1_Sound,S2_Sound,S3_Sound,S4_Sound,S5_CO2,S5_CO2_Slope,S6_PIR,S7_PIR,Room_Occupancy_Count
```

| Fields | Format |
|---|---|
| S1–S4 Temp | Degrees Celsius |
| S1–S4 Light | Nonnegative lux |
| S1–S4 Sound | Nonnegative amplifier output in volts |
| S5 CO₂ | Positive parts per million |
| S5 CO₂ slope | Change in CO₂ over a sliding window, including negative values |
| S6 and S7 PIR | 0 for no motion or 1 for motion |
| Room_Occupancy_Count | Required integer label from 0 to 3 |

The app limits requests to 5 MB and uploads to 25,000 rows. It removes exact duplicates from the in-memory copy and rejects malformed headers, invalid sensor values, empty sensor columns and missing labels. Use a blank field for a missing sensor value. Each class must occur at least five times in the training partition and once in the test partition. Smaller files can still be explored.

## Data and methods

The supplied [project CSV](dataset.csv) contains 16,235 records. Only the filename changed from `Occupancy_Estimation_16235_10_Duplicates.csv` to `dataset.csv`. It includes synthetic readings derived from measurements. Removing 10 exact duplicates left 16,225 records. All features are numeric, including the two binary PIR flags. No categorical encoding was needed. There are no timestamps or per-row flags identifying synthetic samples.

The sensor schema matches the [UCI Room Occupancy Estimation dataset](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) by Adarsh Pal Singh and Sachin Chaudhari, [DOI 10.24432/C5P605](https://doi.org/10.24432/C5P605). The expanded project CSV differs from that public release. Its exact augmentation procedure is undocumented in the supplied archive.

**Interpret scores cautiously.** Similar synthetic and measured rows may fall on opposite sides of a random split. The resulting scores may be optimistic. Independent measured data from other rooms and times is needed to assess generalization. The model cannot estimate counts above three. Importance scores describe model behavior and do not prove causation.

### Preprocessing and inference

- The app takes the input order, class labels and selected model from `model_outputs/model_info.pkl`. It sends a raw, ordered one-row DataFrame to the chosen classifier.
- Naive Bayes and SVM contain their own fitted StandardScaler. Decision Tree, Random Forest and XGBoost consume unscaled inputs.
- The separate `occupancy_outputs/preprocessor.joblib` from the preprocessing section standardizes 14 continuous columns and passes PIR flags through. The app uses this for the dataset preview only. Applying it to model inputs would change the representation used in training.
- For incomplete uploads, a pipeline learns medians for continuous features and the most frequent PIR values inside each training fold. Prediction requires all 16 readings. The app only loads trusted, bundled joblib files and never deserializes an uploaded model.

### Evaluation protocol

1. Use a stratified 70/30 split with seed 42. The supplied split has 11,357 training and 4,868 test observations.
2. Run five-fold shuffled stratified validation on the training set. Report the baseline mean and population standard deviation of accuracy and macro F1.
3. Evaluate four parameter combinations per classifier with RandomizedSearchCV on the same folds. Rank by best mean validation macro F1. The [model notebook](ML_Project.ipynb) selected **Random Forest** on this criterion.
4. Refit each selected configuration on the training partition. Use the held-out test partition once for predictions and probabilities. Report accuracy, macro precision, recall and F1, confusion matrix, class-wise ROC and macro one-vs-rest AUC.
5. Read saved comparisons from `model_outputs/final_results.csv`, including baseline CV, tuned CV and test scores. The original PNG files supply the saved charts. New runs compute their own scores and plots. The app sets SVM calibration seed 42 for new runs. The notebook used an unspecified calibration seed, so fresh SVM probabilities and AUC can differ slightly.
6. Tree models expose their native importance values. For new Naive Bayes and SVM models, permutation importance measures change in training macro F1 with two repeats and up to 1,000 training rows. Compare within each model because the scales differ.

## Deploy with Render

Flask uses a WSGI web server. The included `render.yaml` configures a Render web service with Gunicorn.

1. Connect Render to the GitHub repository and select the `main` branch. The [Blueprint](render.yaml) is in the repository root. Check dataset redistribution rights before making the repository or service public.
2. In Render, create a **Blueprint** from the repository. Review the selected service plan and deploy. Render generates a session signing key. The health check is `/health`.
3. For a manual Python web service use the following settings and a random private `SECRET_KEY` environment variable.

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 600 app:app` |
| Python | 3.12 |
| OMP_NUM_THREADS and OPENBLAS_NUM_THREADS | 1 each |

Once deployed, open the assigned HTTPS address and try a saved prediction. The service is designed for a small university demo. A single process keeps the eight most recently accessed browser workspaces in memory. Only one training request runs at a time. A restart or workspace eviction clears uploads and new models. Replacing or removing an upload also clears its associated runs. Download trained pipelines before leaving. Original files remain unchanged. Public access to training can consume significant CPU and memory. Restrict access for a larger or unattended deployment.

## Visual sources

The [meeting room photograph](https://images.unsplash.com/photo-1497366811353-6870744d04b2?w=1600&q=88) is provided via [Unsplash](https://unsplash.com/license). The schematic floor plan and the room markers were drawn for this interface. The original figures are preserved in the archive. The interface uses locally bundled [IBM Plex Sans and IBM Plex Mono](https://github.com/IBM/plex) under the SIL Open Font License. The copyright notices and shared license are in `assets/FONT-LICENSE.txt` inside `results.zip`.
