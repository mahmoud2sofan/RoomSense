"""Run from the project directory with python -m unittest discover -s tests -v."""
from io import BytesIO
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import app as site


class RoomSenseTests(unittest.TestCase):
    def setUp(self):
        site.app.testing = True
        self.client = site.app.test_client()
        self.client.get("/")
        with self.client.session_transaction() as session:
            self.token = session["key"]

    def post(self, path, **values):
        return self.client.post(path, data=dict(token=self.token, **values), follow_redirects=True)

    def upload(self, df):
        return self.post("/dataset", action="upload",
                         file=(BytesIO(df.to_csv(index=False).encode()), "my_data.csv"))

    def check_png(self, url, path=None):
        with self.client.get(url) as image:
            self.assertEqual(image.status_code, 200)
            self.assertTrue(image.data.startswith(b"\x89PNG"))
            if path:
                self.assertEqual(image.data, path.read_bytes())

    def test_pages_serve_without_training(self):
        with patch("app.train", side_effect=AssertionError("unexpected training")):
            for route in ["/", "/about", "/dataset", "/training", "/prediction",
                          "/evaluation", "/importance", "/evaluation?source=project",
                          "/importance?source=project", "/health"]:
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200, route)
        self.assertIn("No training results", self.client.get("/evaluation?source=project").text)

    def test_original_files_and_preprocessor(self):
        raw = site.read_table(site.RAW)
        cleaned = raw.drop_duplicates().reset_index(drop=True)
        pd.testing.assert_frame_equal(cleaned, site.project_data())
        x, xt, y, yt = site.split_data(cleaned)
        for name, data in [("X_train", x), ("X_test", xt), ("y_train", y), ("y_test", yt)]:
            expected = site.read_table(site.DATA / f"{name}.csv")
            np.testing.assert_allclose(np.asarray(data).reshape(expected.shape), expected)
        np.testing.assert_array_equal(xt.index, site.read_table(site.DATA / "test_rows.csv").row)
        prep = site.load_artifact(site.DATA / "preprocessor.joblib")
        for name, data in [("train", x), ("test", xt)]:
            scaled = site.read_table(site.DATA / f"{name}_scaled.csv")
            np.testing.assert_allclose(prep.transform(data), scaled[site.FEATURES], atol=1e-10)
        for key in site.EDA:
            self.check_png(f"/plot/{key}", site.DATA / f"{key}.png")
        for name in [site.BEST, "XGBoost"]:
            self.check_png(f"/plot/importance?model={name}", site.MODELS / f"{site.slug(name)}_importance.png")

    def test_held_out_predictions_and_scores(self):
        x = site.read_table(site.DATA / "X_test.csv")
        y = site.read_table(site.DATA / "y_test.csv")[site.TARGET]
        for row in site.saved_scores():
            name = row["Model"]
            with self.subTest(model=name):
                model = site.saved_model(name)
                self.assertEqual(list(model.feature_names_in_), site.FEATURES)
                actual = site.read_table(site.MODELS / f"{site.slug(name)}_predictions.csv")
                pred = model.predict(x)
                np.testing.assert_array_equal(actual.Actual, y)
                np.testing.assert_array_equal(actual.Predicted, pred)
                self.assertAlmostEqual(row["Accuracy"], accuracy_score(y, pred))
                for key, metric in [("Precision", precision_score), ("Recall", recall_score),
                                    ("F1-score", f1_score)]:
                    self.assertAlmostEqual(row[key], metric(y, pred, average="macro"))
                probs = model.predict_proba(x)
                np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
                self.assertAlmostEqual(row["Macro AUC"], roc_auc_score(y, probs, multi_class="ovr"))
                for kind in ("cm", "roc"):
                    plot = f"{kind}_{name.replace(' ', '_')}.png"
                    self.check_png(f"/plot/{kind}?model={name}", site.MODELS / plot)

    def test_load_and_predict_all_classes(self):
        examples = site.class_examples()
        for name in site.NAMES:
            with self.subTest(name=name):
                response = self.post("/training", model=name, action="load")
                self.assertIn(f"Loaded {name}", response.text)
                for c, readings in examples.items():
                    response = self.post("/prediction", model=f"saved|{name}", **readings)
                    expected = f"{c} person" if c == 1 else f"{c} people"
                    self.assertIn(f'prediction-value">{expected}', response.text)
                    self.assertIn("Class probabilities", response.text)

    def test_upload_train_compare_download(self):
        df = site.project_data().groupby(site.TARGET).head(15).copy()
        df.loc[0, "S1_Light"] = np.nan
        df.loc[1, "S6_PIR"] = np.nan
        response = self.upload(pd.concat([df, df.iloc[:1]]))
        self.assertIn("1 duplicate removed", response.text)
        self.assertIn("2 missing values", response.text)
        self.assertIn("No training results", self.client.get("/evaluation?source=upload").text)
        for key in site.EDA:
            self.check_png(f"/plot/{key}?source=upload")
        for name in site.NAMES:
            with self.subTest(name=name):
                response = self.post("/training", action="train", source="upload",
                                     file="my_data.csv", model=name)
                self.assertIn(name + " details", response.text)
                url = f"?source=upload&model={name}"
                for plot in ["roc", "cm", "importance"]:
                    self.check_png("/plot/" + plot + url)
                self.assertIn("Top three features", self.client.get("/importance" + url).text)
                model = joblib.load(BytesIO(self.client.get("/download-model" + url).data))
                label, probs = site.predict(model, site.class_examples()[2])
                self.assertIn(label, site.CLASSES)
                self.assertAlmostEqual(sum(probs.values()), 1, places=5)
                response = self.post("/prediction", model="upload|" + name, **site.class_examples()[2])
                self.assertIn("Class probabilities", response.text)
        evaluation = self.client.get("/evaluation?source=upload")
        self.assertEqual(evaluation.text.count('<th><a href="/evaluation'), 5)
        self.assertIn("Saved notebook results", self.client.get("/evaluation").text)
        self.assertEqual(site.app.test_client().get("/evaluation?source=upload").status_code, 404)
        self.post("/dataset", action="project")
        self.assertIn("my_data.csv", self.client.get("/evaluation?source=upload").text)
        self.post("/dataset", action="clear")
        self.assertEqual(self.client.get("/evaluation?source=upload").status_code, 404)

    def test_explore_sample_and_predict(self):
        rows = site.test_rows()
        for i in [1, 2, len(rows)]:
            page = self.client.get(f"/?sample={i}&node=S5&view=plan")
            self.assertIn('data-view="plan"', page.text)
            self.assertIn('data-node="S5" aria-label="Inspect sensor S5" aria-pressed="true"', page.text)
            self.assertIn(f'/prediction?sample={i}', page.text)
            prediction = self.client.get(f"/prediction?sample={i}")
            self.assertIn(f'Test sample {i}', prediction.text)
            self.assertIn(f'value="{rows.iloc[i-1].S5_CO2}"', prediction.text)
        for histogram in site.test_histograms().values():
            self.assertEqual(sum(histogram["counts"]), len(rows))
        self.assertEqual(self.client.get("/?sample=0").status_code, 400)
        self.assertEqual(self.client.get(f"/prediction?sample={len(rows)+1}").status_code, 400)

    def test_invalid_inputs(self):
        self.assertEqual(self.client.post("/training").status_code, 400)
        for col, value in [("S1_Sound", -1), ("S7_PIR", 2), ("S1_Temp", "nan"),
                           ("S5_CO2", 0), ("S2_Light", "inf")]:
            readings = site.class_examples()[0]
            readings[col] = value
            response = self.post("/prediction", model="saved|SVM", **readings)
            self.assertIn("notice error", response.text)
        df = site.project_data().iloc[:3].copy()
        self.assertIn("Training needs", self.upload(df).text)
        self.assertIn("Expected the 16", self.upload(df.drop(columns=["S1_Temp"])).text)
        df.loc[1, site.TARGET] = 4
        self.assertIn("Each row needs", self.upload(df).text)
        self.assertIn("unavailable", self.post("/prediction", model="saved|Bad").text)
        self.assertEqual(self.client.get("/plot/not-a-plot").status_code, 404)


if __name__ == "__main__":
    unittest.main()
