import json
import os
import webbrowser
from datetime import datetime
from pathlib import Path
from os import path
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

# Width / height of the camera frames each source was recorded at.
# MediaPipe divides x by the frame WIDTH and y by the frame HEIGHT, so on a wide frame the hand gets squashed sideways.
# DATASET_ASPECT is a guess: the HF dataset doesn't record frame sizes, and browser webcams default to 640x480 (4:3).
# CAMERA_ASPECT: set this to your webcam's frame.shape[1] / frame.shape[0] (OpenCV's default capture is usually 640x480).
DATASET_ASPECT = 640 / 480
CAMERA_ASPECT = 640 / 480

def normalize(sample, aspect=1.0):
    """sample: (21, 3) raw landmarks → (63,) normalized feature vector.
    aspect: width / height of the frame the landmarks came from."""
    pts = sample.astype(float)

    # 0. Aspect ratio: convert x (and z, which MediaPipe puts on roughly the same scale as x) from "fractions of the width"
    # into "fractions of the height", so x and y use the same unit. Then a hand's shape doesn't depend on the camera's aspect ratio.
    # (This must happen before step 2, because the knuckle distance used for scaling mixes x and y.)
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect

    # 1. Position: move the wrist to (0, 0, 0). That way, a hand in the top-left corner of the image will have the same features as a hand in the bottom-right corner.
    pts = pts - pts[0] #This substraction translates all values in the array so that the wrist 
    #(landmark 0) is at the origin (0, 0, 0). This is done by subtracting the coordinates of the wrist from all other landmarks. 
    #This way, the position of the hand in the image does not affect the features, making the model more robust to variations in hand placement.

    # 2. Size: divide by the wrist → middle-finger knuckle distance. That way hands that are closer/further from the camera will produce similar results. The wrist → middle-finger knuckle distance is a good choice because it is relatively stable across different hand poses.

    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        return None                 # broken sample, skip it
    pts = pts / scale

    return pts.flatten()            # (63,)

def load_dataset():
    X = []
    y = []
    aspects = []
    sources = []
    X_norm = []
    y_keep = []
    src_keep = []

    for root, dirs, files in os.walk("data/raw/asl-now"):
        # Prune in place so os.walk never descends into .cache (or its subfolders)
        dirs[:] = [d for d in dirs if not d.startswith(".cache") and not d.startswith("J") and not d.startswith("Z")] #Skipping J and Z because they are dynamic letters and cannot be represented by a single hand shape.

        for f in files:
            if not f.endswith(".json"):
                continue   

            path = os.path.join(root, f) #This method constructs a full file path by joining the root directory and the filename. It ensures that the path is constructed correctly regardless of the operating system.
            with open(path) as fh:
                pts = json.load(fh)

            if len(pts) != 21:
                print(f"Skipping {path} because it has {len(pts)} points instead of 21")
                continue
            sample = np.array([[pt["x"], pt["y"], pt["z"]] for pt in pts])
            X.append(sample)
            y.append(os.path.basename(root)) #This method extracts the last part of the path, which is the name of the directory containing the JSON file. This is used as the label for the sample.
            # Files saved by createtrainingimage.py come from your webcam, not from the HF dataset.
            aspects.append(CAMERA_ASPECT if f.startswith("_customtraining_") else DATASET_ASPECT)
            sources.append("mine-train" if f.startswith("_customtraining_") else "dataset")

    for sample, label, aspect, src in zip(X, y, aspects, sources):
        n = normalize(sample, aspect)
        if n is not None:          # skip broken samples
            X_norm.append(n)
            y_keep.append(label)
            src_keep.append(src)

    X_norm = np.array(X_norm)      # (N, 63)
    y_keep = np.array(y_keep)      # (N,)
    print(f"Normalized samples: {len(X_norm)}, Labels: {len(y_keep)}")
    return np.array(X_norm), np.array(y_keep), np.array(src_keep)

def load_dataset_custom():
    X = []
    y = []
    names = []
    X_norm = []
    y_keep = []
    names_keep = []

    for root, dirs, files in os.walk("data/clean"):
        # Prune in place so os.walk never descends into .cache (or its subfolders)
        dirs[:] = [d for d in dirs if not d.startswith(".cache") and not d.startswith("J") and not d.startswith("Z")] #Skipping J and Z because they are dynamic letters and cannot be represented by a single hand shape.

        for f in files:
            if not f.endswith(".json"):
                continue   

            path = os.path.join(root, f) #This method constructs a full file path by joining the root directory and the filename. It ensures that the path is constructed correctly regardless of the operating system.
            with open(path) as fh:
                pts = json.load(fh)

            if len(pts) != 21:
                print(f"Skipping {path} because it has {len(pts)} points instead of 21")
                continue
            sample = np.array([[pt["x"], pt["y"], pt["z"]] for pt in pts])
            X.append(sample)
            y.append(os.path.basename(root)) #This method extracts the last part of the path, which is the name of the directory containing the JSON file. This is used as the label for the sample.
            names.append(os.path.join(os.path.basename(root), f))

    for sample, label, name in zip(X, y, names):
        n = normalize(sample, CAMERA_ASPECT)
        if n is not None:          # skip broken samples
            X_norm.append(n)
            y_keep.append(label)
            names_keep.append(name)

    X_norm = np.array(X_norm)      # (N, 63)
    y_keep = np.array(y_keep)      # (N,)
    print(f"Normalized samples: {len(X_norm)}, Labels: {len(y_keep)}")
    return np.array(X_norm), np.array(y_keep), names_keep

def write_report(model, sections, X_all, y_all, src_all, X_custom, y_custom, names_custom, out_dir="reports"):
    """Fills src/report_template.html with this run's results and opens it in the browser.
    sections: list of (title, y_true, y_pred).
    X_all / y_all / src_all: every training-source sample (for the hand-shape, PCA and count plots).
    X_custom / y_custom / names_custom: the test recordings from data/clean."""
    labels = [str(c) for c in model.classes_]

    results = []
    for title, y_true, y_pred in sections:
        rep = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)
        rep = {k: v for k, v in rep.items() if k != "accuracy"}
        for v in rep.values():
            v["support"] = int(v["support"])
        results.append({
            "title": title,
            "acc": float(accuracy_score(y_true, y_pred)),
            "n": int(len(y_true)),
            "labels": labels,
            "report": rep,
            "cm": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        })

    # PCA over every sample, so the scatter shows where test recordings land relative to the dataset
    feats = np.concatenate([X_all, X_custom]) if len(X_custom) else X_all
    pcs = PCA(n_components=2, random_state=42).fit_transform(feats)

    r3 = lambda a: [round(float(v), 3) for v in a]
    samples = [{"l": str(l), "s": str(s), "p": r3(x), "pc": r3(pc)}
               for l, s, x, pc in zip(y_all, src_all, X_all, pcs)]

    if len(X_custom):
        preds = model.predict(X_custom)
        probs = model.predict_proba(X_custom)
        for i, (l, x, name, pred, pr) in enumerate(zip(y_custom, X_custom, names_custom, preds, probs)):
            top = np.argsort(pr)[::-1][:3]
            samples.append({
                "l": str(l), "s": "test", "p": r3(x), "pc": r3(pcs[len(X_all) + i]), "f": name,
                "pred": str(pred), "top": [[labels[j], round(float(pr[j]), 3)] for j in top],
            })

    stamp = datetime.now()
    data = json.dumps({"generated": f"{stamp:%Y-%m-%d %H:%M:%S}", "results": results, "samples": samples},
                      separators=(",", ":")).replace("</", "<\\/")
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_template.html")
    with open(template_path, encoding="utf-8") as fh:
        page = fh.read().replace("__REPORT_DATA__", data, 1)

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.abspath(os.path.join(out_dir, f"report_{stamp:%Y%m%d_%H%M%S}.html"))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"Report written to {out}")
    webbrowser.open_new_tab(Path(out).as_uri())

if __name__ == "__main__": #Only run this code if the script is executed directly, not when imported as a module.
    X_norm, y_keep, src_all = load_dataset()
    X_norm_custom, y_keep_custom, names_custom = load_dataset_custom()  # Load custom training data
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_keep,
        test_size=0.2,        # 20% held back for testing
        stratify=y_keep,      # keep the same letter proportions in both sets
        random_state=42,      # same split every run, so results are comparable
    )

    X_mirror = X_train.copy()
    X_mirror[:, 0::3] *= -1          # flip every x → mirror-image hand. 
    #Model learns that "L", for example, can have its index either at +1.0 or -1.0, so it can recognize both left and right hands making the same letter. 
    #(Model doesnt know if hand is left or right, #it just sees the shape of the hand and the position of the fingers.)


    X_train = np.concatenate([X_train, X_mirror])
    y_train = np.concatenate([y_train, y_train])

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1) #Random forest: Group of 200 decision trees that each learn rules like 
    #'If the index finger is up and the thumb is out, then it's probably an L'. Each tree sees a different random subset of the training data, so they learn different rules. 
    #When making a prediction, each tree votes on the letter, and the letter with the most votes wins. This makes the model more robust to noise and overfitting.
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy NORMAL:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))
    print("--------------------------------------------------------------------------------")

    y_pred_custom = model.predict(X_norm_custom)
    print("Accuracy CUSTOM:", accuracy_score(y_keep_custom, y_pred_custom))
    print(classification_report(y_keep_custom, y_pred_custom, zero_division=0))
    print("--------------------------------------------------------------------------------")

    #write_report(
        #model,
        #[("NORMAL (HF test split)", y_test, y_pred), ("CUSTOM (data/clean)", y_keep_custom, y_pred_custom)],
        #X_norm, y_keep, src_all, X_norm_custom, y_keep_custom, names_custom,
    #)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/letter_classifier.joblib")
    print("Model saved")