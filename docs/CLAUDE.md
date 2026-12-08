# CLAUDE.md — Agent Instructions for Student Performance Prediction

This file guides how you (the AI coding agent) should work in this repository. Read it before making any changes.

## 1. Project Context

- **Project:** Student Performance Prediction — predicts a student's final score / risk level from tabular student data.
- **Stack:** Python 3.10+, Flask, scikit-learn, pandas/numpy, Jinja2 templates, vanilla CSS/JS, Bootstrap 5 (CDN), Chart.js (CDN).
- **Phase:** Documentation complete. Implementation may begin only after explicit user approval of all docs/ files.

## 2. Repository Layout (do not change without discussion)

```
<root>/
├── docs/                          # All project documentation (this file lives here)
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── SCHEMA.md
│   ├── CLAUDE.md
│   └── TASKS.md
├── README.md                      # Kept in root; may link to docs/
├── requirements.txt
├── app.py                         # Flask web application
├── train_model.py                 # Training pipeline
├── generate_data.py               # Synthetic data generator
│
├── data/                          # CSV datasets
│   └── student_data.csv
│
├── model/                         # Trained model artifacts
│   └── model.joblib               # Serialized model bundle (no separate .pkl/.json files)
│
├── static/                        # Static assets
│   └── css/
│       └── style.css
│
└── templates/                     # Jinja2 HTML templates
    ├── base.html
    ├── index.html
    ├── result.html
    ├── batch.html
    └── dashboard.html
```

All documentation cross-references use `docs/` paths (e.g., `docs/SCHEMA.md`, `docs/TASKS.md`).

## 3. Work Rules

### a. No code until docs are approved
Do not write, modify, or delete any Python, HTML, CSS, or ML code until the user explicitly approves all files in `docs/`. Documentation-only work is permitted.

### b. Follow existing conventions
When implementation begins, match the existing style in `app.py`, `train_model.py`, and `generate_data.py` (imports, function naming, file structure). Keep the single-table flat CSV design from `docs/SCHEMA.md`.

### c. Never skip documentation updates
When any code change is made (`app.py`, `train_model.py`, `generate_data.py`, routes, templates, CSS, schema, feature list, risk thresholds), you MUST update the corresponding `docs/` file(s) before or immediately after the code change:
- New/modified route → update `docs/ARCHITECTURE.md` (Routes section)
- New/modified feature or column → update `docs/SCHEMA.md`
- New/modified behavior or requirement → update `docs/PRD.md`
- New/changed task status → update `docs/TASKS.md`
- New coding rule or convention → update `docs/CLAUDE.md`

Failure to keep documentation in sync with code is a violation of this file's rules.

### d. Data privacy
Student data is sensitive. Never:
- Log raw student records to the console or external services
- Commit real student data to version control
- Send student data to external APIs
All data and model artifacts stay under `data/` and `model/` on the local filesystem.

### e. Model artifacts
Trained pipelines go under `model/model.joblib` only. Do not create separate `model.pkl`, `metrics.json`, or `features.json` files unless `docs/ARCHITECTURE.md` and `docs/SCHEMA.md` are updated first. Do not hardcode absolute paths; use relative paths from the project root.

### f. Testing & validation
- Split data into train/validation/test before training
- Report R², RMSE (regression) and accuracy (classification) from held-out test set
- Do not claim production readiness without held-out evaluation
- Validate required columns and row caps for batch uploads
- Validate numeric input ranges for single predictions

### g. UI conventions
- Flask + Jinja2 templates in `templates/`
- Styles in `static/css/style.css`
- No frontend build step, no frameworks (React, Vue, etc.)
- Bootstrap 5 and Chart.js loaded via CDN

## 4. How to Proceed

1. Wait for the user to approve all files in `docs/`.
2. On approval, review `docs/TASKS.md` and begin implementing tasks in order.
3. Commit/document each completed task in `docs/TASKS.md` before moving to the next.
4. After every code change, verify that all affected `docs/` files are updated.

## 5. Escalation

If a user request contradicts `docs/PRD.md`, `docs/ARCHITECTURE.md`, or `docs/SCHEMA.md`, flag it and ask for clarification before implementing. Update the contradicted document(s) as part of the resolution.
