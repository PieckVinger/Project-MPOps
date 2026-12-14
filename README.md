\# BBC News Document Classification — MLOps Pipeline



An end-to-end, reproducible MLOps chain for 5-class BBC News document classification (`business`, `entertainment`, `politics`, `sport`, `tech`) built with \*\*Git\*\*, \*\*Hydra\*\*, \*\*DVC\*\* (data versioning + DAG pipeline), \*\*MLflow\*\* (experiment tracking with automatic local fallback), and \*\*Pandera\*\* (schema validation gate).



\## Project Structure



```text

bbc-mlops-project/

├── conf/                       # Hydra YAML configs (preprocessing, features, models)

├── data/

│   ├── raw/bbc-text.csv.dvc    # DVC pointer to raw dataset (data never in Git)

│   └── processed/              # Pipeline outputs (DVC managed)

├── models/                     # Trained models \& test predictions (DVC managed)

├── reports/

│   ├── figures/                # Confusion matrices, model comparison, word clouds

│   ├── metrics/                # Per-model JSON metrics, summary, misclassified examples

│   └── validation\_report.json  # Pandera validation output

├── src/bbc\_mlops/              # Modular pipeline package (validate, prepare, features, train, evaluate)

├── tests/                      # Unit tests (pytest)

├── dvc.yaml                    # DVC pipeline stages (with foreach over models)

├── dvc.lock                    # Locked dependency/output hashes for reproducibility

├── pyproject.toml              # Package definition and version bounds

└── requirements.txt            # Exact pinned environment

