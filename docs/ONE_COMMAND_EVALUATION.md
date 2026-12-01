# One-command external evaluation

The external rolling evaluation is run by the GitHub Actions workflow:

[FreshRetailNet-LT External Temporal and Inventory Validation](../.github/workflows/freshretailnet-lt-validation.yml)

It verifies and stages the pinned public dataset in R2, runs five chronological 14-day test folds, computes paired 500-replicate store-product cluster-bootstrap intervals and runs the 70-day inventory scenarios.

## Prerequisites

1. Install Python 3.11 or later.
2. Install and authenticate the [GitHub CLI](https://cli.github.com/) with gh auth login.
3. Confirm that your GitHub account can dispatch Actions in this repository.
4. Confirm these repository Actions secrets are configured: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY and R2_BUCKET.

The data and cloud credentials are handled by GitHub Actions. Do not put R2 credentials in the command, script, source code or local shell history.

## Run

From the repository root, execute:

```bash
python scripts/run_external_validation.py
```

The launcher dispatches the workflow on main, finds the newly created run, waits for completion and returns a non-zero exit code if the workflow fails. To validate another branch:

```bash
python scripts/run_external_validation.py --branch my-branch
```

## Check results

The script prints the run URL. You can also open the [GitHub Actions workflow page](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/freshretailnet-lt-validation.yml).

After a successful run, review:

- The R2 ingestion manifest at external/freshretailnet-lt/v1.0/ingestion_manifest.json.
- The external rolling backtest artifacts under freshretailnet-lt-segment-backtest-artifacts.
- The paired cluster-bootstrap report.
- The inventory simulation report.
- [The model decision report](EXECUTIVE_DECISION_REPORT.md).

A successful workflow means the scripted data, evaluation and publication steps completed. It does not mean the challenger passed the promotion gate. The current evidence says **do not promote**.
