# Operational runbook

This runbook covers the routine and emergency operations of the scoring service: releasing a bundle, rolling back to the previous production bundle, rotating the signing key and responding to incidents. It assumes the local registry under `artifacts/registry` and a service started from the repository root. Each step is a shell command; `tests/test_runbook.py` runs every fenced block of this file in order on synthetic data, so a command that changes or disappears from the CLI breaks the test suite before it breaks the runbook.

## Conventions

| Variable | Meaning |
|---|---|
| `CREDIT_RISK_REGISTRY` | registry root; the API serves its production bundle |
| `CREDIT_RISK_SIGNING_KEY` | HMAC key that signs and verifies bundle manifests, at least 32 bytes |
| `CREDIT_RISK_REQUIRE_SIGNED` | `1` makes loading fail when no key is set, so the service never falls back to unsigned bundles |
| `CREDIT_RISK_SHADOW_STAGE` | registry stage of a challenger scored in shadow, usually `staging` |

The API reads the registry once, at start-up. Every change of the production bundle or of the key therefore takes effect only after the service is restarted, and `/version` is the check that the restart picked up the intended bundle. In the commands below, starting the service stands for a restart of the deployment (for example `docker compose restart api`).

In production the key comes from a secret store, never from a file in the repository or from shell history. `credit-risk generate-key` prints a random 256-bit key for the store.

## 1. Deployment

A release trains a bundle, verifies it, registers it in staging, scores it in shadow beside the current production bundle and promotes it once the comparison is accepted.

First release, with a key and signed bundles from the start:

```bash
export CREDIT_RISK_SIGNING_KEY=$(credit-risk generate-key)
export CREDIT_RISK_REQUIRE_SIGNED=1
export CREDIT_RISK_REGISTRY=artifacts/registry
credit-risk synthesize data/train_v1.csv --n 600 --seed 0
credit-risk train --data data/train_v1.csv --output-dir artifacts/v1
credit-risk verify-bundle artifacts/v1/model.joblib --data data/train_v1.csv
ID_V1=$(credit-risk registry register artifacts/v1/model.joblib --reason "initial model")
credit-risk registry promote $ID_V1 --reason "validation report approved"
uvicorn credit_risk.serving.api:create_app --factory --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/version
```

`verify-bundle` checks the file against its manifest and the signature before anything is unpickled, prints the lineage record (training data hash, configuration hash and source commit) and, with `--data`, confirms that the bundle was trained on that file. On the real data, `credit-risk checklist` and `credit-risk report` on the training output are the evidence for the approval named in the promotion reason.

A refit enters staging and runs in shadow before promotion:

```bash
credit-risk synthesize data/train_v2.csv --n 600 --seed 1
credit-risk train --data data/train_v2.csv --output-dir artifacts/v2
credit-risk verify-bundle artifacts/v2/model.joblib --data data/train_v2.csv
ID_V2=$(credit-risk registry register artifacts/v2/model.joblib --reason "quarterly refit")
export CREDIT_RISK_SHADOW_STAGE=staging
uvicorn credit_risk.serving.api:create_app --factory --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/version
```

The shadow log is summarized with `credit-risk shadow-report artifacts/shadow.jsonl`; once outcomes for the swap set exist, `credit-risk challenge` decides. Promotion archives the previous production bundle, which is what makes the rollback below possible. The shadow stage is cleared with it, since the service refuses to start when the configured stage is empty:

```bash
credit-risk registry promote $ID_V2 --reason "challenger accepted"
unset CREDIT_RISK_SHADOW_STAGE
uvicorn credit_risk.serving.api:create_app --factory --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/version
credit-risk registry list
```

## 2. Rollback

Roll back when the production bundle is the likely cause of a red monitoring alert, an unexpected change in the approval rate, or errors that started with the release. A rollback restores the bundle that was in production before the current one: it moves from archived to staging and is promoted, which archives the current bundle. Both steps are recorded with the reason, so the history shows the rollback as an ordinary pair of transitions.

```bash
credit-risk registry history
credit-risk registry rollback --reason "red default rate alert after release"
uvicorn credit_risk.serving.api:create_app --factory --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/version
credit-risk registry list
```

The id returned by `rollback` must equal `bundle_id` at `/version` after the restart. A second rollback returns to the bundle just archived, so two rollbacks in a row undo each other. To bring back a specific archived bundle, for example the one just rolled back once the cause has been cleared, restore it by id and promote it:

```bash
credit-risk registry restore $ID_V2 --reason "fix confirmed in review"
credit-risk registry promote $ID_V2 --reason "fix confirmed in review"
```

## 3. Key rotation

Rotate the key on a schedule and at once when the key may have been exposed. The procedure verifies every bundle under the old key before re-signing, so a bundle changed on disk is found and never receives a valid signature under the new key.

```bash
credit-risk registry verify
export CREDIT_RISK_SIGNING_KEY=$(credit-risk generate-key)
credit-risk registry resign
credit-risk registry verify
uvicorn credit_risk.serving.api:create_app --factory --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/version
```

`resign` checks each file against the hash in the index before signing and appends one history entry per bundle with the new key id. Bundles outside the registry, such as a training output kept for audit, are re-signed one by one with `credit-risk sign-bundle <path>`. The service must be restarted with the new key in the same change: an instance still holding the old key refuses the re-signed manifests at its next start, which is the intended failure mode. After an exposure, the old key is revoked in the secret store only once `registry verify` passes under the new key.

## 4. Incident response

Every incident starts with the same three facts: which bundle is serving, whether the files are intact, and what the monitoring says.

```bash
curl -s http://localhost:8000/version
credit-risk registry verify
credit-risk verify-bundle artifacts/registry/bundles/$ID_V1/model.joblib
credit-risk synthesize data/current.csv --n 600 --seed 2
credit-risk monitor artifacts/v1/holdout.csv data/current.csv --registry artifacts/registry --output-dir artifacts/monitoring --fail-on none
```

The response depends on the finding.

| Finding | Action |
|---|---|
| `registry verify` reports a failed bundle | Stop the service, preserve the registry directory for investigation, rotate the key, restore the bundle from the training output and register it again |
| Signature refused at start-up | Check that the service has the current key; never disable `CREDIT_RISK_REQUIRE_SIGNED` to get the service up |
| Red drift or calibration alert after a release | Roll back (section 2), then investigate the refit with the monitoring report |
| Red alert with no recent release | Keep the bundle, raise it with the model owner; the population or the outcome process has changed and a rollback would not help |
| Error responses or latency | Check the request logs by request id; `credit-risk benchmark --url` measures the running service |
| Wrong or unsafe LLM output | The LLM features are advisory and never change a decision; switch `LLM_PROVIDER` to `mock` and rerun the guardrail evaluation |

After the incident, the record should name the bundle ids involved, the registry history entries that the response added, the monitoring report and the time from detection to the restart that resolved it.
