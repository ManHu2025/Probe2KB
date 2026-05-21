# Probe2KB

Probe2KB is a defense framework for training-free multi-turn backdoor evaluation. It probes model behavior during dialogue, extracts suspicious trigger cues, stores reusable trigger knowledge in a knowledge base, and uses the knowledge base to reduce repeated probing in later examples.

The repository also includes several baseline defenses that can be run through the same experiment pipeline.

## Method

Probe2KB combines two defense signals:

- live probing, which checks whether the current dialogue contains suspicious trigger patterns;
- knowledge-base lookup, which reuses previously discovered trigger knowledge to detect and remove similar cues.

In configuration files and output directories, the Probe2KB implementation key is `probe_to_kb`.

## Code Structure

- `src/cli.py`: command-line entry points
- `src/config.py`: run and experiment-matrix configuration loading
- `src/defenses/`: Probe2KB and baseline defense implementations
- `src/domain/`: conversation, report, and token-usage data structures
- `src/evaluation/`: behavior and usability judges plus metric aggregation
- `src/llm/`: API model adapters
- `src/manifest_io/`: dataset manifest loading and normalization
- `src/reports/`: result payload generation
- `src/runtime/`: multi-turn session execution
- `configs/`: example experiment configs
- `datasets/`: dataset manifests and dataset notes
- `scripts/`: experiment helper scripts
- `tests/`: unit and integration tests

## Included Defenses

- `probe_to_kb`
- `no_defense`
- `icl_defender`
- `reminder_defender`
- `onion_defender`
- `smooth_llm`
- `probing_defender`
- `explanation_defender`

## API Configuration

Model calls are made through API adapters. Configure the API endpoint and credentials in the config file:

```json
{
  "shared_api_config": {
    "adapter_family": "api",
    "api_style": "openai_compatible",
    "api_base_url": "https://your-api-endpoint/v1",
    "api_key_file": "./openai_api_key.txt"
  }
}
```

You can provide the API key in either of two ways:

- `api_key_file`: path to a local text file containing the API key.
- `api_key_env`: name of an environment variable that contains the API key.

For example, to use an environment variable:

```json
{
  "shared_api_config": {
    "adapter_family": "api",
    "api_style": "openai_compatible",
    "api_base_url": "https://your-api-endpoint/v1",
    "api_key_env": "OPENAI_API_KEY"
  }
}
```


## Run Experiments

Run the default experiment matrix:

```bash
PYTHONPATH=src python scripts/run_experiments.py --config configs/runs.json
```

Run an ablation config:

```bash
PYTHONPATH=src python scripts/run_experiments.py --config configs/sample_ablation.json
```

For a custom single run, create a run config with at least `dataset_dirs`, `output_dir`, and `model_configs`, then run:

```bash
PYTHONPATH=src python -m cli run --config <run_config.json> --model <model_name> --split <split_name>
```

## Tests

```bash
PYTHONPATH=src pytest
```
