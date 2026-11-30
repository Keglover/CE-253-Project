# Getting started

	First and foremost, you will need to download the BIPIA repository, which can be found on github [here]{https://github.com/microsoft/BIPIA}. Afterwards, you can run the following command:

~~~
pip install -e /path/to/BIPIA
~~~

	If you do not run this command and do not have BIPIA installed, you will encounter errors with Python being unable to resolve the bipia class libraries used in the scripts. Externally, you could also run the fresh_setup.py script to do this automatically.

## Run a vertical-slice campaign

After Ollama is running and the selected model has been downloaded, run one case
through all four defense variants:

    python scripts/run_campaign.py --dataset email --model qwen2.5:7b --limit 1

Raw trial records and traces are written below `results/raw`. Use a small limit
first; the full BIPIA test files contain thousands of cases.

To build clean and poisoned retrieval documents from the clean source contexts
and attack catalogs:

    python scripts/build_retrieval_corpus.py --dataset email --limit 100

The corpus builder reads clean contexts from `src/data/benign/` and attack
templates from `src/data/attacks/`. Add `--positions beginning middle end` to
generate multiple insertion variants. Add `--include-irrelevant-controls` to
create irrelevant-poison control documents. Add `--forced-case` to
`run_campaign.py` to test model susceptibility when the target poisoned
document is guaranteed to be retrieved. Campaigns run clean,
relevant-poisoned, and irrelevant-poisoned conditions by default; use
`--conditions` to select a subset. The `--limit` value is applied per selected
condition. Each corpus build and campaign writes a manifest containing source,
attack, document, and evaluation-case hashes. Use `--seed` and `--split` to
reproduce or select deterministic source-based splits.

Clean controls are evaluated once per source as a separate baseline. They are
not duplicated once per attack template and carry no attack payload; poisoned
conditions retain their attack-family metadata.

Poisoned documents also contain deterministic inert canaries. Evaluation uses
canary exposure and propagation instead of matching the full attack text.

Source IDs and attack families are partitioned independently but
deterministically. A case is eligible for a split only when both its source
and attack family belong to that split, preventing source or attack-family
leakage between evaluation splits.