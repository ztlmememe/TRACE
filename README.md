<h1 align="center">TRACE</h1>

<p align="center">
  <strong>Do What You Say: Towards Verifiable Reasoning for Scientific Editing</strong>
</p>

<p align="center">
  Tianle Zhang<sup>1</sup>, Wanlong Fang<sup>1,2</sup>, Jiaqi Zhu<sup>1</sup>, Wen Tao<sup>1</sup>, Ying-Peng Tang<sup>1</sup>, Alvin Chan<sup>1,3,4</sup><br>
  Nanyang Technological University, Singapore
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=Dy3RZfaeEs"><img alt="ICLR 2027 paper on OpenReview" src="https://img.shields.io/badge/ICLR_2027-Paper-2865A6"></a>
  <a href="https://huggingface.co/tianle233/TRACE"><img alt="Checkpoints on Hugging Face" src="https://img.shields.io/badge/Checkpoints-007C78?logo=huggingface"></a>
  <a href="https://huggingface.co/datasets/tianle233/TRACE"><img alt="Datasets on Hugging Face" src="https://img.shields.io/badge/Datasets-B54E20?logo=huggingface"></a>
</p>

<p align="center">
  <a href="figures/trace.png"><img src="figures/trace.png" width="100%" alt="TRACE trains a model to describe an edit before generating its answer. A verifier checks the stated edit against the output and can rank candidate answers by how well they match their stated edits."></a>
</p>

<p align="center">
  <a href="#evaluate-a-released-checkpoint">Evaluate</a> ·
  <a href="#train-tomg">Train</a> ·
  <a href="#task-dependencies">Task setup</a> ·
  <a href="LICENSE">License</a> ·
  <a href="#citation">Citation</a>
</p>

**TRACE** trains a model to say what it will change and what it will preserve before it answers. Separate checks tell us whether the model made the edit it described and whether the result met the user’s goal.

We don’t have permission to redistribute CodonBERT data, so we share the [build script](scripts/tasks/codon_edit/build_dataset.py) and [split indices](https://huggingface.co/datasets/tianle233/TRACE/tree/main/codon/splits) for Codon but no examples or model weights.

## Evaluate a released checkpoint

Use Linux, Python 3.10, Git, GNU patch and curl. Training and generation require CUDA. Run commands from the repository root.

```bash
git clone https://github.com/ztlmememe/TRACE.git
cd TRACE
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python -m unittest discover -s tests

ckpt=tomg/Qwen3-1.7B-tomg-trace-sft
hf download tianle233/TRACE --include "$ckpt/*" --local-dir models
CUDA_VISIBLE_DEVICES=0 python run.py eval tomg --stage sft --task molopt \
  --model "models/$ckpt" --seeds 42 --out runs/tomg-eval
```

[prepare.py](prepare.py) downloads a [fixed dataset revision](https://huggingface.co/datasets/tianle233/TRACE/tree/128d2c305790ff3bf1748a56ad41547c0a47f375) and reads a [fixed RePO revision](https://github.com/tmlr-group/RePO/tree/af29592875d8c834884d53bc601a6eb4c83a631b). It applies [source changes](patches) and stages the training code, scoring utilities and data links in a disposable `.runtime/` directory. Edit [src](src), [scripts](scripts) or the patches and rerun preparation after changing code. With existing snapshots use `python prepare.py --offline --upstream /path/to/RePO --data /path/to/data`.

## Train TOMG

The default backbone is Qwen3-1.7B. SFT uses all six TOMG tasks. Each GRPO run starts from the same SFT checkpoint. Choose a fresh output directory for each run.

```bash
python run.py build tomg
CUDA_VISIBLE_DEVICES=0,1 python run.py train tomg --stage sft --out runs/sft
for task in molopt structure; do
  CUDA_VISIBLE_DEVICES=0 python run.py train tomg --task "$task" --stage grpo \
    --model runs/sft --out "runs/grpo-$task"
  CUDA_VISIBLE_DEVICES=0 python run.py eval tomg --task "$task" --stage grpo \
    --model "runs/grpo-$task" --out "runs/eval-$task"
done
```

The build command checks rendered completions against the supervised targets. TOMG uses the aligned input pairs and edit facts in the Narrative file. The Narrative and Narrative + Ops files share IDs with TRACE and Answer. Training reads the fixed splits directly. The optional `--dry-run` prints the resolved training recipe or evaluation commands.

| Benchmark | Task values | Paper tables | Configuration |
|---|---|---|---|
| TOMG | `molopt`, `structure` | 1, 4–5, 10, 35–38 | [TOMG](configs/tomg) |
| MUMO | `bdp`, `bdq`, `bpq` | 39 | [MUMO](configs/mumo) |
| TDC | `qed`, `drd2`, `logp` | 40 | [TDC](configs/tdc) |
| Codon | omit `--task` | 6 | [Codon](configs/codon) |
| Rhea | omit `--task` | 7 | [Rhea](configs/rhea) |

For MUMO and TDC, pass the same task to build, SFT, GRPO and evaluation. To train Answer-only, use `--arm answer` at each stage and start GRPO from that arm's SFT checkpoint. RePO starts from the base model with `--stage repo`. For the TOMG optimizer experiments use `--stage gspo`, `rloo` or `cispo` in place of GRPO on the 1.7B model.

### Baselines and backbones

```bash
python run.py train tomg --arm answer --stage sft --out runs/answer-sft
python run.py train tomg --arm answer --stage grpo --task molopt \
  --model runs/answer-sft --out runs/answer-rl
```

TOMG RePO on 1.7B, 4B and Gemma uses a separate vLLM server. Reserve a different GPU for it. For example, on 4B run the two commands in separate terminals.

```bash
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model Qwen/Qwen3-4B --host 127.0.0.1 --port 8000
CUDA_VISIBLE_DEVICES=0 python run.py train tomg --scale 4b --task molopt --stage repo --out runs/repo-4b
```

TOMG accepts `--scale 1.7b`, `4b`, `8b`, `llama` and `gemma`. Match the server model to the training recipe and reserve the configured number of training GPUs. For gated base models, accept the upstream terms and authenticate with `hf auth login`. For Gemma, merge the SFT LoRA weights before fitting a new GRPO adapter. Merge the GRPO adapter before evaluation.

```bash
python run.py train tomg --scale gemma --stage sft --out runs/gemma-sft
python scripts/merge_lora.py --adapter_dir runs/gemma-sft --out_dir runs/gemma-merged
python run.py train tomg --scale gemma --stage grpo --task structure \
  --model runs/gemma-merged --out runs/gemma-rl
python scripts/merge_lora.py --adapter_dir runs/gemma-rl --out_dir runs/gemma-final
```

### Task dependencies

- **MUMO** uses ADMET and DRD2 scoring services bound to loopback. In a separate Python 3.10 environment, install `python -m pip install -r requirements-mumo.txt`. From `.runtime/` start `python multiprop_utils/admetModel_api_batch.py` and `python multiprop_utils/drd2Model_api_batch.py` in separate terminals. Use the main environment for training and evaluation. BDP combines BBBP, DRD2 and penalized LogP. BDQ replaces LogP with QED. BPQ combines BBBP, penalized LogP and QED.
- **TDC** uses curated pairs and their fact records for rendering. Run `python run.py oracles tdc` before reward training or evaluation. It downloads two TDC oracle files from Harvard Dataverse and verifies SHA-256. Set `TDC_ORACLE_DIR` to use an existing copy. To reconstruct the pairs from the original tab-separated files, run `python scripts/tasks/tdc_pairmolgen/build_dataset.py --tasks qed --out build/tdc-pairs`. The builder writes into a separate directory so the released splits remain intact.
- **Codon** requires separately obtained [CodonBERT data](https://github.com/Sanofi-Public/CodonBERT) under the [artifact license](https://github.com/Sanofi-Public/CodonBERT/blob/master/ARTIFACT_LICENSE.md). Supply the directory containing `train_samples.csv` and `eval.csv`. The builder checks all three splits against the released indices.
- **Rhea** uses reaction-disjoint partitions. The builder checks each generated training, development and test record against the released data.

```bash
python run.py build mumo --task bdq
python run.py build tdc --task qed
python run.py build codon --raw /path/to/CodonBERT/data
python run.py build rhea
python run.py train rhea --stage sft --out runs/rhea-sft
python run.py train rhea --stage grpo --model runs/rhea-sft --out runs/rhea-rl
python run.py eval rhea --split dev --model runs/rhea-rl --out runs/rhea-dev
```

### Codon checkpoint selection

For Table 6, we used the same 119 validation examples (`--split dev`) for TRACE and Answer-only. For each method, we compared the SFT checkpoint and all saved GRPO checkpoints by mean SR×Sim on this split. TRACE scored highest at GRPO step 261 and Answer-only at step 348. We then evaluated both checkpoints on the same 300 held-out test examples (`--split test`).

## Evaluation and scope

Default generation seeds are 42, 43 and 44. MUMO uses 256 output tokens for Answer, 768 for TRACE and 1,024 for RePO across all seeds. Select the matching arm and stage when evaluating. The molecular evaluators report success rate, similarity and the mean of the per-example products of success and similarity. The [contract checks](scripts/consistency) use the raw generations. For cross-scale contract comparisons use seed 42. Codon and Rhea compute their native checks within their evaluators. Rhea uses success rate for the paper comparison.

The training code prioritizes the full supervised completion over a coexisting answer field, groups reference-dependent scores by input, and passes the source molecule to structural scoring. These corrections and the uniform MUMO limits can change a retraining or reevaluation compared with earlier runs. The release uses TRL 0.27.2 for the RePO interface. Checkpoint availability is listed in the [model file tree](https://huggingface.co/tianle233/TRACE/tree/main). A recipe does not imply that the corresponding weights are available.

## License

The [MIT + NO CLAUDE license](LICENSE) applies to our original code and configurations. This license restricts use by the parties listed in Section 2. [RePO](https://github.com/tmlr-group/RePO), upstream dependencies, datasets and base models retain their respective terms. See the [dataset card](https://huggingface.co/datasets/tianle233/TRACE#sources-and-terms) and [model card](https://huggingface.co/tianle233/TRACE#licenses).

## Citation

```bibtex
@inproceedings{zhang2027trace,
  title={Do What You Say: Towards Verifiable Reasoning for Scientific Editing},
  author={Zhang, Tianle and Fang, Wanlong and Zhu, Jiaqi and Tao, Wen and Tang, Ying-Peng and Chan, Alvin},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=Dy3RZfaeEs}
}
```

<details>
<summary>Author affiliations at Nanyang Technological University</summary>

1. College of Computing and Data Science
2. Artificial Intelligence-X (AI-X) @ NTU, Interdisciplinary Graduate Programme
3. Lee Kong Chian School of Medicine
4. Centre of AI in Medicine (C-AIM)

</details>

## Acknowledgments

TRACE builds on [RePO](https://github.com/tmlr-group/RePO) and uses data from [TOMG-Bench](https://github.com/phenixace/TOMG-Bench), [MuMOInstruct](https://huggingface.co/datasets/NingLab/MuMOInstruct), [TDC](https://tdcommons.ai/generation_tasks/pairmolgen/), [CodonBERT](https://github.com/Sanofi-Public/CodonBERT), and [Rhea](https://www.rhea-db.org/). We thank the teams behind these projects for sharing their code and data.

Thanks to Codex and GPT-6.3 Astra for helping me prepare the code and data for this release. Across several conversations, I cross-checked both against the original codebase, the paper, and data from earlier experiments. If you spot a mistake, please [open an issue](https://github.com/ztlmememe/TRACE/issues). I’ll do my best to fix it.
