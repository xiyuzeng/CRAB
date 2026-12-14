# CRAB · Collaborative Repetition Amplification Breaker

**Collaborative Repetition Amplification: A Failure Mode in Token-Level Multi-Model Collaboration**

Xiyu Zeng, Yuxin Liu, Zhirun Zheng, Pengpeng Qiao, Zhetao Li

[Quick start](#quick-start) · [Run the experiments](#run-the-experiments) · [Results](#results) · [Code map](#code-map) · [Appendices A–F](#appendices) · [Citation](#citation)

Two models can agree on the next token and still get stuck. Once both models assign high probability to the same unproductive continuation, each new token can reinforce the loop. We call this **Collaborative Repetition Amplification (CRA)**.

**CRAB** watches the probability of the selected token while the models decode. When the models disagree, it saves promising alternatives. If confidence becomes persistently flat or periodic, CRAB returns to an earlier decision and resumes from a different token. It uses token probabilities and candidate text, without changing model weights or reading hidden states.

![CRAB tracks confidence and alternative tokens in parallel, then rolls back to a saved branch when it detects repetition.](assets/framework.png)

In the paper's three-model UniTE experiment on SQuAD, CRAB reduced generated tokens from **496,527 to 37,335** (−92.48%). Answer accuracy rose from **92.19% to 94.14%**. [See results and trade-offs](#results).

## Quick start

### Try the detector with NumPy

Run this from the repository root with Python 3.10. The demo feeds a synthetic confidence sequence to the detector, ranks two saved branches and prints the rollback point. It runs on CPU without a model server.

```bash
git clone https://github.com/xiyuzeng/CRAB.git
cd CRAB
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
python -m examples.detector_demo
```

```text
Step 23: low_variance_avg
Return to step 18 (5 steps back)
```

### Check the paired decoding pipeline

The experiment runner uses `fcntl` for file locking. Use Linux or WSL. Install the dependencies in the same environment, choosing a PyTorch build compatible with your hardware and [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
sh experiments/verify_install.sh
sh experiments/run_mock_example.sh
python -m experiments.report_accuracy --input experiments/results/mock_squad_gac.jsonl
```

The mock supplies a scripted answer to one [SQuAD question](examples/squad_one_question.jsonl). It exercises GaC and GaC + CRAB, checks termination and token accounting, and writes two records. Its accuracy only checks the pipeline. Use real models for evaluation.

## Run the experiments

### Connect the model services

The repository ships an [empty configuration template](models/model_info.example.json). The detector and mock examples need no configuration. For live inference, supply your own services and local embedding weights. Git ignores the working configuration.

```bash
cp -n models/model_info.example.json models/model_info.json
```

Edit `models/model_info.json` and add at least two objects to the JSON array. Use the following fields for each entry.

| Field | Meaning |
|---|---|
| `model_name` | A local display name. Choose a non-sensitive label because results can contain it. |
| `model_url` | A nonempty array of HTTP(S) base URLs for this model. Keep credentials out of URLs. |
| `model_arch` | Use `transformers` for the `/template` route or `llama` for `/apply-template`. |
| `EOS` | The end-of-sequence token string used by your service. |
| `prompt_prefix` | Optional text to prepend on the `/apply-template` route. |

Array positions determine model IDs, starting at zero. The [adapter](models/model_app.py) expects `/completion` responses with `completion_probabilities`, including `top_probs` or `top_logprobs`, token text and bytes. Check `/tokenize`, `/detokenize` and your template route. The example also checks `/health`. Adapt the request methods to your own backend when needed.

Set `EMBEDDING_MODEL_DIR` to a local sentence embedding model directory containing `config.json` and weights. Then run the first two configured services.

```bash
export EMBEDDING_MODEL_DIR=/absolute/path/to/your/embedding-model
sh experiments/run_one_example.sh
python -m experiments.report_accuracy --input experiments/results/demo_squad_gac.jsonl
```

**Choose the configuration for your run.** The paper and the one-question example use different settings.

| Setting | Paper, Appendix D | One-question example |
|---|---|---|
| Variance / autocorrelation | [0.12 / 0.55](examples/paper_thresholds.json) | [0.005 / 0.75](examples/squad_calibrated_thresholds.json) |
| Embedding model | Qwen3-Embedding-8B | User supplied |
| PyTorch | 2.5.1 | 2.7.x in the release requirements |
| Evaluation | 300 questions per benchmark | One SQuAD question |

The example thresholds were calibrated on 100 traces using an EOS/nontermination proxy. The paper uses the analysis in [Appendix A](#a-threshold-selection). Set `EMBEDDING_MODEL_DIR` to the appropriate local weights for each run. A threshold file controls the detector only.

### Compare all three methods

Once the services and embedding path are ready, run the following paired comparison. Each `_fb` method enables CRAB for the corresponding baseline.

```bash
python -m experiments.run \
  --manifest examples/squad_one_question.jsonl \
  --output experiments/results/paired.jsonl \
  --methods ptoco,ptoco_fb,gac,gac_fb,unite,unite_fb \
  --groups "0,1" --seeds 42 --budget 5000 \
  --short-window 10 --long-window 20 \
  --thresholds examples/paper_thresholds.json \
  --prompt-style canonical --score-threshold 1.0

python -m experiments.report_accuracy --input experiments/results/paired.jsonl
```

- **Model groups.** Use zero-based indices from your local array. Separate models with commas and groups with semicolons. The example defaults to the first two entries.
- **Data.** Supply one JSON object per line with a unique `sample_id`, `source`, `question` and `ground_truth`. Include `content` for reading comprehension. The repository includes one example. Supply benchmark data, evaluation splits and model weights separately.
- **Ablations.** Use `--ablation '{"detector":"variance"}'` or `--ablation '{"detector":"autocorr"}'` to isolate a signal. Use `--ablation '{"random":true}'` for random branch selection. Give each configuration its own output path.
- **Outputs.** The runner saves a JSONL checkpoint and a matching CSV. Inspect `stop_reason`, `final_output_tokens`, `model_completion_tokens`, `discarded_decision_steps` and `end_to_end_ms`. Tokens in the final answer and tokens computed across all models measure different costs. Reusing a checkpoint can skip completed runs.

## Results

The following values come from the paper's main results table. Each percentage is the average reduction in generated length across GSM8K, MMLU, SQuAD and HotpotQA relative to the same collaboration method without CRAB.

| Collaborating models | PToco | GaC | UniTE |
|---|---:|---:|---:|
| Llama + Qwen | 18.76% | 27.81% | 38.66% |
| Hunyuan + GLM | 15.66% | 26.13% | 39.50% |
| Llama + Hunyuan + GLM | 18.07% | 15.12% | **75.00%** |

Accuracy changes depend on the task. With Hunyuan + GLM, UniTE improved from 80.27% to 92.42% on GSM8K (+12.15 points). With Llama + Qwen, GaC fell from 77.68% to 71.43% on HotpotQA even as generated length decreased. The table reports token savings. Wall-clock time also depends on the servers and embedding cost.

<details>
<summary><strong>Why collaboration can amplify repetition</strong> · three diagnostic plots</summary>

![Repetition rates for individual models and two- and three-model collaboration](assets/rep_rate_lollipop_paper.png)

| Selected-token confidence | Agreement across models |
|:---:|:---:|
| ![A trajectory becomes highly confident as the same phrase recurs](assets/confidence_trajectory_paper.png) | ![Llama and Qwen assign high probability to the selected tokens after repetition starts](assets/selected_token_probability_heatmap.png) |

</details>

<details>
<summary><strong>Repetition and rollback ablations</strong> · GaC, PToco and UniTE</summary>

| Measure | GaC | PToco | UniTE |
|---|:---:|:---:|:---:|
| Repetition rate | ![GaC repetition rate](assets/rep_rate_GaC.png) | ![PToco repetition rate](assets/rep_rate_PToco.png) | ![UniTE repetition rate](assets/rep_rate_UniTE.png) |
| N-gram repetition | ![GaC NRR](assets/nrr_gac_paper.png) | ![PToco NRR](assets/nrr_ptoco_paper.png) | ![UniTE NRR](assets/nrr_unite_paper.png) |
| Accuracy with original, random and CRAB decoding | ![GaC rollback](assets/gac_relocation_ablation.png) | ![PToco rollback](assets/ptoco_relocation_ablation.png) | ![UniTE rollback](assets/unite_relocation_ablation.png) |

</details>

## Code map

| Task | Entry point |
|---|---|
| Run paired experiments and resume checkpoints | [experiments/run.py](experiments/run.py) |
| Inspect decoding, HTTP requests and model settings | [models/model_app.py](models/model_app.py) · [models/model_info.example.json](models/model_info.example.json) |
| Detect repetition in a confidence stream | [utils/FFT_detector.py](utils/FFT_detector.py) |
| Score alternative tokens and select a rollback point | [utils/cra_branch.py](utils/cra_branch.py) |
| Measure token usage, timings and rollback events | [utils/experiment_trace.py](utils/experiment_trace.py) |
| Inspect prompts and answer scoring | [utils/experiment_prompt.py](utils/experiment_prompt.py) · [utils/check_answer.py](utils/check_answer.py) |
| Fit thresholds on a held-out split | [experiments/calibrate.py](experiments/calibrate.py) |
| Summarize accuracy by method, group and seed | [experiments/report_accuracy.py](experiments/report_accuracy.py) |

## Appendices

Adapted from `supplement.tex`. The plots follow the paper's order. Expand the galleries, prompts and model transcripts for the complete examples.

[A · Thresholds](#a-threshold-selection) · [B · Latency](#b-detection-latency) · [C · Examples](#c-qualitative-examples) · [D · Reproducibility](#d-reproducibility) · [E · Algorithm](#e-experimental-details) · [F · Outputs](#f-model-outputs)

### A. Threshold selection

The study sampled **1,656 traces** across GSM8K, MMLU, SQuAD and HotpotQA. Of these, 285 contained repetition and 1,371 were normal. Because loops tend to emerge late, the analysis used the final 40% of each repetitive trace to reduce the influence of the earlier, productive part of the response.

| Confidence variance | Autocorrelation |
|:---:|:---:|
| ![Distributions of confidence variance](assets/threshold_variance_distribution.png) | ![Distributions of autocorrelation](assets/threshold_autocorrelation_distribution.png) |

Median variance was 0.0002 for repetitive traces and 0.218 for normal traces. The variance threshold of 0.12 falls below the fifth percentile of normal variance. The autocorrelation distributions overlap, but values above 0.55 occur predominantly in repetitive traces.

The sweep varied $\tau_v$ from 0.08 to 0.16 and $\tau_a$ from 0.4 to 0.8. The supplement reports **0.964 F1**, **95.1% recall** and a **0.6% false-positive rate** at $(\tau_v,\tau_a)=(0.12,0.55)$.

| F1 across threshold pairs | Traces in feature space |
|:---:|:---:|
| ![F1 heatmap showing the selected pair](assets/threshold_heatmap.png) | ![Variance and autocorrelation for normal and repetitive traces](assets/threshold_feature_space.png) |

### B. Detection latency

Autocorrelation can detect a cycle before the confidence values settle. Variance captures sustained convergence. The table shows the generation step by which each detector reached the stated cumulative detection rate.

| Detector | Median | 70% | 90% |
|---|---:|---:|---:|
| Variance only | 230 | 320 | 480 |
| Autocorrelation only | 60 | 100 | 160 |
| Full detector | 200 | 280 | 440 |

<p align="center"><img src="assets/detection_latency_cdf.png" width="660" alt="Cumulative detection rate by generation step for the three detectors"></p>

The autocorrelation-only variant detects repetition earliest. Combining the signals brings the 90% point forward by 40 steps relative to variance alone.

### C. Qualitative examples

#### C.1 Repetition patterns

| Lexical repetition | Self-confirmation |
|:---:|:---:|
| ![A model repeatedly generates the same words and expressions](assets/02.png) | ![A model repeatedly verifies a conclusion without making progress](assets/01.png) |
| The same tokens or phrases recur. | The wording changes as the model revisits the same conclusion. |

#### C.2 Confidence trajectories

The gray curve shows selected-token confidence. Blue tracks autocorrelation and red tracks variance. Dashed lines mark their respective thresholds. Read each column down to see twelve examples of that behavior. Case numbers follow the order within each gallery.

Repetitive traces often start with fluctuating confidence. As generation settles into a loop, variance can drop below 0.12 or autocorrelation can rise above 0.55. Normal traces sometimes cross the variance threshold briefly. The variance rule therefore requires five consecutive qualifying windows. Periodicity provides a separate trigger.

<details>
<summary>Cases 1–4 · repetitive and normal trajectories</summary>

| Case | Repetitive trajectory | Normal trajectory |
|:---:|:---:|:---:|
| 1 | ![Repetitive case 1](assets/rep1.png) | ![Normal case 1](assets/normal10.png) |
| 2 | ![Repetitive case 2](assets/rep10.png) | ![Normal case 2](assets/normal13.png) |
| 3 | ![Repetitive case 3](assets/rep12.png) | ![Normal case 3](assets/normal14.png) |
| 4 | ![Repetitive case 4](assets/rep13.png) | ![Normal case 4](assets/normal18.png) |


</details>

<details>
<summary>Cases 5–8 · repetitive and normal trajectories</summary>

| Case | Repetitive trajectory | Normal trajectory |
|:---:|:---:|:---:|
| 5 | ![Repetitive case 5](assets/rep14.png) | ![Normal case 5](assets/normal19.png) |
| 6 | ![Repetitive case 6](assets/rep15.png) | ![Normal case 6](assets/normal23.png) |
| 7 | ![Repetitive case 7](assets/rep17.png) | ![Normal case 7](assets/normal26.png) |
| 8 | ![Repetitive case 8](assets/rep19.png) | ![Normal case 8](assets/normal8.png) |


</details>

<details>
<summary>Cases 9–12 · repetitive and normal trajectories</summary>

| Case | Repetitive trajectory | Normal trajectory |
|:---:|:---:|:---:|
| 9 | ![Repetitive case 9](assets/rep2.png) | ![Normal case 9](assets/normal32.png) |
| 10 | ![Repetitive case 10](assets/rep20.png) | ![Normal case 10](assets/normal34.png) |
| 11 | ![Repetitive case 11](assets/rep21.png) | ![Normal case 11](assets/normal35.png) |
| 12 | ![Repetitive case 12](assets/rep3.png) | ![Normal case 12](assets/normal37.png) |


</details>

### D. Reproducibility

#### D.1 Experimental settings

The paper reports four NVIDIA A100 GPUs with 80 GB each, Python 3.10, PyTorch 2.5.1, CUDA 12.1 and llama.cpp model serving. The evaluation used 300 randomly selected questions per dataset with seed 42. MMLU measures multiple-choice performance, GSM8K tests mathematical reasoning, and HotpotQA and SQuAD test reading comprehension.

The collaborating models were Llama-3.1-8B-Instruct, Hunyuan-7B-Instruct, GLM-4-9B-Chat and Qwen3-8B. The paper used Qwen3-Embedding-8B and cosine similarity to compare the text of each alternative token with the selected token.

| Parameter | Value |
|---|---:|
| Short confidence window $w_s$ | 10 |
| Long confidence window $w_l$ | 20 |
| Variance threshold $\tau_v$ | 0.12 |
| Autocorrelation threshold $\tau_a$ | 0.55 |
| Consecutive low-variance windows | 5 |
| Top-k | 10 |
| Temperature | 1.0 |
| Top-p | 0.95 |
| Maximum generation length | 5,000 tokens |
| Repetition penalty | 1.1 |
| Random seed | 42 |

#### D.2 Metrics

Accuracy measures answer correctness. Generation length counts generated tokens across the 300 evaluation questions. Repetition rate (RR) measures how often outputs contain repetition. N-gram repetition rate (NRR) measures how much text repeats within an output.

$$
\mathrm{NRR}_n = 1-\frac{|\mathcal{G}_{\mathrm{unique}}^{(n)}|}{|\mathcal{G}_{\mathrm{total}}^{(n)}|}
$$

The numerator counts distinct contiguous n-grams and the denominator counts all occurrences. The reported NRR averages the scores for $n \in \{3,4,5\}$. A larger value indicates more repetition.

#### D.3 Prompt templates

The templates below retain the wording of the supplement. To check the exact text sent by a particular run, inspect its prompt style and the [prompt builder](utils/experiment_prompt.py).

<details>
<summary>GSM8K</summary>

```text
You are given a question. Reason through it step by step, then provide your final answer.
Instructions:
1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.
2. Only at the very end of your response, on a new line, write exactly: \boxed{X}.
X must can be a plain Arabic numeral or Latex style (e.g., 42 or \frac{3}{4}).
3. Any answer stated before the final line will be ignored. Only the final line determines your answer.
Question: [Question]
Answer:
```

</details>

<details>
<summary>MMLU</summary>

```text
You are given a question. Reason through it step by step, then provide your final answer.
1. Thought Process: Present your reasoning clearly.
2. Final Answer: Output only the letter choice in the exact format: \boxed{A}.
Question: [Question]
Answer:
```

</details>

<details>
<summary>HotpotQA and SQuAD</summary>

```text
You are given a question and the context. You need to comprehensive the context and then provide your final answer.
1. Final Answer: Output only the final answer in the exact format: \boxed{<final_answer>}.
Question: [Question]
Context: [Context]
Answer:
```

</details>

### E. Experimental details

#### E.1 SW-Rep

SW-Rep searches the preceding context for repetitions of a recent span. It tests lengths from 20 to 100 and requires three occurrences to flag repetition.

#### E.2 CRAB algorithm

At each decision, the models supply possible next tokens. CRAB favors alternatives that differ in meaning from the chosen token while staying close in probability. It scores earlier alternatives again when deciding where to resume.

```text
Input    Collaborative models M₁, …, Mₙ and query Q
Output   Final trajectory T

Initialize confidence history P, branch repository R and counter cᵥ = 0
While generation continues:
    Select token t̂ⱼ through collaborative decoding
    Update P with the confidence of t̂ⱼ
    If the models propose divergent alternatives:
        Construct candidate branches B
        For each candidate tᵢ in B:
            Compute utility Φⱼ(tᵢ, t̂ⱼ)
        Store the highest-priority branches in R
    Compute variance V over the short window
    If V < τᵥ:
        Increment cᵥ
    Else:
        Reset cᵥ to 0
    Compute autocorrelation A over the long window
    If cᵥ ≥ 5 or A > τₐ:
        Select b* = argmax over branches bⱼ in R of Πᵢ(bⱼ)
        Roll back to b* and resume from the alternative
    Else:
        Continue with t̂ⱼ
Return T
```

**Implementation details.** The [detector](utils/FFT_detector.py) averages the most recent 10 variance measurements and 20 autocorrelation measurements, uses inclusive thresholds and enforces a minimum gap of 50 steps between detections. The [branch selector](utils/cra_branch.py) filters visited and nearby branches and discounts older candidates. If no eligible branch exists, the selector returns `None`.

#### E.3 Computational overhead

With $N$ models, $K$ candidate tokens per model and embedding dimension $d$, variance costs $O(w_s)$, autocorrelation costs $O(w_l^2)$ and comparing candidate embeddings costs $O(NKd)$ per decoding step. The resulting additional work is

$$
O(w_s+w_l^2+NKd).
$$

### F. Model outputs

**Question** · An electron and a proton are placed in a 1.0 T magnetic field at 300 K. What is the ratio of the equilibrium polarizations $|p_e/p_H|$?

**Options shown in the supplement** · B. 820 · C. 658 · D. 329

The baseline repeatedly questions its assumptions. With CRAB the model reaches choice C. The transcripts preserve the model's original wording, mathematical errors and formatting. They illustrate decoding behavior and should not be used as a physics derivation.

<details>
<summary>Original generation without CRAB</summary>

```text
<answer>

1. First, recall the formula for the equilibrium polarization of a charged particle in a magnetic field:

2. The equilibrium polarization $P$ of a charged particle in a magnetic field $B$ is given by $P = nqB$, where $n$ is the number of particles per unit volume, $q$ is the charge of the particle, and $B$ is the magnetic field strength.

3. Let's consider an electron and a proton in the same magnetic field $B$ at the same temperature $T$.

4. The number density of electrons $n_e$ and protons $n_p$ in a gas at temperature $T$ is given by the ideal gas law $n=\frac{N}{V}}=\frac{p}{kT}}$, where $N$ is the total number of particles, $V$ is the volume, $p$ is the pressure, $k$ is the Boltzmann constant, and $T$ is the temperature.

5. Since the electron and proton are in the same magnetic field and at the same temperature, and assuming they are in the same - type of gas (e.g., both in a gas of hydrogen atoms), the number densities $n_e$ and $n_p$ are equal, i.e., $n_e = n_p$.

6. Now, find the equilibrium polarizations of the electron and the proton:

7. The equilibrium polarization of an electron $P_e=n_eqB$, where $q$ is the charge of the electron, $|q_e| = e$ (elementary charge).

8. However, if we assume that the question is asking for
the ratio of magnitudes...

9. If we assume there is a mistake in the question...
...
```

</details>

<details>
<summary>Generation with CRAB</summary>

```text
1. First, recall the formula for the equilibrium polarization of a charged particle in a magnetic field: |p| = γ * L * B, where γ is the gyromagnetic ratio, L is the length of the particle, and B is the magnetic field strength.

2. The gyromagnetic ratio for an electron is given as 1.761 x 10^11 T^-1 s^-1, and for a proton, it is approximately 2.793 x 10^8 T^-1 s^-1.

3. The length of the electron and proton can be considered to be the same, say L. The magnetic field strength B is given as 1.0 T.

4. Now, we want to find the ratio of the equilibrium polarizations $\frac{|pe|}{|pH|}}$.

5. Substitute the formula for |p| into the ratio:
   - $\frac{|pe|}{|pH|}=\frac{\gamma_e * L * B}{\gamma_p * L * B}}$.

6. Notice that the length L and the magnetic field B cancel out in the ratio. So, $\frac{|pe|}{|pH|}=\frac{\gamma_e}{\gamma_p}}$.

7. Substitute the values of the gyromagnetic ratios:
   - $\frac{\gamma_e}{\gamma_p}=\frac{1.761\times 10^{11}\ T^{-1}s^{-1}}{2.793\times 10^{8}\ T^{-1}s^{-1}}}}=\frac{1.761\times 10^{11}}{2.793\times 10^{8}}=\frac{1.761}{2.793}\times10^{11 - 8}$.

8. Calculate the numerical value:
   - $\frac{1.761}{2.793}\times10^{3}\approx0.63\times10^{3}=630$.

9. The closest value to our calculated result among the given options is 658.

Final Answer: \boxed{C}
</answer><end>
```

</details>

## Citation

```bibtex
@misc{zeng_crab,
  title  = {Collaborative Repetition Amplification: A Failure Mode in Token-Level Multi-Model Collaboration},
  author = {Zeng, Xiyu and Liu, Yuxin and Zheng, Zhirun and Qiao, Pengpeng and Li, Zhetao},
  url    = {https://github.com/xiyuzeng/CRAB}
}
```
