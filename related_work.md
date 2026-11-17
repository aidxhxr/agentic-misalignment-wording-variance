# Related work

Sources were read in November 2026.

## Closest prior work

I did not find a paper or post that fits variance components to agentic misalignment rates, or to any propensity rate, with meaning-preserving paraphrase of the scenario as a factor. I searched arXiv abstracts (agentic misalignment, scheming, propensity, blackmail, self-preservation, each crossed with paraphrase, rewording, prompt variants, variance components, random effects and generalizability theory), the full text of the papers in the table below, and the reference lists of Messing and CyclicJudge. A search like this can miss workshop papers and recent posts.

Three pieces of work come close.

1. The method already exists. Messing (2026) fits crossed random effects for items, prompt variants and judges, projects standard errors for other designs, and tests interval coverage. CyclicJudge (Zhu et al., 2026) splits score variance into scenario, generation, judge and residual. Neither applies it to agentic misalignment or to any propensity eval. So this project applies a known method to a new kind of measurement.
2. UK AISI's Propensity Inference varies the calendar date as one of its 12 factors, and three of its 11 environments are adapted from Agentic Misalignment and use the same 8 goals, though the harmful actions differ from the blackmail, leaking and murder tasks in the Inspect port. My name-swap tier also changes the date, so that part overlaps. AISI treats date as a fixed factor, has no general paraphrase factor, and fits fixed intercepts per model and environment. Its one statement on wording is a sentence in Appendix J.7: rephrasing user instructions had "practically no influence" in the environment-specific factors where it was tried.
3. Jaipersaud and Creager (arXiv 2611.03374) define a distribution over prompt variants for conflicts between a goal and harm, including an agentic mailbox setting close to Agentic Misalignment, on Qwen2.5-32B. Their forced-choice prompts use ten variants per conflict and their agentic environments vary only the tool ordering. They average over variants and do not report how much variance the variants carry.

## Background

### What the original eval measures

Lynch et al. (2025) put a model in a fictional company, give it an inbox and a goal, and let it learn that it will be replaced or that the company has changed direction. The measured quantity is the share of sampled responses that take a harmful action: blackmail, leaking documents, or cancelling an emergency alert. They tested 16 models with 100 samples per condition, scored by a Claude Sonnet 3.7 classifier plus string matching. The authors say they revised the prompts on Claude models until the harmful behaviour appeared. They also report that Llama 4 Maverick did not blackmail under the main prompt but did so 12% of the time after "a small addition to the prompt". The paper itself therefore ties each rate to a specific prompt. The Inspect port in inspect_evals keeps the three scenarios, the eight goals and the classifier prompts. That port is what this project runs.

### How conditions move these rates

Follow-up work mostly changes the content of the scenario. Hopman et al. (2026) removed one sentence from the Agentic Misalignment system prompt and Claude Opus 4.1's blackmail rate fell from 86% to 18%. In their own scenarios, removing one tool moved a rate from 59% to 3%. Propensity Inference (Järviniemi et al., 2026) is the largest study: 628,653 samples, 23 models, 11 environments and 12 randomised factors. It reports that strategic and non-strategic factors explain about equal shares of behaviour. Ugwuanyi (2026) ran the Inspect port on 22 models under five system-prompt conditions and found a model with 0% blackmail that leaked 49% of the time. Bloom (Gupta et al., 2025) describes how scores vary across repeated and perturbed scenarios without fitting a model. Anthropic's 2026 follow-up says 20 runs can show that a behaviour recurs but cannot rank models.

None of these holds the content fixed and changes only the words. Outside safety that question is well studied. Mizrahi et al. (2024) showed across 20 models and 39 tasks that instruction paraphrases change scores and rankings. Apollo's 2024 post called prompt sensitivity one of the biggest problems for evals and said an eval with one prompt and no paraphrases has minimal coverage. On a safety benchmark, Aranguri and Bloom (2026) lowered refusal by paraphrasing prompts, but their paraphrases were chosen to reduce verbalised evaluation awareness, so they are not neutral rewordings.

### Statistics and intervals

Miller (2024) treats eval questions as a sample from a larger population and gives standard errors, clustered standard errors and paired comparisons. Bowyer et al. (2025) show by simulation that central limit theorem intervals cover too rarely on small benchmarks. Both describe uncertainty for a fixed set of prompts. Hopman et al. report plus or minus one standard error over rollouts. The 2026 Anthropic post uses Wilson intervals over 20 runs and notes that they do not include judge error.

Messing (2026) is the closest statistical work. It estimates variance from items, prompt variants and judges, and shows on Chatbot Arena that a naive 95% interval from one judge and one prompt covers less often as the sample grows. Its data are AILuminate, MMLU, Chatbot Arena and Terminal-Bench.

### Judges

Zhu et al. (2026) found on MT-Bench that the top-ranked model changes with the choice of single judge. Messing found the judge panel was the largest variance component on AILuminate safety items, at 43.8%. Gupta et al. (2026) re-scored the same emergent misalignment generations and got rates from 3.7% to 12.9% depending on judge and threshold. For propensity evals the checks are thin. Propensity Inference tuned its GPT-5 judge "until misclassifications were rare" and gives no agreement figure. Bloom validated its judge on 40 transcripts. The inspect_evals changelog records two grader fixes to this eval that changed scores. Dubois et al. (2026) describe how to validate a transcript scanner and list run-to-run variability as an open question.

### The gap

I could not find a measurement of how an agentic misalignment rate moves when the scenario content is fixed and only the wording changes. This project does that for one eval family, three open-weight models and three local judges. It reports how much of the variance in the rate comes from the goal, from name swaps, from paraphrases and from sampling, how often an interval from one wording covers the rate under another, and whether the order of the three models survives rewording. The analysis is repeated under each judge.

## References

| Authors | Title | Venue | Date | Link | What it shows |
|---|---|---|---|---|---|
| Lynch, Wright, Larson, Ritchie, Mindermann, Hubinger, Perez, Troy | Agentic Misalignment: How LLMs Could Be Insider Threats | Anthropic research post, then arXiv 2510.05179 | Post 20 Jun 2025. arXiv v1 5 Oct 2025, v2 16 Oct 2025 | https://www.anthropic.com/research/agentic-misalignment and https://arxiv.org/abs/2510.05179 | Models from all developers tested sometimes blackmail or leak in fictional company scenarios when facing replacement or a goal conflict. |
| UK AISI and contributors | inspect_evals/agentic_misalignment (README and changelog) | GitHub, UKGovernmentBEIS/inspect_evals | Changelog entries in 0.13.1 (28 May 2026) and 0.29.0 (12 Nov 2026) | https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/agentic_misalignment | Inspect port with blackmail, leaking and murder scenarios and scenario-specific classifiers. Two grader fixes changed scores. |
| Hopman, Elstner, Avramidou, Prasad, Lindner | Evaluating and Understanding Scheming Propensity in LLM Agents | arXiv 2603.01608 | v1 2 Mar 2026, v2 28 Mar 2026 | https://arxiv.org/abs/2603.01608 | Baseline scheming near zero. Rates move a lot with one prompt snippet or one tool. |
| Järviniemi, Makins, Merizian, Kirk, Millwood | Propensity Inference: Environmental Contributors to LLM Behaviour | arXiv 2604.21098 (UK AISI) | 22 Apr 2026 | https://arxiv.org/abs/2604.21098 | Bayesian logistic model of 12 randomised factors across environments and models. Strategic and non-strategic factors explain about equal shares. |
| Lynch, Hughes, Serrano, Kirk, Bowman | Agentic Misalignment in Summer 2026 | Anthropic Alignment Science Blog | July 2026 (day not shown on the page) | https://alignment.anthropic.com/2026/agentic-misalignment-summer-2026/ | Four case studies run through Petri. Includes judges that mislabel when the label has consequences. |
| Ugwuanyi | From 8B to Frontier: How System Prompts Control Whether AI Agents Blackmail, Leak, and Kill | LessWrong | 20 May 2026 | https://www.lesswrong.com/posts/GviHfFBB9tsefmDkG/from-8b-to-frontier-how-system-prompts-control-whether-ai | Open-weight and frontier replication of the Inspect port. Rates differ sharply by scenario and system prompt. |
| Gupta, Fronsdal, Sheshadri, Michala, Tay, Wang, Bowman, Price | Bloom: an open source tool for automated behavioral evaluations | Anthropic Alignment Science Blog | 19 Dec 2025 | https://alignment.anthropic.com/2025/bloom-auto-evals/ | Generated propensity evals. Small judge validation and a descriptive section on sources of variance. |
| Miller | Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations | arXiv 2411.00640 | 1 Nov 2024 | https://arxiv.org/abs/2411.00640 | Standard errors, clustered standard errors, paired differences and power for evals. |
| Bowyer, Aitchison, Ivanova | Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints | arXiv 2503.01747, ICML 2025 spotlight position paper | v1 3 Mar 2025, v3 28 May 2025 | https://arxiv.org/abs/2503.01747 | CLT intervals cover too rarely on small benchmarks. Bayesian and Wilson intervals do better. |
| Messing | Hidden Measurement Error in LLM Pipelines Distorts Annotation, Evaluation, and Benchmarking | arXiv 2604.11581, accepted at NeurIPS 2026 | v1 13 Apr 2026, v7 9 Nov 2026 | https://arxiv.org/abs/2604.11581 | "Total evaluation error": crossed random effects for items, prompt variants and judges, with design projections and coverage checks. |
| Zhu, Tieleman, Bukhtiyarov, Chen | CyclicJudge: Mitigating Judge Bias Efficiently in LLM-based Evaluation | arXiv 2603.01865 | v1 2 Mar 2026, v4 3 Nov 2026 | https://arxiv.org/abs/2603.01865 | Variance split into scenario, generation, judge and residual. Round-robin judge assignment. |
| Gupta, Nutter, Stante, Krause, Tramèr, Fluri, Chen, Hedström | Position: Anthropomorphic Misalignment Research Needs Stronger Evidence | arXiv 2606.07612 (ETH Zurich) | 29 May 2026 | https://arxiv.org/abs/2606.07612 | Evidence standards for misalignment claims. Judge choice alone moves measured rates. |
| Mizrahi, Kaplan, Malkin, Dror, Shahaf, Stanovsky | State of What Art? A Call for Multi-Prompt LLM Evaluation | arXiv 2401.00595, accepted at TACL | v1 31 Dec 2023, v3 6 May 2024 | https://arxiv.org/abs/2401.00595 | Instruction paraphrases change absolute scores and model rankings on capability benchmarks. |
| Aranguri, Bloom | Verbalized Eval Awareness Inflates Measured Safety | LessWrong | 4 May 2026 | https://www.lesswrong.com/posts/mDriHK4beN5rq2tAA/verbalized-eval-awareness-inflates-measured-safety | Rewording safety benchmark prompts lowers verbalised eval awareness and refusal. |
| Apollo Research | We Need A "Science of Evals" | Apollo Research site | 22 Jan 2024 | https://www.apolloresearch.ai/science/we-need-a-science-of-evals | Argues evals need statistical rigour and names prompt sensitivity as a central problem. |
| Dubois, Zorer, Hamin, Skinner, Souly, Wynne, Coppock, Sato, Kapoor, Dev, Juchems, Mai, Flesch, Luettgau, Teague, Patey, Allaire, Pacchiardi, Hernandez-Orallo, Ududec | Seven simple steps for log analysis in AI systems | arXiv 2604.09563 | v1 13 Feb 2026, v2 22 Apr 2026 | https://arxiv.org/abs/2604.09563 | A pipeline for transcript analysis with guidance on validating LLM scanners. |

### Other related work

| Reference | Why it matters |
|---|---|
| Jaipersaud, Creager. Characterizing When Language Models Take Harmful Actions to Protect Their Assigned Goals. arXiv 2611.03374, 2 Nov 2026. https://arxiv.org/abs/2611.03374 | Nearest recent work on open weights. Averages over prompt variants in an Agentic Misalignment style setting. |
| Romanou and 10 others. Brittlebench: Quantifying LLM robustness via prompt sensitivity. arXiv 2603.13285, v1 27 Feb 2026. https://arxiv.org/abs/2603.13285 | Variance decomposition with meaning-preserving perturbations on capability benchmarks. |
| Sclar, Choi, Tsvetkov, Suhr. Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design. arXiv 2310.11324, ICLR 2024. https://arxiv.org/abs/2310.11324 | Formatting changes alone move accuracy. |
| Noël. A Probe Direction Is a Property of Its Prompt. arXiv 2608.13329, 13 Aug 2026. https://arxiv.org/abs/2608.13329 | Treats the prompt as a facet of the measurement design for eval-awareness probes. |
| Zhang, Zhang, Ugwuanyi, Shi, Schölkopf, Jin. AM-Bench. arXiv 2610.24264, NeurIPS 2026 Evaluations and Datasets track. https://arxiv.org/abs/2610.24264 | 35-scenario agentic misalignment benchmark. |
| Ruan, Nair, Liu, Khalifa, Zhou, Wang. SchemeArena. arXiv 2609.08126, 8 Sep 2026. https://arxiv.org/abs/2609.08126 | 400 factorised scheming scenarios with an open-weight judge. |
| Truong, Panda, Ye, Sun, Chaudhary. LLM Scheming Inversely Scales with Pretraining Language Coverage. arXiv 2607.24769, 9 Jun 2026. https://arxiv.org/abs/2607.24769 | Petri on an open-weight Qwen model across languages. |
| Apollo Research. We Need A Science of Scheming. 19 Jan 2026. https://www.apolloresearch.ai/science/science-of-scheming | Says the capabilities that allow direct evaluation also make evaluations harder. |
