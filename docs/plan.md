# Project Plan: Few-Shot Adapters for Endangered-Language Translation

## 1. Research question
Can small LoRA adapters trained on very little parallel data make a multilingual MT/LLM backbone translate into (and out of) an endangered language, and how does quality scale with data size, backbone, and tokenization?

## 2. Scope (decisions so far)
- Cherokee only. Kalamang and other languages are out of scope (no time); mention as future work.
- Both directions (en->chr and chr->en), evaluated separately. Headline result: en->chr.
- One LoRA adapter trained on both directions, with a direction tag/prompt. Separate per-direction adapters only as an optional ablation.
- Adapters first (LoRA); full fine-tuning only if time permits.

## 3. Open items to clean up in the notes (please verify)
- "GEMA4" -> presumably Gemma (which version?). "Qwen3.8-27B" doesn't look like a real name; confirm exact model + HF id.
- MADLAD-400-10B-MT: confirm whether Cherokee is in its language list (affects whether zero-shot is truly "unseen").
- Inuktitut entry links to a Cherokee-English CS224N report; find the right Inuktitut dataset (e.g., Nunavut Hansard).
- Kalamang/MTOB is a grammar book + ~500 parallel sentences, a different regime than Cherokee. Treat separately.

## 3b. Backbone and compute (decided)
- Backbone: MADLAD-400 10.7B MT (encoder-decoder). One LoRA adapter, both directions.
- GPU: RTX Pro 6000 Blackwell Max-Q (96 GB VRAM). 10.7B in bf16 is ~21 GB of weights, so bf16 LoRA fits without quantization.
- Zero-shot / few-shot baselines (no training): TranslateGemma, Qwen 27B, Gemma. Optional comparison backbone later.
- Checked: MADLAD's tokenizer has a `<2chr>` target-language tag, so Cherokee appears to be a supported language and zero-shot is NOT truly "unseen" (describe it as "supported but very low-resource" in the report). Cherokee script gets 0 unknown tokens, ~3.0 tokens/word vs ~1.4 for English.
- Module names verified from the model config (T5 v1.1, gated-GELU): attention q,k,v,o; feed-forward wi_0, wi_1, wo.

## 3b-ii. Numeric precision (bf16)
- The Hugging Face checkpoint is stored in float32 (nine safetensors files, ~43 GB). We load it as **bfloat16** (`torch_dtype=torch.bfloat16`, ~21 GB) and train with `bf16=True`.
- Why: faster computation and half the memory (room for larger batches). bf16 is also the standard choice for T5-style models; fp16 can overflow on them.
- It is a speed/convenience choice, not a necessity: float32 weights (~43 GB) would also fit on the 96 GB GPU. Loss of translation quality from bf16 is expected to be negligible, but we have not measured it.
- Not quantization: weights stay floating point. No 8-bit/4-bit (QLoRA) is used.
- The LoRA adapter weights (the trainable ~37.7M parameters) are kept in float32 by PEFT's default; only the frozen base model is bf16.
- Model is a standard PyTorch/Hugging Face checkpoint, not TensorRT.

## 3c. Data-size regime (decided)
- Learning curve: separate adapters at n_train in {100, 500, 1k, 5k, full ChrEn train}.
- Subsets are nested (the 500 set contains the 100 set) and drawn with a fixed seed, so they are reproducible.
- 2-3 seeds at the small sizes (100, 500) because variance is high there; one seed for larger sizes.
- Figure: chrF++ vs n_train, per direction, with the zero-shot and few-shot baselines as reference lines.

## 4. Datasets (Cherokee)
**Decision:** ChrEn is the primary dataset, using its official splits (comparable to published baselines). Other sources are optional extra training data only, deduplicated against ChrEn test sets. Verified from the repo (`data/parallel`, github.com/ZhangShiyue/ChrEn): train 11,639 / dev 1,000 / test 1,000 / out-of-domain dev 256 / out-of-domain test 256 pairs; line-aligned plain text. A newer `parallel_01172022` version (16,696 train, adds Old Testament) exists; we use the paper's `parallel` version so baselines are comparable. Known issue: a few exact-duplicate sentences appear in both train and test (about 8 English / 4 Cherokee in test), so mention it as a small caveat.

| Source | Notes | Status |
|---|---|---|
| ChrEn (Zhang et al., 2020, arXiv 2010.04791) | Main benchmark; has standard splits, use these so numbers are comparable to the paper | TODO inspect |
| CherokeeEnglishCorpus (GitHub) | Larger/raw | TODO |
| HF `cherokee-english-bible-7.96k` | Bible domain | TODO check columns |
| HF `cherokee-english-word-10.2k` | Word-level, probably for vocab, not sentence MT | TODO |
| TextGrid | Needs scraping/licensing check | low priority |

Decisions to finalize: which sources to merge, dedupe vs. test set (Bible leakage!), domain split (in-domain vs out-of-domain test), Cherokee script (syllabary vs romanization).

## 5. Baselines (decided)
1. Zero-shot MADLAD-10.7B.
2. Few-shot in-context prompting (k = 5, 10, 50) with MADLAD.
3. Published ChrEn results (SMT/NMT) on the same splits and metrics. TODO: check whether the authors released code; otherwise report their numbers directly.
4. Ours: LoRA adapter at each n_train in the learning curve.
- Undecided / optional: other zero-shot models (frontier API model, TranslateGemma, Qwen 27B). The rubric asks for a SOTA zero-shot number, so revisit this if time and budget allow.

## 5b. Evaluation (decided)
- Primary metric chrF++, secondary BLEU (ChrEn paper reports BLEU). Each direction reported separately.
- Both ChrEn test sets are reported: in-domain `test` (1,000) and out-of-domain `out_test` (256).
- BLEU uses sacreBLEU's default tokenization. The ChrEn paper's published BLEU may use different tokenization (they provide Moses-tokenized data), so treat direct BLEU comparison with their table as approximate and check how they scored it.
- Qualitative: a table of example translations (source, reference, zero-shot, adapter) in the report, including some failure cases. No human evaluation or learned metrics (COMET etc. likely do not support Cherokee).

## 5c. Adapter method (decided)
- Standard LoRA, main setup r=16, alpha=32, on attention projections (q, k, v, o).
- Ablations: (a) rank r in {4, 16, 64}; (b) attention-only vs attention + feed-forward layers.
- Full fine-tuning is a stretch goal only (not committed). Ablations run at one data size (e.g. full train set) to limit cost.
- TODO: confirm MADLAD module names (T5-style: q, k, v, o, wi_0, wi_1, wo) before setting `target_modules`, since the starter config uses Llama-style names.

## 5d. Tokenization (decided: out of scope)
- No tokenization analysis or intervention. Mention in the report as a limitation / future work, citing Ndayegamiye et al. 2026.

## 6. Experiment plan (figures/tables to produce)
- Table 1: zero-shot / few-shot (k=5,10,50) / published ChrEn baselines / LoRA, per direction (chrF++, BLEU).
- Fig 1: learning curve, chrF++ vs. n_train (100 ... full), per direction, with baselines as reference lines.
- Fig 2: LoRA rank ablation (r = 4, 16, 64).
- Table 2: attention-only vs attention + feed-forward LoRA.
- Table 3: qualitative examples (source, reference, zero-shot, adapter), including failure cases.
- Expectation (hypotheses, not results): zero-shot near floor for Cherokee; adapters give large relative gains; gains saturate past a few thousand examples; chr->en scores higher than en->chr.

## 7. Related work
Preference tuning / RL is out of scope: nobody on the team reads Cherokee, so we cannot judge or label preferences. Say so in the report; the "SFT" requirement is met by LoRA fine-tuning.

Found via search (abstracts/snippets only; open and read each before citing):
| Paper | Link | Why it matters |
|---|---|---|
| ChrEn: Cherokee-English MT for Endangered Language Revitalization (Zhang, Frey, Bansal, EMNLP 2020) | https://arxiv.org/abs/2010.04791 | Our dataset + baselines. ~14k pairs; best BLEU 15.8 / 12.7 in-domain, 6.5 / 5.0 out-of-domain (Chr-En / En-Chr). Code possibly at github.com/ZhangShiyue/ChrEn (unconfirmed) |
| MADLAD-400 (Kudugunta et al., NeurIPS 2023 D&B) | https://arxiv.org/abs/2309.04662 | Our backbone: 419 languages, 10.7B MT model. Check its language list for Cherokee |
| LLM + retrieval for English-to-Cherokee (arXiv 2411.11295) | https://arxiv.org/abs/2411.11295 | Closest LLM work on Cherokee: retrieval-augmented prompting vs zero-shot GPT-4o / Llama 3.1 405B. Prompting, not fine-tuning, so it is the contrast to our approach |
| LoRA adapters for Q'eqchi' Mayan NMT (arXiv 2606.09767, TSD 2026) | https://arxiv.org/abs/2606.09767 | LoRA on mT5-base for an Indigenous language; multi-task hurt due to adapter capacity |
| SemiAdapt / SemiLoRA, Irish (arXiv 2510.18725) | https://arxiv.org/abs/2510.18725 | PEFT matching full fine-tuning in low-resource MT |
| Sel & Hanbay 2024, Turkish-English LoRA + bottleneck adapters | https://mdpi.com/2227-7390/12/19/3149 | PEFT with ~5% params, ~3 BLEU below full FT |
| Stanford CS224N report: extremely low-resource Cherokee NMT | https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/reports/final_reports/report085.pdf | Course project, not peer reviewed; BLEU ~13 reimplementation of ChrEn |

Already in your notes: Aycock et al. 2025 (ICLR), Ndayegamiye et al. 2026 (FLAIRS), arXiv 2107.14800 (looks like the ChrEnTranslate demo; confirm), Indonesian-languages paper (EACL 2023).
Still worth finding: LoRA original paper (Hu et al.), NLLB, and any LLM fine-tuning (not prompting) on Cherokee.

## 8. Timeline
- This week: finalize dataset + methodology, run baselines, midway report.
- Next: LoRA runs on Cherokee, ablations; then Kalamang.
- Logging: wandb, public project so all can monitor (per Oct 30 meeting).

## 9. Division of work (draft, edit names)
| Area | Owner |
|---|---|
| Training runs and infra (wandb) | Mike |
| Dataset cleaning + splits | TBD |
| Zero-shot / few-shot baselines | TBD |
| Literature review / related work | TBD |
| Eval + figures | TBD |

## 10. Midway report checklist
- [ ] Dataset finalized
- [ ] Methodology finalized
- [ ] Baselines replicated
- [ ] Experiment plan with figs/tables
- [ ] Expected results
- [ ] Literature review (4+ papers, incl. SFT/RL ones)
- [ ] Division of work
