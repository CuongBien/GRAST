# Requirements and source precedence

Snapshot: 30 November 2026. This is a planning record, not a submission receipt.

## Confirmed user requirements

- WP11: two-page proposal; 6-8-page scientific report; Methodology, Experimental
  Setup, Results, Discussion, Ethics & Limitations; CLI/Gradio demo; README and
  one-command reproduction; slides, defense preparation, and full rubric check.
- User confirmed **English** and **IEEE two-column report** on 30 November 2026.
  The two-page proposal is an accompanying single-column system proposal.
- Official grading rubric supplied directly in chat: Tokenizer 10%; Transformer
  correctness 10%; KV Cache from scratch 10%; objective evaluation/error analysis
  10%; scientific-format report 10%; presentation 10%; defense 10%; specialized
  research direction 20%; improvements 10%. Total 100%. See `rubric.json` for the
  original Vietnamese labels. There are no official subweights or awarded scores.
- Current phase is WP11.1: proposal, outline, claim/evidence and rubric matrices.
  Full paper, demo packaging, slides, and final freeze belong to later phases.

## Notion sources read

1. [Project HQ](https://app.notion.com/p/4093badafe55810db45bfcc26b766de9):
   locked research title; from-scratch system; arithmetic primary/GSM8K supplementary;
   gold-free stopping; offline/online cost distinction; deadline 1 December 2026;
   phase-two memory research only after observed concurrent contention.
2. [M1 System Proposal](https://app.notion.com/p/4093badafe55816bb531f217ce430598):
   system proposal and architecture/hyperparameters.
3. [Two-page proposal task](https://app.notion.com/p/4093badafe5581f6b713d32da58b392e):
   acceptance explicitly requires a two-page PDF with architecture, hypotheses,
   benchmark, and timeline.
4. [WBS](https://app.notion.com/p/bc6224465d884f97906429161cc42399):
   27 tasks read. Report requires Abstract, Methodology, Setup, Results, Discussion,
   Ethics/Limitations; demo requires clean-install inference/evaluation; final freeze
   requires versioned repo, PDF, artifacts, demo and checklist.
5. [M4](https://app.notion.com/p/4093badafe5581e18f98f32afe123bf3): older GSM8K/report/demo
   milestone; GSM8K scope follows the more specific HQ and actual experiment protocols.

Notion task states remain Backlog/Not Started with empty evidence despite repository
work. They are not evidence of implementation status. No Notion status, submission,
or grading record is changed by this phase. Unrelated proposal pages were not read.

## Resolving conflicts

Latest explicit user requirements govern language, format, rubric and phase scope.
Actual signed-off experiment receipts govern measured values and runtime settings;
draft recipe comments and legacy file names do not. The proposal describes the
implemented 46,148,096-parameter model, not the nominal `draft_35m` filename.
Actual local cache implementation is static even where the older HQ proposed
dynamic allocation. Earlier test/GSM8K results are retained with their original
scope, not erased or pooled into the current confidence pilot.

## Submission details still needed for the final paper

At WP11.1, author/affiliation and exact submission details were not supplied.
In WP11.2 the user supplied **Bien Cao Cuong**, **Da Nang University of Science
and Technology**, **Faculty of Information Technology** (faculty spelling
normalized); `paper_metadata.json` records these confirmed fields. Course/lecturer,
exact IEEE template variant, whether references count toward 6-8 pages, and
delivery portal remain unspecified. Seven pages including references is a working
convention, not an instructor rule. No additional experiment or training is started.

## Literature verification

Primary publication pages were checked for the six proposal references: arXiv
1706.03762, 2201.11903, 2203.11171, 2305.07759, 2110.14168, and the PMLR ICML 2017
calibration paper. Self-consistency is cited as ICLR 2023, rather than treating its
2022 preprint date as its conference year. `references.bib` preserves their URLs.
The bibliography will be extended for BPE/RoPE/RMSNorm/SwiGLU/KV-specific discussion
in WP11.2. The full paper adds BPE, RoFormer, RMSNorm, SwiGLU and the pinned CGES
v1 source (the latest v2 is not silently substituted for the implemented routine).
The format uses the [IEEEtran class](https://ctan.org/pkg/ieeetran), conference mode,
version 1.8b. The manuscript does not claim an exhaustive related-work review.
