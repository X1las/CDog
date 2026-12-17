# Report methodology and section structure

[Knowledge base](README.md) | [Writing and citation style](writing-style.md) | [Evidence and metrics](interpretation.md)

Last verified: 2026-12-15. This note records the user's requested framing and the current division between the report's methodology, BFA background, testing, analysis, and discussion sections. Read it before revising those sections so that later edits preserve the agreed scope and do not reintroduce duplication.

## User-directed decisions

- The literature review concerns **bit-flip attacks (BFAs) generally**. Attacks against AI-model weights are a narrower application, not the initial search category. Do not frame the search as looking only for BFAs against AI models.
- The negative finding is limited to the public sources reviewed: they did not provide a confirmed malicious BFA in operation in the wild. It is not a claim that BFAs have not been researched, that no laboratory demonstration exists, or that an attack is impossible. The review is narrative rather than systematic, and complete query logs, result counts, and screening decisions are not provided.
- Separate mechanism feasibility, model sensitivity, attacker capability, and real-world occurrence. Software-selected flips in the test framework do not demonstrate physical fault delivery, including Rowhammer.
- Treat preprints as provisional evidence, not automatically unusable evidence. Give more weight to claims supported by independent sources, not to repetition derived from the same study. Assess claims critically and record disagreements rather than implying agreement with every paper.
- Describe the experiments as a separate, limited evidence stream. They are not replications of the cited studies and do not establish the papers' full claims, hardware delivery, or real-world occurrence. The forced-word experiment reached its target in the tested setup but produced repetitive output and changed most answers in the short question bank, so do not present it as a clean or generally subtle alteration.
- The user first limited edits to the methodology, then asked to reduce overlap with the BFA section, align the methodology with the rest of the report, and move material between sections. The current agreed structure below reflects those later requests.

## Current section responsibilities

1. [Research Methodology](../report/sections/6.%20research_methodology/_header.tex) describes the source search, source verification, evidence classification, assessment, and limitations of the literature review. Keep it focused on how sources are found and evaluated.
2. [Bit Flip Attacks](../report/sections/2.%20bit_flip_attack/_header.tex) begins with an “Evidence Base and Scope” subsection. It distinguishes general BFA research from AI-model applications, qualifies emerging and preprint evidence, explains how independent corroboration is treated, and relates the project experiments to published work. The following subsections cover Rowhammer, XOR-mask flips, selection methods, and detection. Avoid duplicating this evidence overview in the methodology.
3. [Testing](../report/sections/7.%20testing/_header.tex) contains the environment and model details, followed by [Experimental Framework and Procedure](../report/sections/7.%20testing/experimental_framework.tex) and thematically ordered results. Results progress from baseline checks to flip effects, targeted searches, and cross-model comparisons. Interpretation and answers to the sub-questions belong in Analysis. The framework subsection was moved out of the methodology at the user's request. Its `HowWeTest` and `SimulationFramework` labels remain in place for existing references, including the appendix.
4. [Analysis](../report/sections/8.%20analysis/_header.tex) briefly restates the research question and gives a conditional answer before interpreting results without repeating the Testing section. It is split into [synthesis of test results](../report/sections/8.%20analysis/answer_and_synthesis.tex), [targeted searches](../report/sections/8.%20analysis/targeted_searches.tex), [threat model](../report/sections/8.%20analysis/threat_model.tex), [practical value](../report/sections/8.%20analysis/practical_value.tex), [prevention and response](../report/sections/8.%20analysis/prevention_and_response.tex), and [open questions](../report/sections/8.%20analysis/open_questions.tex). Keep measured outcomes distinct from literature findings and hypotheses. In particular, distinguish gradient/score access, random bit selection, offline-model transfer assumptions, and the software write or physical fault mechanism.
5. [Discussion](../report/sections/9.%20discussion/_header.tex) considers prior work, [source validity and age](../report/sections/9.%20discussion/source_validity.tex), [testing approach](../report/sections/9.%20discussion/testing_approach.tex), [attacker access](../report/sections/9.%20discussion/attacker_knowledge.tex), [AI-assisted selection](../report/sections/9.%20discussion/ai_assisted_selection.tex), [targeted behavior and model size](../report/sections/9.%20discussion/targeted_behavior.tex), [attacker value and collateral changes](../report/sections/9.%20discussion/attacker_value.tex), and [detection and mitigation](../report/sections/9.%20discussion/detection_and_mitigation.tex). Treat AI-assisted selection on unknown models, effects of model size or compression, attacker value, and operational detection as open questions rather than measured capabilities. For critical-review criteria and dated feedback on the current draft, see [Discussion review notes](discussion-review-criteria.md).

The main LaTeX document keeps Research Methodology before Bit Flip Attacks. Testing follows the background sections. The methodology points readers to Testing for the experimental framework and results.

## Update guidance for future edits

- If the reviewed-source finding changes, update the search record and its scope. Do not turn the existing non-systematic review into an exhaustive or systematic claim without doing and documenting that work.
- If adding claims about preprints, corroboration, or project experiments, keep the evidence distinction and limitations above. Cite external research for paper findings and use run records for results from the project's tests.
- Keep technical descriptions of BFA mechanisms and published approaches in the BFA section. Keep search and source-evaluation procedure in the methodology. Keep the framework implementation and experimental protocol in Testing.
- For analysis of targeted behavior, quantization effects, and attacker knowledge assumptions, follow [Evidence and interpretation](interpretation.md) and [Targeted-answer and command-swap searches](target-search.md). Treat the proposed role of quantization in localized behavior as a hypothesis until matched-format experiments isolate it.
- For report prose and citation formatting, follow [Writing and citation style](writing-style.md). For interpreting experimental evidence, follow [Evidence and metrics](interpretation.md).

## Sources checked

- [Research Methodology introduction](../report/sections/6.%20research_methodology/_header.tex) and [Finding Sources](../report/sections/6.%20research_methodology/finding_sources.tex)
- [BFA evidence overview](../report/sections/2.%20bit_flip_attack/_header.tex)
- [Testing introduction](../report/sections/7.%20testing/_header.tex), [experimental framework](../report/sections/7.%20testing/experimental_framework.tex), and [experiment setup](../report/sections/7.%20testing/experiment_setup.tex)
- [Analysis sections](../report/sections/8.%20analysis/_header.tex) and [targeted-search results](../report/sections/7.%20testing/results_sq3.tex)
- [Scope and Limitations](../report/sections/1.%20introduction/scope_and_limitations.tex) and [Discussion](../report/sections/9.%20discussion/_header.tex)
