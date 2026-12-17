# Writing and citation style

[Knowledge base](README.md) | [Evidence and metrics](interpretation.md)

Use this guide for report prose and knowledge-base articles. Keep the writing direct, evidence-led, and clear about whether a statement comes from a paper or from CDog's own experiments.

## Prose

- Use direct sentences and split them when they carry too many separate claims.
- Avoid short standalone paragraphs or sentences when they can be integrated into the following paragraph. Use a concise point as the opening of a longer paragraph, without adding filler or sacrificing clarity.
- Refer to subsections in prose as sections, such as "the following sections".
- Do not use semicolons or colons in prose. Use a period, a comma with a conjunction, or rewrite the sentence. Reserve colons for direct quotations.
- Do not use em dashes. Use a period, comma, or parentheses instead.
- Prefer precise verbs and plain language. Define specialist terms on first use.
- Spell out an abbreviation at its first mention in prose, followed by the abbreviation in parentheses, then use the shortened form where appropriate. For example, use "bit-flip attack (BFA)" and "dynamic random-access memory (DRAM)".
- For the bit-flip attack section, use the full name without its abbreviation in the title and introduce the abbreviation in the opening prose.
- In report prose, refer to "our test suite", "the project's testing utilities", or another appropriate description instead of the project or repository name.
- Distinguish a software operation from an attack mechanism and from the effect on hardware. For example, XOR is an operation that toggles bits. Rowhammer is a software-triggered hardware fault in DRAM.
- Avoid overstating results. State the tested model, format, method, workload, hardware, and limits when they affect interpretation.

Code examples may contain punctuation required by the programming language. The prose rules above apply to explanatory text.

## Citations in the report

The report uses `biblatex` with APA author-date citations. Store external sources in [references.bib](../report/references.bib) and cite their keys in the text.

- Prefer stating the claim directly and supporting it with a parenthetical citation such as `\parencite{Kim2014}`, rather than introducing it as an example by named authors.
- If an example names its authors, include a relevant quotation from the source with a precise locator. Verify the quotation against the source. When a quotation is not appropriate, state the claim directly with a parenthetical citation instead.
- Add a locator for a specific claim, such as `\parencite[Table I]{LMFix2025}` or `\parencite[pp.~5--7]{LMFix2025}`.
- Cite the source close to the claim it supports. Use separate citations when adjacent claims rely on different sources.
- Give papers, datasets, and standards their bibliography entries. Do not rely on an unlinked title or a bare URL in report prose.

## Citations in knowledge-base articles

Knowledge-base articles use Markdown links and may use numbered source notes. Keep the numbering local to that article and provide a references list with enough detail to identify each source.

- Link to a local PDF when available and to a stable publisher, DOI, or repository page for online sources.
- Give page, section, table, or figure locators when summarizing a specific result.
- Link repository claims to the relevant experiment record, result file, implementation, or documentation. A paper citation does not substantiate a CDog result.
- Label external findings as results reported by the paper. Do not present them as independently reproduced by CDog.
- Separate observed results from interpretation and open hypotheses. State the conditions and limitations needed to interpret each result.

## Evidence checks

Before finalizing a paragraph, check that each factual claim has suitable evidence and that the source supports the wording used. Preserve distinctions between detection, localization, prevention, mitigation, and recovery. Do not generalize a result beyond the model, attack, or setup that was tested.
