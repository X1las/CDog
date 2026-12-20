# Adversarial ML taxonomy and runtime threats

[Index](README.md) | [Threat modeling](threat-modeling.md)

This note summarizes NIST AI 100-2e2025, *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations* (March 2025). The source PDF is in [references](../references/Adversarial%20Machine%20Learning%20-%20A%20Taxonomy%20and%20Terminology%20of%20Attacks%20and%20Mitigations.pdf). This is a summary of the paper, followed by project-specific analysis; it is not evidence that any listed attack has been demonstrated in CDog.

## How NIST organizes the threat space

The taxonomy classifies attacks by:

- **System type:** predictive AI (PredAI) or generative AI (GenAI).
- **Lifecycle stage:** primarily training versus deployment/inference.
- **Attacker objective:** which system property the attacker wants to violate.
- **Attacker capabilities and knowledge:** what they can control or query, and whether their view is white-box, gray-box, or black-box.

For predictive AI, the broad objectives are **availability breakdown**, **integrity violation**, and **privacy compromise**. The principal attack classes are:

- **Inference-time evasion:** crafted test inputs cause changed or incorrect predictions.
- **Training-time poisoning:** manipulated training data or model updates degrade behavior (availability), target selected behavior, or implant a backdoor.
- **Privacy attacks:** reconstruction, membership inference, property inference, and model extraction seek information about training data or the model.

GenAI inherits several of these classes and adds **misuse enablement**: circumventing restrictions imposed on model use or output. The taxonomy highlights training/supply-chain poisoning, direct prompting attacks, indirect prompt injection, information extraction, and attacks on agents. One technique can serve multiple objectives: prompt injection, for example, can target integrity, privacy, availability, or misuse.

The paper's capability vocabulary is useful for scoping realistic threats:

- **Query access:** submit inputs to a hosted model; relevant to direct prompting, prompt extraction, and model extraction.
- **Resource control:** modify content that a system ingests at runtime; relevant to indirect prompt injection.
- **Model control:** modify parameters, for example through fine-tuning or model weights; relevant to model poisoning and safety circumvention.
- **Training-data control:** insert or modify examples in a training pipeline; relevant to data poisoning.

## Runtime threat vectors relevant to elevation of privilege

NIST does not list **Elevation of Privilege (EoP)** as a distinct AML objective. It uses AI-specific outcomes such as integrity violation, privacy compromise, misuse enablement, and availability breakdown. For this project, EoP is best treated as a **downstream system consequence**: a model is manipulated or corrupted, and surrounding software lets that influence cross an authorization boundary.

| Runtime vector | Attacker capability and likely effect | EoP relevance |
|---|---|---|
| **Direct prompt injection / jailbreak** | Query access lets the primary user attempt to override higher-trust instructions, bypass model-level restrictions, extract context, or influence an agent's tool/API use. | Becomes an EoP path if the resulting action uses authority the user did not have or exceeds the task's authorization. A refusal bypass alone is misuse enablement, not necessarily EoP. |
| **Indirect prompt injection** | Resource control lets a third party place instructions in content later ingested from a RAG store, web page, email, or document. The paper describes effects on integrity, privacy, and availability, including agent hijacking. | High relevance where retrieved content can steer tools that hold broader privileges than the content author or end user. |
| **Agent and output handling** | Model output can populate tool arguments, commands, API calls, or other application inputs. Iterative agents feed tool results back into later prompts, creating a path from untrusted content to actions. | The clearest EoP boundary: a model's generated decision must not itself grant authority. The critical question is what the application permits the tool to do, under whose identity, and with what checks. |
| **Predictive-model evasion** | Crafted runtime inputs can change a classifier's prediction, sometimes in black-box settings. | Relevant if a prediction controls access, privilege, or a security decision. Otherwise it may be an integrity or availability failure without privilege escalation. |
| **Inference-time information extraction** | Queries or injected context may expose system prompts, sensitive RAG content, user data, training examples, or model information. | Primarily a privacy/confidentiality impact. Leaked credentials or secrets can enable a separate EoP step. |
| **Prompt-induced availability attacks** | Inputs or injected resources can induce costly work, disrupt output, or suppress capabilities. | Usually availability rather than EoP, but may be a precursor or distraction during a broader attack. |
| **Backdoor or poisoned model activated at inference** | A trigger can produce attacker-chosen behavior at runtime, even though the backdoor was introduced earlier through data, model, or supply-chain control. | Can become EoP if the resulting behavior directs privileged tools or decisions. Track the insertion point separately from the runtime trigger. |

These are threat hypotheses drawn from the paper's taxonomy and the system patterns it discusses, not a measured ranking of attack prevalence.

## Application to CDog

CDog studies the effect of bit flips in quantized LLM weights and whether a watchdog could detect them. The NIST report is relevant for describing possible **effects** of a compromised model, but its main taxonomy does not specifically classify runtime hardware fault injection or bit flips as a named attack class. Keep that distinction explicit:

### Project threat framing

The report's working threat model includes both human adversaries empowered by AI and autonomous agents pursuing assigned goals. A malicious user might use a jailbroken or purpose-built model to help alter another model's weights at runtime, potentially changing its statements. More broadly, AI assistance may make technically demanding, established attack techniques more practical by reducing the expertise and effort required and by finding patterns or connections in noisy or seemingly unrelated data that might otherwise go unnoticed. This is a motivation to study older attack techniques, not a claim that AI invented them or that every model can execute them.

The relevant targets include models that could be used for cybersecurity, as well as models whose technical outputs may influence users who lack the expertise to assess their accuracy or recognize the risks involved. The Hugging Face incident motivates concern about autonomous agents translating goals into consequential actions when given tools and access; it is not evidence of bit-flip attacks or model-weight corruption. The bit-flip experiments are a separate model-integrity investigation, and laboratory findings should not be presented as evidence of a confirmed real-world exploit. See the [report introduction](../report/sections/1.%20introduction/_header.tex) and [problem statement](../report/sections/1.%20introduction/the_problem.tex) for the current wording.

- A runtime weight flip is a **model-integrity / tampering event** in the project framing; it is not the same mechanism as training-time data or model poisoning.
- The [threat-model analysis](../report/sections/8.%20analysis/threat_model.tex) proposes **runtime model poisoning** as a possible category for deliberate changes to a running model's weights. This is the authors' proposal, not a named NIST category. The controlled live flips illustrate the kind of change, while file flips before loading are not themselves runtime changes.
- A flip that changes ordinary generated text is not, by itself, EoP. An EoP claim needs an end-to-end path to an unauthorized operation, such as a tool invocation or access decision crossing a trust boundary.
- A useful threat chain to evaluate is: **weight corruption → changed model behavior → unsafe application interpretation or tool selection → action with excess authority**. Each arrow needs evidence; current flip or watchdog experiments do not establish the later authorization steps.
- If an LLM is not connected to privileged tools or access-control decisions, prioritize model behavior integrity, service availability, and possible information disclosure rather than asserting privilege escalation.

## Defensive implications and limitations

NIST discusses safety training, adversarial evaluation/red-teaming, prompt formatting and input processing, detection, monitoring, and restrictions on query access. It also emphasizes limitations: evaluations can miss attacks available to more adaptive or persistent attackers; prompt-injection defenses are not complete; and detection systems can share failure modes with the model.

For an EoP-focused design, therefore, treat model-level safeguards as supplemental rather than as the authorization boundary. Constrain tools and data access outside the model, apply least privilege, validate tool arguments and outputs, require independent authorization or human approval for consequential actions, and log decisions and tool calls. Test the complete application path with untrusted direct and retrieved content, not only whether the model follows a prompt in isolation. These are project-level defensive implications, not a claim that the report prescribes each control verbatim.

## Source

- NIST AI 100-2e2025, March 2025, especially §§2.1–2.4 (PredAI taxonomy and attacks, pp. 4–33), §§3.1–3.5 (GenAI taxonomy, prompting, indirect injection and agents, pp. 34–54), and §4 (open challenges). The report describes a taxonomy of common classes, not an exhaustive survey or an application-specific risk assessment.
