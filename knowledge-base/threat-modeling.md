# Threat modeling

[Index](README.md)

This note summarizes external OWASP guidance. It is a reusable way to reason about software security, not an assessment of this repository or its experiments.

## Core idea

Threat modeling is a structured way to view a system from a security perspective: identify what matters, how it might be harmed, and what to do about it. A useful four-question loop is:

1. What are we working on?
2. What can go wrong?
3. What will we do about it?
4. Did we do a good enough job?

The point is not to enumerate every imaginable attack. Scope the work and focus on meaningful risks, then produce a prioritized set of security improvements.

## Practical workflow

1. **Scope and describe the system.** Map components, data flows, external dependencies, entry and exit points, and trust boundaries. Identify relevant assets and access levels. Data-flow diagrams can help, but avoid letting an exhaustive asset inventory distract from attacker-relevant risks.
2. **Identify threats.** Use a structured prompt such as STRIDE: spoofing, tampering, repudiation, information disclosure, denial of service, and elevation of privilege. Follow plausible attack paths and consider how normal use or existing controls could be bypassed.
3. **Choose and prioritize responses.** Consider likelihood, impact, exploitability, and remediation cost. Qualitative rankings can help prioritize, but should not imply more precision than the evidence supports. Decide whether to accept, eliminate, mitigate, or transfer each risk; document accepted risks and who owns the decision.
4. **Check the model and mitigations.** Keep a record of threats and controls, and verify whether controls are absent, partial, or effective.

## Keep it current

Start early and revisit the model as the system gains detail. Reassess after significant feature, architecture, or infrastructure changes, and after security incidents. Threat modeling complements code review: it helps reviewers understand system boundaries and prioritize higher-risk areas, but is not itself a code review.

## Sources and caveat

- [OWASP Threat Modeling](https://community.owasp.org/Threat_Modeling) — overview, four-question framework, and lifecycle guidance.
- [OWASP Threat Modeling Process (Historical)](https://community.owasp.org/Threat_Modeling_Process) — detailed process and examples; the page labels itself historical, so treat it as a reference rather than necessarily current project guidance.
- Both pages direct readers to the [OWASP Threat Modeling Project](https://owasp.org/projects/threat-modeling-project) for current project information.
