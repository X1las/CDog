# Bit flips: representation, software injection and Rowhammer

[Knowledge base](README.md) | [Q4_K sensitivity results](q4k-sensitivity.md) | [Evidence and metrics](interpretation.md)

This note explains what a bit flip means, how the controlled software changes in this project differ from physical DRAM disturbance, and what claims the report can support. CDog's experiments directly select and toggle bits in model data; they do not use Rowhammer or demonstrate that a physical attack can induce the same changes.

## What is a bit flip?

Digital memory stores data as bits, each represented as either 0 or 1. A bit flip toggles one stored bit: 0 becomes 1, or 1 becomes 0. If a byte is represented by bits \(b_7 \ldots b_0\), toggling bit \(k\) is the exclusive-OR operation

```text
new_byte = old_byte XOR (1 shifted left by k)
```

Only bit \(k\) changes; the other bits in the byte retain their values. Repeating the same toggle restores the original byte. This is different from **setting** a bit, which forces it to 1 regardless of its previous value, or **clearing** a bit, which forces it to 0.

The toggle is simple; the meaning of the changed bit depends on how the surrounding bytes are interpreted. A byte offset is a position in a file or memory region. A bit index is a position within that byte. Neither alone identifies a semantic model parameter: interpreting the location also requires the model's tensor layout and data encoding.

## Why the affected model value depends on its encoding

Model parameters are stored in tensors using a numerical representation. A flip can change one weight, a shared scale, or another field that influences multiple weights:

- In IEEE-style floating-point values, bits encode a sign, exponent and fraction (often called the mantissa). A fraction-bit change usually changes precision; exponent changes can alter magnitude substantially; a sign-bit change reverses the sign. The impact depends on the bit position and the value before the flip.
- Quantized formats pack low-bit-width weights and associated scales/minima into blocks. A flip in a packed quantized value may alter one small integer weight. A flip in a shared scale can change the dequantized values of an entire block. Therefore, a single storage-bit change does not always mean a single model weight changes by the same amount.
- The same bit index can have different meanings in different formats, fields or positions. A finding about one model and format should not be generalized to another without examining its encoding.

The project's [attack documentation](../sim/cdogsim/attacks/README.md) describes the Q4_K and Q8_0 fields it targets. Its [Q4_K sensitivity notes](q4k-sensitivity.md) report measurements for particular fields, bits and tensor roles; the sampling design is not a model-wide random-flip probability.

## Software-injected flips in this project

CDog separates **choosing a bit** from **changing it**:

1. An attack block selects a tensor, byte offset and bit index. The random attack samples from eligible tensor bits, with larger tensors contributing more candidate bits; targeted attacks select specified numeric fields and bit positions. The selection is reproducible for a given condition and seed.
2. A `where` block applies that selection. In file mode, it modifies a worker's scratch copy of the GGUF, not the pristine model. In live mode, the controlled test harness changes the already-running backend's memory. The underlying toggle is an XOR of the selected byte with a one-bit mask.
3. The simulation loads or evaluates the altered state, records the configured measures and a flip manifest, then restores the original data so the next condition starts clean.

See the project documentation for [attack selection](../sim/cdogsim/attacks/README.md), [file and live modes](../sim/cdogsim/where/README.md), [the flip-measure-restore method](../sim/cdogsim/methods/README.md), and [run records](../sim/docs/results.md). The actual implementation is in [file mode](../sim/cdogsim/where/file.py) and [live mode](../sim/cdogsim/where/live.py).

This is **fault injection by software**: the experimenter controls which bit is toggled, and can record its exact location and original and changed byte values. It is useful for measuring consequences of specified corruptions, such as output-distribution shifts, accuracy changes or crashes. It does not measure how likely a given bit is to fail naturally, nor whether a physical Rowhammer attack can reach it. The live-memory mode is an experiment against the project's own controlled backend process; it is not evidence that an unprivileged external process can modify arbitrary memory.

Other non-Rowhammer mechanisms exist, including accidental soft errors, hardware fault-injection equipment and software fault-injection frameworks. They differ in how the error is produced, what locations can be reached, and whether the experimenter knows the exact fault. Results should name the mechanism rather than treating all bit-flip experiments as equivalent.

## Rowhammer: physical DRAM disturbance

DRAM stores data as electrical charge in memory cells. Cells are organized into rows, and accessing a row involves activating its wordline. Repeated row activity can electrically disturb cells in nearby rows, accelerating charge loss. If a cell's stored value crosses the sensing threshold before it is refreshed, its read value can differ from what was written: a disturbance error, commonly called a Rowhammer bit flip.

The important distinction is causal:

| Controlled software injection | Rowhammer disturbance |
|---|---|
| Software intentionally toggles a selected bit in a test artifact or controlled process. | Repeated memory activity causes an unintended electrical disturbance in physically nearby DRAM cells. |
| The experiment can specify and log the exact target bit. | Which cells are vulnerable and which value changes depend on the DRAM device, physical placement, data, refresh behavior and mitigations. |
| A direct model-file edit can be arranged before loading; live injection changes the process state under test. | A physical memory error must first occur in DRAM; connecting it to a particular model parameter depends on how data is placed and used. |
| Tests the effect of a known corruption. | Tests whether a particular hardware and system setup can produce and contain a disturbance error. |

This conceptual description intentionally omits attack instructions and hardware-specific access patterns. In particular, CDog's exact software-selected offsets must not be presented as Rowhammer-achievable addresses. A physical address, an operating-system virtual address, a process's model-tensor location and a byte offset in a GGUF file are different address spaces; translating between them is system- and implementation-dependent.

### Factors and defenses

Rowhammer susceptibility is not a universal property with one fixed threshold. It varies with DRAM generation and device, physical adjacency, cell characteristics, refresh timing, temperature and the memory controller's behavior. Error-correcting codes may correct or detect some patterns of memory errors, depending on the code and the number and arrangement of errors. Other mitigations aim to refresh rows at risk or otherwise limit disturbance. Mitigations and their effectiveness vary by platform; a software model-corruption experiment cannot evaluate them.

There are also other sources of bit changes. Radiation-induced single-event upsets, for example, are caused by energy deposited in a semiconductor and are not Rowhammer. A software-injected XOR flip models a changed bit's downstream effect, but not the physical process, rate or location distribution of either Rowhammer or radiation errors.

## How to describe this report's evidence

Use claims at the level the experiment supports:

- **Supported by CDog:** “We directly injected selected bit flips into a GGUF scratch copy or the controlled backend process and measured the model's response.”
- **Not established by CDog:** “Rowhammer produced these flips,” “these physical addresses are vulnerable,” or “a real attacker can reach these selected parameter bits.”
- **Separate research question:** whether Rowhammer or another physical fault mechanism can affect the relevant memory on a specific machine, and whether the affected bytes belong to model parameters in use.

This distinction also applies to papers that use software bit injection to study neural-network sensitivity: a successful model-level fault experiment is not automatically a successful DRAM attack. The attack mechanism, placement assumptions, hardware and evaluation target must be checked separately.

## External reading

1. **DRAM disturbance fundamentals:** Yoongu Kim et al., [“Flipping Bits in Memory Without Accessing Them: An Experimental Study of DRAM Disturbance Errors”](https://people.inf.ethz.ch/omutlu/pub/dram-row-hammer_isca14.pdf), ISCA 2014. The foundational experimental characterization of what became known as Rowhammer.
2. **Rowhammer survey:** [“Exploring the Horizon: A Comprehensive Survey of Rowhammer”](https://arxiv.org/abs/2310.06950), 2023. A broad map of Rowhammer attacks, defenses and research directions.
3. **Neural-network parameter sensitivity:** Adnan Siraj Rakin, Zhezhi He and Deliang Fan, [“Bit-Flip Attack: Crushing Neural Network with Progressive Bit Search”](https://arxiv.org/abs/1903.12269), 2019. Useful for the distinction between random flips and bit selection optimized for model impact; its model-level search results should not be confused with proof of physical bit placement.
4. **LLM model-integrity threat:** [“PrisonBreak: Jailbreaking Large Language Models with at Most Twenty-Five Targeted Bit-flips”](https://arxiv.org/abs/2412.07192), 2024. Studies targeted model-parameter changes in LLMs; review its threat model and assumptions before comparing it with CDog.
5. **Physical GPU DRAM and ML weights:** [“GPUHammer: Rowhammer Attacks on GPU Memories are Practical”](https://arxiv.org/abs/2507.08166), 2025. A specialized study of Rowhammer on GPU memory and effects on neural-network weights; it is not a general claim about all GPUs or the hardware used in CDog.

## References for this repository

- [Evidence and metrics](interpretation.md) records the project's scope and warns that software-selected flips do not demonstrate physical Rowhammer bit selection.
- [Attack selection and encodings](../sim/cdogsim/attacks/README.md), [write locations](../sim/cdogsim/where/README.md) and [run records](../sim/docs/results.md) document what the current framework does.
- The report's [Rowhammer theory section](../report/sections/2.%20bit_flip_attack/rowhammer_theory.tex) is currently a placeholder. This knowledge-base note is background and scope guidance; it does not claim that the report's Rowhammer theory or a Rowhammer experiment is complete.
