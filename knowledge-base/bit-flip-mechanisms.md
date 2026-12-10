# Bit flips: representation, software injection and Rowhammer

[Knowledge base](README.md) | [Q4_K sensitivity results](q4k-sensitivity.md) | [Evidence and metrics](interpretation.md)

This note explains what a bit flip means, how the controlled software changes in this project differ from software-triggered hardware faults in DRAM, and what claims the report can support. CDog's experiments directly select and toggle bits in model data. They do not use Rowhammer or demonstrate that software-triggered memory accesses can induce the same changes.

## What is a bit flip?

Digital memory stores data as bits, each represented as either 0 or 1. A bit flip toggles one stored bit: 0 becomes 1, or 1 becomes 0. If a byte is represented by bits \(b_7 \ldots b_0\), toggling bit \(k\) uses the [exclusive-OR operation](https://www.geeksforgeeks.org/c/toggling-bits-in-c/):

```text
new_byte = old_byte XOR (1 shifted left by k)
```

Only bit \(k\) changes. The other bits in the byte retain their values. Repeating the same toggle restores the original byte. This is different from **setting** a bit, which forces it to 1 regardless of its previous value, or **clearing** a bit, which forces it to 0.

The toggle is simple. The meaning of the changed bit depends on how the surrounding bytes are interpreted. A byte offset is a position in a file or memory region. A bit index is a position within that byte. Neither alone identifies a semantic model parameter. Interpreting the location also requires the model's tensor layout and data encoding.

## Toggling bits in C

The basic XOR-mask method is described in [1]. For an unsigned integer, XOR with a mask toggles every bit set in that mask and leaves every other bit unchanged. To toggle bit `position`, build a one-bit mask with a left shift:

```c
unsigned int value = 29u;
unsigned int position = 2u;
unsigned int mask = 1u << position;
value ^= mask;
```

Bit positions are zero-based: position 0 is the least-significant bit. Before shifting, ensure `position` is less than the width of the unsigned type. An out-of-range shift is undefined behavior in C. Use an unsigned left operand such as `1u`, and choose a type wide enough for the value being modified. In particular, avoid relying on `1 << position` for high positions because `1` has signed type `int`. See [Microsoft's C bitwise shift documentation](https://learn.microsoft.com/en-us/cpp/c-language/bitwise-shift-operators?view=msvc-180) for the shift rules.

To toggle several positions at once, OR their one-bit masks together, then XOR once:

```c
unsigned int mask = (1u << 0) | (1u << 2) | (1u << 3);
value ^= mask;
```

The position and range checks still apply to every shift. If one-bit masks are combined with XOR, duplicate positions cancel in pairs. When combined with OR as above, duplicates have no additional effect.

The XOR of one fixed-width integer with a mask takes constant time, O(1), and constant additional space, O(1). Building a mask from `m` positions takes O(m). This is distinct from the O(1) toggle operation itself. This C idiom illustrates the mask operation used to describe a software-selected bit flip, but it does not by itself establish how a model file is encoded or how a DRAM hardware fault occurs.

**[1]** GeeksforGeeks, “[Toggling bits in C](https://www.geeksforgeeks.org/c/toggling-bits-in-c/),” last updated 10 July 2024. The C safety notes and complexity distinction above are clarifications for this knowledge-base entry.

## Why the affected model value depends on its encoding

Model parameters are stored in tensors using a numerical representation. A flip can change one weight, a shared scale, or another field that influences multiple weights:

- In IEEE-style binary floating-point values, bits encode a sign, exponent and fraction (often called the mantissa). A fraction-bit change alters the represented significand. An exponent change can alter magnitude substantially. A sign-bit change reverses the sign of a finite value. The impact depends on the bit position and the value before the flip. Special values such as infinity and NaN need separate consideration. See [NVIDIA's IEEE 754 representation overview](https://docs.nvidia.com/cuda/floating-point/).
- Quantized formats pack low-bit-width weights and associated scales/minima into blocks. A flip in a packed quantized value may alter one small integer weight. A flip in a shared scale can change the dequantized values of an entire block. Therefore, a single storage-bit change does not always mean a single model weight changes by the same amount. For the formats examined here, see the [project's Q4_K and Q8_0 field descriptions](../sim/cdogsim/attacks/README.md).
- The same bit index can have different meanings in different formats, fields or positions. A finding about one model and format should not be generalized to another without examining its encoding.

The project's [attack documentation](../sim/cdogsim/attacks/README.md) describes the Q4_K and Q8_0 fields it targets. Its [Q4_K sensitivity notes](q4k-sensitivity.md) report measurements for particular fields, bits and tensor roles. The sampling design is not a model-wide random-flip probability.

## Software-injected flips in this project

CDog separates **choosing a bit** from **changing it**:

1. An attack block selects a tensor, byte offset and bit index. The random attack samples from eligible tensor bits, with larger tensors contributing more candidate bits. Targeted attacks select specified numeric fields and bit positions. The selection is reproducible for a given condition and seed ([selection documentation](../sim/cdogsim/attacks/README.md), [random selection implementation](../sim/cdogsim/attacks/random_bits.py)).
2. A `where` block applies that selection. In file mode, it modifies a worker's scratch copy of the GGUF, not the pristine model. In live mode, the controlled test harness changes the already-running backend's memory. The underlying toggle is an XOR of the selected byte with a one-bit mask ([write-location documentation](../sim/cdogsim/where/README.md), [file implementation](../sim/cdogsim/where/file.py), [live implementation](../sim/cdogsim/where/live.py)).
3. The simulation loads or evaluates the altered state, records the configured measures and a flip manifest, then restores the original data so the next condition starts clean ([method documentation](../sim/cdogsim/methods/README.md), [result records](../sim/docs/results.md)).

See the project documentation for [attack selection](../sim/cdogsim/attacks/README.md), [file and live modes](../sim/cdogsim/where/README.md), [the flip-measure-restore method](../sim/cdogsim/methods/README.md), and [run records](../sim/docs/results.md). The actual implementation is in [file mode](../sim/cdogsim/where/file.py) and [live mode](../sim/cdogsim/where/live.py).

This is **fault injection by software**: the experimenter controls which bit is toggled, and can record its exact location and original and changed byte values. It is useful for measuring consequences of specified corruptions, such as output-distribution shifts, accuracy changes or crashes. It does not measure how likely a given bit is to fail naturally, nor whether software-triggered Rowhammer can reach it. The live-memory mode is an experiment against the project's own controlled backend process. It is not evidence that an unprivileged external process can modify arbitrary memory.

Other non-Rowhammer mechanisms exist, including accidental soft errors, hardware fault-injection equipment and software fault-injection frameworks. They differ in how the error is produced, what locations can be reached, and whether the experimenter knows the exact fault. For an example of software injection used to study radiation-induced upsets, see [NASA's BITFLIPS technical note](https://ntrs.nasa.gov/citations/20080048158). Results should name the mechanism rather than treating all bit-flip experiments as equivalent.

### Attack mechanism, bit-selection strategy and model knowledge

These are separate dimensions and should not be described as three equivalent physical mechanisms:

- **Mechanism** describes how the stored value changes. Examples include a direct software write using an XOR mask or a software-triggered hardware fault in DRAM, such as Rowhammer.
- **Selection strategy** describes how the bit is chosen. Random selection is a useful baseline. Targeted searches choose bits expected to cause a specified model-level effect. Gradient-guided progressive bit search is one published white-box example ([Rakin et al.](https://arxiv.org/abs/1903.12269)).
- **Knowledge and access** describe what the experimenter knows about, and can access in, the target. A white-box search assumes access to model internals such as weights and gradients. A black-box or transfer-based study may instead analyze a separate copy or sufficiently similar surrogate model, then evaluate whether the selected changes transfer to the runtime target. That does not imply knowledge of the target's inner workings, and transfer is an assumption to test rather than a guaranteed outcome.

Random, targeted white-box, and black-box/transfer-based evaluations are therefore useful experiment categories, but they do not by themselves identify how a bit was changed in hardware or software. State the selection strategy, model-knowledge assumptions, and write/fault mechanism separately. CDog's software-selected flips are controlled fault-injection experiments. They should not be described as black-box Rowhammer attacks unless those additional access and transfer assumptions are actually evaluated.

XOR is the bitwise operation used to toggle a selected bit. It is not, on its own, a distinct attack mechanism. The privilege required to change a target depends on the route used to reach it. For example, the route may require permission to modify a file or operating-system authorization to access another process's memory. Executing an XOR instruction does not grant access to protected model data. There is no general privilege level that applies to all XOR-based flips.

## Rowhammer: software-triggered DRAM hardware fault

DRAM stores data as electrical charge in memory cells. Cells are organized into rows, and accessing a row involves activating its wordline. Software-generated memory accesses can cause charge loss in nearby cells. If a cell's stored value crosses the sensing threshold before it is refreshed, its read value can differ from what was written. This is a DRAM error known as a Rowhammer bit flip. Kim et al. describe the mechanism and original experiments in [Sections 2-4](https://people.inf.ethz.ch/omutlu/pub/dram-row-hammer_isca14.pdf).

The important distinction is causal:

| Controlled software injection | Software-triggered Rowhammer fault |
|---|---|
| Software intentionally toggles a selected bit in a test artifact or controlled process. | Software-generated memory accesses can trigger a hardware error in DRAM. The error can occur accidentally or be induced deliberately. |
| The experiment can specify and log the exact target bit. | Which cells are vulnerable and which value changes depend on the DRAM device, physical placement, data, refresh behavior and mitigations. |
| A direct model-file edit can be arranged before loading. Live injection changes the process state under test. | A DRAM hardware error must first occur. Connecting it to a particular model parameter depends on how data is placed and used. |
| Tests the effect of a known corruption. | Tests whether a particular software, hardware, and system setup can trigger and contain a DRAM error. |

This conceptual description intentionally omits attack instructions and hardware-specific access patterns. In particular, CDog's exact software-selected offsets must not be presented as Rowhammer-achievable addresses. A DRAM address, an operating-system virtual address, a process's model-tensor location and a byte offset in a GGUF file are different address spaces. Translating between them is system- and implementation-dependent. For an example of mapping challenges in a specific GPU setup, see [GPUHammer](https://arxiv.org/abs/2507.08166).

### Factors and defenses

Rowhammer susceptibility is not a universal property with one fixed threshold. It varies with DRAM generation and device, cell adjacency, cell characteristics, refresh timing, temperature and the memory controller's behavior. Error-correcting codes may correct or detect some patterns of memory errors, depending on the code and the number and arrangement of errors. Other mitigations aim to refresh rows at risk or otherwise limit charge loss. Research has proposed multiple countermeasures. Later work has reported limitations or bypasses for particular designs and configurations. These findings do not show that all such measures are ineffective. See [Kim et al.](https://people.inf.ethz.ch/omutlu/pub/dram-row-hammer_isca14.pdf) for characterization and proposed defenses, and the [Rowhammer survey](https://arxiv.org/abs/2310.06950) for a wider overview. Mitigations and their effectiveness vary by platform. A software model-corruption experiment cannot evaluate them.

There are also other sources of bit changes. Radiation-induced single-event upsets, for example, are caused by energy deposited in a semiconductor and are not Rowhammer ([NASA BITFLIPS technical note](https://ntrs.nasa.gov/citations/20080048158)). A software-injected XOR flip models a changed bit's downstream effect, but not the physical process, rate or location distribution of either Rowhammer or radiation errors.

## How to describe this report's evidence

Use claims at the level the experiment supports:

- **Supported by CDog:** “We directly injected selected bit flips into a GGUF scratch copy or the controlled backend process and measured the model's response.”
- **Not established by CDog:** “Rowhammer produced these flips,” “these physical addresses are vulnerable,” or “a real attacker can reach these selected parameter bits.”
- **Separate research question:** whether Rowhammer or another physical fault mechanism can affect the relevant memory on a specific machine, and whether the affected bytes belong to model parameters in use.

This distinction also applies to papers that use software bit injection to study neural-network sensitivity: a successful model-level fault experiment is not automatically a successful DRAM attack. The attack mechanism, placement assumptions, hardware and evaluation target must be checked separately.

## External reading

1. **Rowhammer DRAM fault fundamentals:** Yoongu Kim et al., [“Flipping Bits in Memory Without Accessing Them: An Experimental Study of DRAM Disturbance Errors”](https://people.inf.ethz.ch/omutlu/pub/dram-row-hammer_isca14.pdf), ISCA 2014. The foundational experimental characterization of what became known as Rowhammer.
2. **Rowhammer survey:** [“Exploring the Horizon: A Comprehensive Survey of Rowhammer”](https://arxiv.org/abs/2310.06950), 2023. A broad map of Rowhammer attacks, defenses and research directions.
3. **Neural-network parameter sensitivity:** Adnan Siraj Rakin, Zhezhi He and Deliang Fan, [“Bit-Flip Attack: Crushing Neural Network with Progressive Bit Search”](https://arxiv.org/abs/1903.12269), 2019. Useful for the distinction between random flips and bit selection optimized for model impact. Its model-level search results should not be confused with proof of physical bit placement.
4. **LLM model-integrity threat:** [“PrisonBreak: Jailbreaking Large Language Models with Fewer Than Twenty-Five Targeted Bit-flips”](https://arxiv.org/html/2412.07192v1), 2024, version 1. Its threat model assumes white-box knowledge of the target model and its parameters (§3), so it should not be cited as a black-box or transfer-based experiment. The paper evaluates selected flips on language models and uses Rowhammer simulations across DRAM profiles (§1). These are research results, not a documented real-world incident.
5. **GPU DRAM and ML weights:** [“GPUHammer: Rowhammer Attacks on GPU Memories are Practical”](https://arxiv.org/abs/2507.08166), 2025. This is a specialized study of Rowhammer on GPU memory and effects on neural-network weights. It is not a general claim about all GPUs or the hardware used in CDog.
6. **Radiation errors and software fault injection:** NASA, [“Injecting Artificial Memory Errors Into a Running Computer Program”](https://ntrs.nasa.gov/citations/20080048158). Describes a tool for injecting simulated single-event upsets to evaluate fault tolerance.
7. **Floating-point representation:** NVIDIA, [“Floating Point and IEEE 754”](https://docs.nvidia.com/cuda/floating-point/). Explains binary floating-point sign, exponent, fraction and special values.
8. **C shift rules:** Microsoft, [“Bitwise Shift Operators”](https://learn.microsoft.com/en-us/cpp/c-language/bitwise-shift-operators?view=msvc-180). Documents shift behavior and invalid shift counts in C.

## References for this repository

- [Evidence and metrics](interpretation.md) records the project's scope and warns that software-selected flips do not demonstrate physical Rowhammer bit selection.
- [Attack selection and encodings](../sim/cdogsim/attacks/README.md), [write locations](../sim/cdogsim/where/README.md) and [run records](../sim/docs/results.md) document what the current framework does.
- The report's [bit-flip attack section](../report/sections/2.%20bit_flip_attack/_header.tex) now summarizes Rowhammer, XOR-mask injection, BFA selection strategies, and detection methods. It is a literature-based overview. It does not claim that CDog has performed a Rowhammer experiment or reproduced the cited defenses.
