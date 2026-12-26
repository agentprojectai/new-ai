# Deep first-principles research pass

Status: theoretical brainstorming only. No new model was trained, no
iterative experiment was run, and no architecture or paradigm is promoted
here. Novelty is deliberately left unverified until the focused web-research
phase. External-benchmark success requires the protocol in
`research/DESIGN_SPACE.md` and an independently measured MiniCPM5-2B baseline.

## 1. The most important distinction

There are three different questions that are easy to conflate:

1. **Architecture search:** can evolution find a small graph that performs
   well on the current synthetic fitness environment?
2. **Learning-rule discovery:** can the rule by which a model learns from
   data itself improve, rather than only selecting weights and a fixed graph?
3. **Deployment engineering:** can a resulting model be quantized,
   distilled, or distributed so that it is fast and small on a phone?

The committed engine provides evidence about the first question. Its Stage-2
ontogeny code explicitly locks the evolved graph and changes the input/output
vocabulary for real-data training. It does not establish that the learning
rule itself was discovered. Quantization and distillation can improve the
third question without answering either of the first two.

A genuinely new paradigm must therefore be demonstrated at the level of
**general learning from raw data**, not merely at the level of a smaller
network or a better evolutionary search score.

## 2. What the current results actually support

The preserved r13–r16 artifacts support several narrow conclusions:

- Some evolved graphs are robust across fresh seeds on the synthetic fitness
  environment.
- Some graphs learn the small real-code corpus better than others under the
  recorded ontogeny conditions.
- The active paths of some champions are equivalent; in particular, the r16
  fresh-seed repeats exactly match isl7 repeats because their effective
  graphs are the same. Those repeats are not independent architectural
  evidence.

They do **not** establish general reasoning, cross-domain transfer,
MiniCPM5-2B superiority, or phone feasibility. Historical WEFT/MiniCPM
numbers elsewhere in the repository are not a substitute for the independent
baseline and reproducible raw-log requirement in the current research charter.

The engine also has a specific selection bias worth taking seriously:
`evo/fitness.py` scores a fixed mixture of synthetic tasks using loss drop,
learning slope, recall, and a small throughput term. `evo/evolve.py` archives
by parameter count and state/parameter ratio. That is useful exploration, but
it is not a direct measure of transfer to unseen environment families, and
its scalar fitness can hide tradeoffs among accuracy, latency, and memory.

## 3. A first-principles model of general learning

Let `e` denote an environment distribution over raw sequences. Training a
candidate learning rule `g` on `e` produces parameters or state
`theta_T^e`. A task-specific system can minimize loss on `e` while failing
on another environment. A general learner must do well on environments whose
rules were not used to select it.

A useful selection criterion is therefore not just training loss, but a
held-out-environment quantity such as

```
R_general(g) = E_{e in train, e' in unseen} L_{e'}(theta_T^e)
```

together with the resources required to obtain `theta_T^e` and to execute the
result. The exact estimator and weights must be fixed before experimentation;
the equation is a research criterion, not a claim that this estimator is
sufficient by itself.

This distinction has three consequences:

- **Synthetic tasks are allowed as an evolution environment, but not as the
  final judge.** Held-out synthetic environments can be used to select for
  transfer; external datasets remain the final evaluation.
- **A fixed graph selected on one mixture is not enough evidence.** The
  learning rule must be tested on unseen raw-data regimes and fresh seeds.
- **Resources are part of the hypothesis.** A more accurate model that needs
  more training compute, more inference work, or more resident memory is not
  automatically a win under the stated constraints.

## 4. Candidate paradigms, with their strongest objections

### P1. Cross-environment learning-rule evolution

**Hypothesis.** Evolve the state-transition/update law itself, and select it
by learning transfer to unseen environment families, rather than selecting
only a fixed graph on one task mixture.

A genome would describe a reusable transition law and a small set of
domain-general local operators. Each candidate would be trained on several
disjoint synthetic environment families, then evaluated on held-out
families and fresh seeds. The same general law would later be trained on raw
data without benchmark-specific code.

**Why it might matter.** The present engine can discover that an associative
memory helps its tasks, but it does not directly search for a law that learns
well across different kinds of structure. Transfer-first selection could
favor reusable dynamics instead of task-specific graph accidents.

**Strongest objection.** This is closely related to meta-learning, neural
architecture search, learned optimizers, and test-time training. It may be a
better search method rather than a new learning paradigm. The later web
audit must determine that before any novelty claim.

**Falsification.** Compare against a fixed-law control with the same data,
steps, seeds, and resource budget. Reject if held-out-environment transfer
does not improve, if the advantage disappears under fresh seeds, or if the
winning law depends on a task-specific operation.

**Priority.** Highest priority as a research methodology because it addresses
the observed selection problem directly. It has not been tested.

### P2. Learned executable compression without a fixed task ISA

**Hypothesis.** Discover a compact set of reusable transition programs and a
way to compose them from raw sequences, with prediction error and program
description/execution cost as domain-general objectives. The operator
alphabet itself must be learned; it must not contain hand-written sorting,
arithmetic, or benchmark-specific solvers.

**Why it might matter.** Explicit reusable programs could provide compact
state and cheap execution on algorithmic reasoning, potentially avoiding the
parameter and memory cost of a dense model.

**Strongest objection.** Raw next-token prediction may not provide enough
signal to discover general programs. Program search can be combinatorial,
and a hand-designed instruction set would undermine the requirement that
capabilities emerge from general learning. This candidate is substantially
more speculative than P1.

**Falsification.** Reject if programs cannot be induced from raw data within
the ARM64 CPU budget, if they require benchmark demonstrations or task-specific
code, or if a fixed general model matches them at equal data and compute.

**Priority.** Keep as a long-term hypothesis; do not start implementation or
iterative tests during the brainstorming phase.

### P3. Interventional latent-dynamics learning

**Hypothesis.** Learn latent state transitions that remain predictive under
generic, domain-independent transformations of raw sequences. The aim would
be to distinguish reusable structure from surface statistics.

**Why it might matter.** A state that supports prediction after controlled
perturbations may capture more transferable structure than a state optimized
only for the next token.

**Strongest objection.** This can reduce to ordinary data augmentation,
world-model learning, or causal representation learning. Transformations
chosen to make a benchmark look easier would be forbidden. Consistency
losses can also preserve the wrong invariant if a transformation changes the
target.

**Falsification.** Compare against the identical model with ordinary
augmentation and with shuffled controls at equal compute. Reject if the
interventional objective gives no transfer gain or if its benefit depends on
benchmark-tuned transformations.

**Priority.** Lower priority; requires a precise, non-task-specific
intervention design before any experiment.

### P4. Pareto learning across accuracy and physical resources

**Hypothesis.** Maintain a Pareto frontier over held-out transfer performance,
training compute, inference work, model bytes, state bytes, peak RSS, and
measured ARM latency instead of collapsing them into one fitness number.

**Why it might matter.** The current scalar fitness and two-axis archive can
select candidates that are good on synthetic tasks but poor at deployment.
A Pareto archive would make tradeoffs visible and prevent an accuracy gain
from silently buying an unacceptable memory or latency cost.

**Strongest objection.** This is search infrastructure, not by itself a new
learning paradigm. It also cannot manufacture a capability that the learning
rule does not possess.

**Falsification.** Reject the efficiency claim if no candidate Pareto-dominates
the appropriate fixed baseline under measured ARM64 conditions.

**Priority.** Required supporting methodology for P1 and for every later
candidate; not a standalone discovery claim.

### P5. Populations as a search substrate, not as a final agent

**Hypothesis.** Use independent populations to explore different update laws
and then distill a single general learner only after transfer validation.

**Why it might matter.** The available runners can provide diverse searches
that a single evolutionary trajectory cannot.

**Strongest objection.** Ensembles, federated learning, multi-agent learning,
and distillation are established families. A population is not a phone-sized
model unless the distilled single model itself passes the external and
resource tests.

**Falsification.** Reject if communication overhead or distillation removes
the transfer gain, or if the population cannot be reduced to one deployable
model.

**Priority.** Optional infrastructure only; no claim that cooperation is a
new paradigm.

## 5. Two feasibility walls that must not be hidden

### Knowledge is not created by a learning rule

A small model trained on a limited raw corpus may not contain the world
knowledge needed for MMLU-Redux or GSM8K, even if it learns reusable
reasoning dynamics. No architectural hypothesis can guarantee knowledge that
is absent from its training data. The final report must therefore show the
knowledge/transfer suites as well as reasoning suites, rather than declaring
success from a selective task average.

### Fixed-size state is not automatically fixed total memory

An O(1)-state recurrent model can still have a growing program library,
retrieval index, context cache, or agent workspace. Peak RSS and serialized
model size must include every component used at inference. A parameter-count
comparison alone is not a memory-efficiency result.

## 6. Research decision for this phase

Do not promote another architecture name. The immediate research questions
are:

1. Can a learning rule be selected for transfer to unseen environment
   families rather than only for performance on the current synthetic mix?
2. Does evolving that rule beat a fixed-law control at equal data, compute,
   and resources?
3. Does any resulting learner improve independently evaluated external
   reasoning tasks without unacceptable knowledge, speed, or memory costs?

If the answer to the first question is no, further graph mutations are unlikely
to solve the central problem. If the second is no, learning-rule evolution
should be rejected. If the third is no, no paradigm should be called successful.

After the brainstorming window, focused web research should audit prior art
for P1–P3 and independently verify MiniCPM5-2B's architecture, quantization,
and baseline behavior. Only then should a smallest falsifiable experiment be
pre-registered. No iterative test is authorized by this note.
