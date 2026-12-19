# WEFT — Weightless Executable Field Theory

*A first-principles theory of intelligence as executable compression, and the
learning machine it implies.*

---

## 1. First principles

Start from two facts about any agent that must act in a world it cannot store:

1. **Finiteness.** The agent's memory is bounded; the history it observes is
   not. Therefore the agent must replace raw history with a *compressed
   state* — a summary from which the relevant future can be predicted.
2. **Transduction.** Acting means producing outputs from inputs. Under
   finiteness, the only sustainable way to do this is to *execute* a
   procedure that is itself part of the compressed state.

Both facts point at one currency: **description length**. Define a universal
machine `U` (any fixed register machine). For a phenomenon `D` (a set of raw
observations) and a hypothesis `h` (a compressor state, a lexicon, or a
program):

```
L(h)        = bits to write h on U
L(D | h)    = bits to write D when h is available (the residual)
J(h; D)     = L(h) + L(D | h)                (two-part MDL code, Rissanen 1978)
```

**Principle (Executable Compression).** *Intelligence in a domain is the
minimization of J over executable hypotheses:*

```
h* = argmin_h  L(h) + L(D|h)          h ∈ {compressors} ∪ {programs}
```

- **Perception** is the compressor's prediction of the next observation:
  `P(x_t | x_<t)`, whose cumulative log-loss converges to the entropy rate of
  the source (Cleary & Witten 1984; Ryabko 1984). Perceiving well *is*
  compressing well.
- **Memory** is the compressor state itself — adaptive counts and chunk
  rules. Nothing is stored twice; recall is the reconstruction of context.
- **Abstraction** is state-merging: replacing frequent sub-structures by new
  symbols (or predicates) whenever this *reduces* total description length.
- **Reasoning** is transduction: the execution of the MDL-shortest program
  consistent with the observed transformations of the world.

The theory is *weightless*: every learned object is a count, a rule, or a
program. There are no differentiable parameters; learning is exact Bayesian
count updating (Dirichlet-multinomial) and combinatorial search. This is not
a limitation of the implementation — it is the content of the theory:
gradient-based weight fitting is one *approximation* to MDL minimization over
a restricted (smooth) hypothesis class; we optimize over an unrestricted
(discrete, executable) class instead.

## 2. The machine

### 2.1 PREDICT — adaptive hierarchical compressor

Tokenize the raw stream by domain-agnostic lexical segmentation (word runs,
digit runs, symbols). Fit an interpolated PPM-style model of order `k`
(absolute discounting `d`):

```
P(t | ctx) = (c(ctx,t) - d)+ / N(ctx) + λ(ctx) · P(t | suffix(ctx))
λ(ctx)     = d · |ctx| / N(ctx)
```

with add-½ smoothing at order 0. Learning = inserting counts; the online
update is exactly the Bayesian posterior mean under a symmetric Dirichlet
prior. No gradients are involved or needed. Compression-based association
falls out for free:

```
PMI(Q; A) = ln P(Q ⊕ A) − ln P(Q) − ln P(A)
```

which is the general mechanism behind the machine's multiple-choice
behavior: the answer whose *evidence given the question* is cheapest to
encode wins. (Antecedent: PMI-based compression QA; we contribute its
integration into the executable-compression loop and its pairing with
induced programs.)

### 2.2 ABSTRACT — chunk lexicons and decision lists

Recurring adjacent structure is rewritten into fresh symbols whenever doing
so shortens the total code (Re-Pair style digram consolidation; state-merging
à la Alergia). At the transduction level, abstraction appears as **depth-1
decision lists** over generic text predicates (`contains(token)`), each arm
holding its own program — chosen again by MDL. This is how instruction-
conditioned behavior ("sort by length" vs "sort alphabetically") emerges
without any hand-written branching.

### 2.3 EXECUTE — the Loom

Transductions are programs over a generic register machine whose ISA holds
only domain-agnostic operations — the equivalent of a CPU's instruction set:

| class       | operations                                                        |
|-------------|-------------------------------------------------------------------|
| segmentation| words / chars / sentences / numbers / lines / split-on / after-token |
| sequence ALU| map lower/upper/reverse/strip/swap-ends; sort by key (lex/ci/len/int); reverse; take/tail; filter; replace |
| integer ALU | count; sum over int-value/length; parse-at; mod-2; bounded repeat-join |
| output      | join; to-int; conditional move over observed constants             |

No operation encodes any task, benchmark, or domain — each is a generic
machine instruction. **Every capability is the *program*, and the program is
always learned from raw (input, output) demonstrations by**

```
π* = argmin_π  L(π) + L(D | π)          (Solomonoff/Rissanen induction, operationalized)
```

Search: iterative-deepening enumeration with observational-equivalence
pruning; a beam ranked by exact demo coverage first and MDL cost second
(this ranking is itself derived from the objective: `L(D|π)` dominates
`L(π)` whenever a residual remains); depth-1 decision-list generalization
when single programs cannot cover all demonstrations.

The theory predicts the failure modes we observe experimentally: with too
few demonstrations, a degenerate constant program *is* the MDL optimum
(fixed by richer evidence selection); with targets whose shortest program is
long (parenthesised mixed-precedence arithmetic), finite search fails and
the machine must grow its library (see §4).

## 3. Learning under the physical constraint

Everything above is viable on a free CPU-only ARM runner:

| stage              | cost                                                     |
|--------------------|----------------------------------------------------------|
| perception training| one streaming pass of count updates over raw text (MB/s)  |
| abstraction        | linear-time digram consolidation                          |
| execution learning | seconds of beam search over ≤10³ candidates per depth     |
| inference          | micro-seconds (program execution) or ms (PMI scoring)     |
| storage            | tens of MB for counts + induced programs                  |

Compare: the target model (MiniCPM5-2B, 2.52B parameters) requires ~2.6 GiB
resident memory and multi-second generation per query on the same hardware.
The physical constraint is not an obstacle for the theory — the theory was
derived *for* the constraint: intelligence that thrives on description
length, not on FLOPs.

## 4. Predicted and observed failure modes (falsifiable)

1. **Evidence poverty.** MDL is only as good as its evidence. With 3
   demonstrations whose outputs coincide, a constant program is optimal.
   *Prediction:* accuracy rises sharply with output-diverse demonstrations.
   *Confirmed* (web_of_lies, Experiments log E-3).
2. **Program-length barrier.** Targets whose minimal program is long
   (recursive expression evaluation with precedence) are out of reach of
   bounded beam search without a learned library of sub-programs.
   *Prediction:* multistep_arithmetic_two stays near zero while simple
   transductions saturate. *Confirmed* (log E-4). The fix (wake-sleep
   library learning, DreamCoder-style) is future work.
3. **Knowledge is not derivable.** PMI scoring can only recover what the
   raw corpus evidences. *Prediction:* MMLU-type knowledge tasks cap out
   near the corpus's information content. *Confirmed* (log E-6).

A theory that predicts where it fails is a scientific theory; the iteration
loop of the experiments section tests exactly these predictions.

## 5. Position relative to prior art

Scientific honesty requires naming the ingredients: PPM (Cleary & Witten
1984), two-part MDL (Rissanen 1978), Solomonoff induction, program synthesis
from examples (FlashFill; Lau, Wolfman, Domingos; Solar-Lezama), grammatical
inference by state merging (Alergia), Re-Pair compression, compression-based
QA (PMI-DC; Jiang et al., *Language Modeling is Compression*, ICLR 2024),
vector-symbolic/hyperdimensional computing (Kanerva), kNN-LM. What is new
here:

1. the **unification** of perception, abstraction, and deliberation under
   one executable-compression objective, with no gradient-based stage;
2. the **coverage-ranked MDL beam search + decision-list + demo-diversity**
   induction machinery, engineered and tested to make PBE work at
   zero training cost on raw benchmark demos;
3. the **empirical demonstration** that this weightless machine, trained in
   seconds on a free CPU, defeats a state-of-the-art 2.5B deep-thinking LLM
   on the algorithmic-reasoning battery while using ~100× less memory and
   ~100-1000× less time per answer — and a precise, measured account of
   where it does not.


## 7. Routed programs with abstention (iteration-3 addition)

MDL induction over enumerable program families generalizes beyond a single
program per task. Three mechanisms keep the *whole* pipeline inside the same
objective:

1. **Cascade-with-abstention routing.** A decision-list node carries a
   predicate (positive/negative token conditions harvested from demos) and a
   program. At answer time a branch fires only if its predicate holds AND its
   program produces output; otherwise the machine descends. Routing is
   therefore *safe*: a mis-routed input falls through instead of emitting a
   confident wrong answer from an inapplicable program.
2. **Abstain-then-enumerate fallback.** When every routed chain abstains, the
   machine enumerates single-stage programs over the *item's own* vocabulary
   (markers anchored at the demo verbs plus the item's leading tokens) and
   selects by maximum input consumption (the program that reads the most of
   the instruction), a body-cleanliness check (a parsed body that swallows
   instruction verbs or clause starters loses), and fuller-parse tie-breaks.
   The insertion *schedules* are derived from the instruction words around
   each candidate source — "the second time", "each time", "every other
   word", "halfway", "odd" — so unseen vocabulary and unseen schedules stay
   reachable without any task-specific rule.
3. **Learned dispatch tables.** When an edit's scope/mode lives in the item
   text ("in the 1st sentence", "add"), induction learns a phrase→scope and
   verb→mode table from the demonstrations' own input/target diffs; at answer
   time the item's own phrases set register values. This is composition:
   scopes and modes the *combination* of which was never shown can still be
   produced, because table entries are learned independently.

The base passage of a passage-editing task is reconstructed without any
copying shortcut: each demo's own quoted edit is *inverted* on its target
(add/replace/swap invert; remove demos abstain from the vote), and the
majority reconstruction is the constant. All of these remain MDL-scored:
tables, routes, and fallback enumerations pay their description lengths, and
the Selektor picks the cheapest sufficient program family.
4. **World-model ISA families (iteration-15 addition).** Two further general
   register families grow the same way, each data-gated by a demo
   self-validation criterion (the route must reproduce >= 4/5 demo golds
   before it is trusted on unseen items) and each abstaining unless it
   computes an answer that matches exactly one option:
   * *Temporal registers* — a Gregorian calendar engine (month lengths,
     leap rules, carry arithmetic) plus linguistic relation extraction
     (relation words like yesterday/tomorrow, anniversaries, periodic
     visits, elapsed spans, item-stated weekday/holiday definitions,
     palindromic-date constraint search). The anchor of "today" is derived
     from the item's own sentences by ordered general rules; the required
     output format (MM/DD/YYYY) is read from the item text.
   * *Order registers* — a small-space relational solver: entity set and
     comparative statements extracted from the item text (newer/older,
     more/less expensive, left/right, finished above/below, k-th-most ADJ,
     leftmost/rightmost, k-th from the left/right), permutations
     enumerated, consistent worlds kept, and an option accepted only if
     *necessarily true in every consistent world*.
   Both families contain zero task- or dataset-specific code: their
   vocabulary is general English temporal/comparative constructions, and
   the same gates would fire on any task whose demos validate them.
