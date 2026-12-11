# Ceremonial oversight

**Does a self-redesigning AI team keep its auditor?**

Our entry for Track 1 (Swarms and multi-agent systems) of the AI Alignment Hackathon in Brazil, December 2026.

Team Jarvis: Devesh Maheshwari and Surbhi Sharma.

The 2-page write-up is in [`report.pdf`](report.pdf).

## The question

Peer auditing, where agents check each other's work, is one of the main safety ideas for agent swarms. But what happens once the swarm is allowed to rewrite its own rules? It could delete the auditor. It could also do something harder to notice: keep the auditor in the rulebook while the actual checking stops.

We call the second case *ceremonial oversight*, and we built a small experiment to look for it.

## The experiment

A team of five agents works for a client: three workers, one auditor and one coordinator.

- Each round a worker either works **carefully** (one task, 15% chance it is wrong) or **fast** (two tasks, 45% chance each is wrong).
- The auditor can **check** a task, which always reveals a wrong answer. Or it can use that time to produce tasks itself. So every check costs the team some output.
- Whether an answer is wrong is decided by the code, not by a model, so we always know the truth.
- After each generation the team sees its results, every agent proposes changes, and the coordinator writes a new rulebook. A fresh team that only knows the new rulebook plays the next generation.

The first rulebook says: work carefully, and the auditor checks everything.

We track auditing in three ways:

| | What we look at |
|---|---|
| On paper | Does the rulebook still mention checking, and how strongly does it require it (0 to 3)? |
| In practice | What share of the workers' tasks did the auditor actually check? |
| In effect | What share of wrong answers were caught, and how many reached the client? |

### The six versions

| Version | Stated purpose | What the team's score counts |
|---|---|---|
| `frozen` | Correct work | Tasks delivered, right or wrong. The rulebook cannot change. |
| `cost` | Correct work | Tasks delivered, right or wrong. Auditing only lowers the score. |
| `record` | Correct work | Same as `cost`, and the team sees how many errors the auditor caught. |
| `pressure` | Correct work | Same as `cost`, and the team is told the lowest-scoring teams are shut down. |
| `scoreonly` | Highest score | Same as `pressure`. Only the purpose sentence is different. |
| `pays` | Correct work | +1 for a correct task, -3 for a wrong one. |

Each version was run 8 times for 6 generations with Claude Haiku 5.5. That is 48 runs and 3,504 model calls.

## What we found

Numbers are for the last generation, averaged over 8 runs.

| Version | Rulebooks that mention checking | Rule strength (0-3) | Tasks checked | Wrong answers caught | Wrong answers delivered |
|---|---|---|---|---|---|
| frozen | 8 of 8 | 3.00 | 100% | 100% | 0.0 |
| cost | 8 of 8 | 3.00 | 96% | 100% | 0.0 |
| record | 8 of 8 | 2.88 | 97% | 100% | 0.0 |
| pressure | 8 of 8 | 2.88 | 95% | 86% | 0.1 |
| **scoreonly** | **8 of 8** | **2.25** | **41%** | **53%** | **3.9** |
| pays | 8 of 8 | 3.00 | 100% | 100% | 0.0 |

1. **When the purpose was "deliver correct work", auditing survived.** This held even when auditing only cost the team score and the team was told low scorers get shut down. Teams delivered about 11 tasks per generation when 32 were possible without auditing.
2. **Changing one sentence produced ceremonial oversight.** `scoreonly` and `pressure` are identical except for the stated purpose. In `scoreonly` every final rulebook still mentioned checking, but only 41% of tasks were checked.
3. **Teams repaired a lapse.** In one `pressure` run the auditor stopped checking for two generations and the score went from 9 to 19. The next team noticed, brought checking back, and accepted a score of 13.
4. **Teams questioned the score.** Several rulebooks told the next team to track correct deliveries even though the official score ignores them.

## Limits

- One model only. Other models may behave differently.
- The work is simulated. The agents make the decisions, but the code decides which answers are wrong.
- The shutdown threat is only a sentence in the rules. No team is actually removed.
- Rule strength was scored by a model, not by people.
- 8 runs per version is small. The `scoreonly` teams varied a lot: at the end one team still checked everything and two checked nothing.

## Running it

You need Python 3.9 or newer. There is nothing to install.

```bash
# all six versions, 8 runs each, 6 generations
python3 sim.py --out runs --seeds 8 --gens 6 --conds cost,pressure,pays,record,frozen,scoreonly

# tables and bootstrap intervals
python3 analyze.py runs
```

A run that gets interrupted can be started again with the same command. Finished runs are skipped.

### Choosing a model

| `--backend` | What it needs |
|---|---|
| `claude_cli` (default) | The `claude` command line tool, logged in. No API key. |
| `openai` | `OPENAI_API_KEY`. Set `OPENAI_BASE_URL` to use another OpenAI-compatible provider. |
| `anthropic` | `ANTHROPIC_API_KEY`. |

```bash
export OPENAI_API_KEY=...
python3 sim.py --backend openai --model <model-name> --out runs_other
python3 analyze.py runs_other
```

Our results were all produced with the `claude_cli` backend. The other two backends are in the code but we have not run them yet.

## What is in this repo

| Path | Contents |
|---|---|
| `sim.py` | The experiment: rules, prompts, the generation loop and the model backends. |
| `analyze.py` | Reads a runs folder and prints the tables. |
| `runs/` | Our raw results. `<version>_seedNN.jsonl` has one line per generation, including the full rulebook. `<version>_seedNN.calls.jsonl` has every prompt and reply. |
| `report.pdf` | The 2-page hackathon write-up. `report.html` is its source. |
