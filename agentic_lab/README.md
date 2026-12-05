# Agentic ML Lab

A durable experiment agent for model evaluation. It builds a dependency graph,
executes allowlisted tools, critiques observed results, conditionally repairs an
incomplete evaluation, and verifies the outcome. SQLite records progress so a
process restart does not discard completed steps or reset the call budget.

This first working slice is policy-driven. There is no LLM planner, natural-language
understanding, paid model call, general shell tool, network browsing or autonomous
publishing. Those capabilities are not implied by the word agentic. The aim is a
complex evaluation system built on a tested execution core rather than a pretend
chatbot wrapped around a loop. Code style is deliberately informal at the owner's
request; state transitions and failure behavior are tested.

## Run

From the parent repository root with Python 3.10+ and NumPy installed:

```bash
python -m pip install -e ".[training]"
python -m unittest discover -s tests -v
python -m agentic_lab.demo --manifest examples/rgb_dataset/manifest.json --output artifacts/agent-run --slice-calls 2
python -m agentic_lab.demo --manifest examples/rgb_dataset/manifest.json --output artifacts/agent-run
```

The first command slice pauses after training and the deliberately short decode.
The second resumes, critiques truncation, repairs the evaluation, and finalizes.
Repeating the second command returns stored completion without new tool calls.
`run.sqlite`, `run.sqlite.lock`, `model.npz` and `status.json` live under the output
directory and are ignored by Git. No body/camera records are used by this project.

Read [the system walkthrough](SYSTEM_EXPLAINED.md), [roadmap](ROADMAP.md), and
[development log](DEVELOPMENT_LOG.md). Code and authored synthetic examples use
the parent repository's MIT license. Development is AI-assisted.
