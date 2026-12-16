# Designing tools for LLMs

TFM Toolkit helps LLMs decide how to use a tabular foundation model, execute
that decision and explain what its result supports. A tool owns one user
decision. It can expose several calls if the LLM needs to inspect data before
making that decision.

Use the four checks below for admission. A proposal answers them as a design,
with acceptance cases. An implementation answers them with a runnable
contract and observed results. Keep the answers in the tool README, close to
the callable, and summarize the evidence in the PR.

| Check | Where it belongs | What passes |
| --- | --- | --- |
| TFM redesign | Tool README, 2–4 sentences | Name the closest library or workflow and the concrete TFM-specific decision the agent would have to assemble. Say what the tool makes controllable. |
| Call judgment | Callable description and runtime inspection | State when to call, when a default path is suitable, and what to check first. The agent can get the required facts without guessing. |
| Meaning and execution | Argument and return schemas, plus one success and one recovery example | The inputs express the decision. The result says what happened, under which scope, and what claim it supports. Outputs that another tool consumes identify the run or data needed by that tool. |
| Evidence | README acceptance table and PR | Show what the LLM could see, the expected and observed next action, and the correct reading of the result. Compare to the closest practical interface for claims of better LLM use. |

Tool descriptions own stable routing rules. A host or an inspection call owns
facts about the current data and backend. The input schema owns the agent's
choices. The result owns facts about this execution. Keep only information that
helps the agent choose, act, recover or interpret.

## Acceptance cases

Write the expected behavior before implementing the example. Include a
positive case, a nearby case for the default path, and a case with a missing
fact. Include an interpretation case when a valid result could support an
overstated claim, and a handoff case when another tool must reuse the result.

Replay cases against the public callable to verify the contract. To measure
agent behavior, give the same LLM, task, underlying data and call budget to the
existing and proposed interfaces. Record model/version, prompts, available
state, tool schemas, calls and final answer. Score route choice, argument
correctness and interpretation separately. A fixture replay exercises the
interface; an observed LLM trace measures agent behavior. Use separate model
experiments for prediction quality and execution cost.

## Review practice

Start review by running through a real user request. Ask the proposer to show
what the agent sees at the point it must make the decision. If the facts are
available but routing is ambiguous, revise the description and cases. If a fact
is unavailable, add discovery or validation. If an intended choice cannot be
expressed, revise the inputs. If the result gets overinterpreted, make its
reference conditions and supported claim explicit in the result.

Keep provider calls in backend adapters. Put tool-specific decisions with the
tool and extract shared interfaces after a second concrete caller exposes the
common requirements. Link unresolved assumptions in the proposal and keep
claims at the level of the observed evidence.

## Reference implementation

[Per-Query Context Selection](../src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
demonstrates the full path. The existing workflow combines nearest-neighbor
search with the prediction API. The tool exposes the choice between all
eligible history and query-specific history, and its result identifies the
applied context relative to the host's snapshot. The acceptance cases cover
both routes, unverified eligibility, and budgets above the available rows.
