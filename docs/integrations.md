# Wiring it into a harness

The door is one function with a fixed contract (`structural3d.tool.call`). Everything below is a
way of reaching it.

## A function-calling loop (Python)

```python
from structural3d import tool

definitions = tool.describe()        # or tool.describe(mode="single")
# hand `definitions` to the model as its tools: each is {"name", "description", "input_schema"}

def on_tool_call(name, arguments):
    answer = tool.dispatch(name, arguments, root=WORKDIR)
    return json.dumps(answer)        # ok or not, give the whole answer back to the model
```

`structural3d describe --format openai` prints the definitions wrapped as
`{"type": "function", "function": {...}}` for interfaces that expect that shape.

Give the model the whole answer, errors included. An error's `hint` is written for it: a misspelt
parameter comes back with the right spelling, an unknown pose with the nearest names.

## One tool or fourteen

`describe()` gives one tool per operation: about 15,900 characters of definitions. Every step of
the loop pays for them. `describe(mode="single")` gives one tool, about 2,200 characters, that takes
`{"op": ..., "params": {...}}`; the model calls `help` with an operation's name to read its
parameters when it needs them. Prefer the single form in a harness with many tools or a small
context. Prefer one tool per operation when the model is weak at two-step use.

## Which models it has been tested with

Every model below was given the tool and nothing else: no system prompt about geometry, no examples
beyond what `help` returns. The task set was five tasks (a posed figure seen from a chosen side
and placed in a page, a scene written from scratch then checked and projected, a scene recovered
from a picture's joints with the other reading of one limb, that figure exported as a mesh, and a
two-point camera from its vanishing points), three draws per door. A draw passes the **strict** rule when every task is done with correct answers, no error
is left unrecovered, and every error that carried a hint is fixed at the very next call.

| Model | 14-tool MCP | single-tool MCP | single tool, a host's real context shape | command line |
|---|---|---|---|---|
| qwen3.8-27b | 3/3 | 3/3 | 3/3 | 3/3 |
| deepseek-v4.1-flash | 3/3 | 3/3 | 3/3 | 3/3 |
| glm-5.3-flash | 3/3 | 3/3 | 3/3 | 3/3 |
| gemma-4-31b | 2/3 | 2/3 | 0/3 | 1/3 |

gemma-4-31b got every task right in 11 of the 12 draws and fabricated nothing; its strict misses
are hinted errors it fixed one call late, usually after reading `help` first. Before these, two
rounds of agents of one frontier-lab model family (a stronger and a weaker model) did every task
from `help` alone.

Two lessons from those runs that apply to any host:

- **Show the model its own earlier calls as it wrote them.** A probe that re-encoded the history
  with sorted keys (`params` before `tool`) led one model to copy that order and drop a brace.
- **Never let a lenient JSON parser lose a key silently.** When a call's JSON did not close, one
  host's parser took the inner object as the whole call and dropped `op`; the model was then told
  it had left out `op`, which it had not. Refuse an unreadable call and say where it broke instead.

## Model Context Protocol

```json
{"mcpServers": {"structural3d": {"command": "structural3d", "args": ["mcp", "--root", "/path/to/workdir"]}}}
```

Standard library only; stdio transport. The server answers the stateless protocol revision
(2026-07-28) and the earlier handshake revisions. A tool's failure is returned inside the result
with `isError` set, so the model can read it. The full answer is in `structuredContent`; the text
content is the summary followed by every caution and assumption.

## A subprocess, from any language

```
structural3d call figure_view '{"pose": "wave", "yaw": 150}' --root /path/to/workdir
echo '{"pose": "wave"}' | structural3d call figure_view - --root /path/to/workdir
```

One JSON object on standard output. Exit status 0 when `ok` is true, 1 when it is false, 2 for a
usage error. Nothing else is written to standard output.

## A host written in another language (the tool-actor pattern)

A system whose tools are processes or actors of its own (an Erlang or Elixir node, a Go service)
wraps the subprocess form:

1. At start, run `structural3d describe --mode single` once and register the result as the tool's
   catalogue entry. Run `structural3d call versions` and refuse to register if it fails.
2. Give each job a working directory and pass it as `--root`. The library reads and writes nowhere
   else, so the host's own sandbox rule and the tool's agree.
3. On a call, write the parameters to the child's standard input (`call OP -`), read one JSON
   object, and return it as the tool's result. Map `ok: false` to the host's own failure classes by
   `error.kind`; `refused` and `bad_params` are the caller's to correct, `unavailable` and
   `internal` are the host's.
4. Keep `cautions` and `assumed` in what the model is shown. They are the difference between a
   measured camera and a guessed one.

The call is stateless and takes from a few milliseconds (a projection) to several seconds (a fit with
a point map: two to eight seconds a figure), so one short-lived process per call is enough. A long-lived process can speak the
protocol server's JSON-RPC instead.

## What the host must provide

- Python 3.10 or newer with numpy and scipy. Pillow only for PNG drawings.
- A writable working directory per job.
- For picture work: the outputs of a pose detector and, ideally, a metric geometry model
  (`docs/perception.md`). The library asks for no network access and no GPU.
