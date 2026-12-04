# Undervisited Radar — breakout forecaster

An offline program for the make.fun bounty "Undervisited Radar: Rank the
Next Roblox Breakout". It reads one snapshot of game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 total visits judged likeliest to
pass 100,000 visits within the 30 days after the snapshot.

## How it works

A breakout needs roughly 2,500+ extra visits a day sustained for 30 days,
so the program looks for growth that can last:

- **Features per game** — recent visit levels, log-slopes over the first
  and second week, growth shape and consistency, favorites share and
  session length (staying power), age, and damped-growth projections of
  the 30 days ahead (recent growth decaying with 5/10/20-day half-lives).
- **Two fitted models** — a logistic regression for the breakout
  probability and a ridge regression on log(final visits), fitted on the
  12 public practice snapshots. Their within-snapshot percentile ranks
  are summed and the top 10 games of the blend are the answer.
- **Week-kind check** — when the established games (25,000+ visits) are
  collectively sagging, the week is judged one where nothing breaks out
  and the answer is the empty list, the only answer that scores then.

Validation on the practice snapshots was leave-one-snapshot-out with the
official checker formula: mean score 0.570 across the 12 weeks (quiet
0.14–0.37, normal 0.34–0.40, viral 0.48–0.86, no-breakout 1.00), against
0.27–0.30 for the best single-signal rankings.

## Running

Node.js 22, no dependencies:

```sh
node main.ts   # reads /input/*.in, writes /output/*.out
```

`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override the two folders.
The program is deterministic: two runs write identical bytes.

## License

MIT — see `LICENSE`.
