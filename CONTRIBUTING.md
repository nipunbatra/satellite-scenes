# Making the next version

1. Pick the worst fault: look at the render beside a real scene, then at the known faults of the last version.
2. Put the change behind the version flag (`if V>=0.6:`), so that every earlier version can still be made.
3. Render: `python src/port.py 0.6 - 16 wide` and `python src/fields.py 0.6 1 12` (then seed 2).
4. Score: `python src/ladder.py`. It fits the sensor on the tuning scenes and scores on both sets.
5. Add an entry to `CHANGELOG.md`, with what became worse.

Rules:
- Do not fit or design against the test scenes (`REAL[...]['test']` in `src/score.py`). The present ones were seen while the rules were written, so add new places before claiming progress.
- Do not follow the number alone. A change that lowers the distance but looks worse is a regression.
- Before trusting a small gain, compare it with the spread between seeds.
