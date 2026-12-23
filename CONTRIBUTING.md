# Making the next version

1. Pick the worst fault: look at the render beside a real scene, then at the known faults of the last version.
2. Put the change behind the version flag (`if V>=0.7:`), so that every earlier version can still be made.
3. Render: `PSEED=1 python src/port.py 0.7 - 16 wide` and `python src/fields.py 0.7 1 12`, then seeds 2 and 3.
4. Score: `python src/ladder.py`. It fits the sensor on the tuning scenes and scores on all sets.
5. Add an entry to `CHANGELOG.md`, with what became worse.

Rules:
- Do not fit or design against the test scenes (`test` and `unseen` in `src/score.py`). Commit the generator first, then fetch new real places, then score. Savannah and Iowa have now been seen, so 0.7 needs new ones.
- Do not follow the number alone. A change that lowers the distance but looks worse is a regression.
- Before trusting a small gain, compare it with the spread between seeds.
