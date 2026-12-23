---
name: python-testing
description: How to write and run tests for Python code in the workspace. Use it whenever you create or change a Python module and have to prove that it works.
---

# Python testing

Tests are how you find out whether code works, so write them before you say that it does. A claim without a green test run is a guess.

## Where tests live

1. Put the tests next to the code in files named `test_<module>.py`. A module `slugify.py` gets `test_slugify.py` in the same folder.
2. If the project already has a `tests/` folder, follow that layout instead and keep the same file naming.
3. One test file per module. Do not collect tests for several modules in one file.
4. Import the code the way a user would, `from slugify import slugify`. Never copy code into the test file.

## How to name a test

Name each test after the behavior it checks, as a short sentence in snake case.

- `test_empty_cart_costs_nothing` tells the reader what broke.
- `test_strips_accents_from_letters` tells the reader what the code promises.
- `test_1`, `test_slugify` and `test_works` tell the reader nothing.

When a test fails, its name is the first line anyone reads. It should explain the failure without opening the file.

## What to cover

Every public function gets at least three kinds of tests.

1. **The normal case.** A typical input and the output a user expects.
2. **Edge cases.** Inputs at the border of what the function accepts. Pick the ones that fit the function.
   - empty input such as `""`, `[]` or `{}`
   - zero, negative numbers and very large numbers
   - a single element where the code expects many
   - whitespace only, leading or trailing whitespace
   - non ASCII text such as accents, umlauts or emoji
   - a missing key or a missing file
   - duplicates, where the code assumes unique values
3. **The failure case.** An input that must raise an error. Check the exact exception type with `pytest.raises`, so a wrong error does not pass by accident.

Add one test for every bug you fix, written before the fix. It fails first, then passes, which proves the fix works and keeps the bug from coming back.

## How to write a test

Keep each test to three steps, separated by a blank line.

```python
def test_joins_words_with_hyphens():
    title = "Hello World"

    result = slugify(title)

    assert result == "hello-world"
```

1. Arrange the input.
2. Act by calling the code once.
3. Assert the result.

One behavior per test. If a test needs the word "and" in its name, split it.

Compare exact values. `assert result == "hello-world"` finds bugs, `assert result` does not.

## Useful pytest features

Use these instead of writing loops or helpers yourself.

- **Many inputs, one behavior.** `@pytest.mark.parametrize` runs the same test for a table of inputs and expected outputs. Each row is reported separately.

  ```python
  @pytest.mark.parametrize("title, expected", [
      ("Hello World", "hello-world"),
      ("  padded  ", "padded"),
      ("Crème Brûlée", "creme-brulee"),
  ])
  def test_turns_titles_into_slugs(title, expected):
      assert slugify(title) == expected
  ```

- **Expected errors.** `with pytest.raises(TypeError):` around the call. Add `match="..."` when the message matters.
- **Files.** The `tmp_path` fixture gives each test its own empty folder. Never write into the project folder from a test.
- **Environment and time.** `monkeypatch` replaces environment variables, functions or attributes for one test and restores them afterwards.
- **Shared setup.** A fixture in the test file, or in `conftest.py` when several test files need it. Keep fixtures small. A reader should understand a test without hunting for its setup.

## What a test must never do

- Call the network, a real database or a paid API. Replace them with `monkeypatch` or a small fake.
- Sleep or depend on the current time. Pass the time in or patch it.
- Depend on another test running first. Every test must pass on its own and in any order.
- Test private helpers directly. Test the public function and let it exercise the helpers.
- Print instead of assert. Output nobody checks proves nothing.

## How to run the tests

1. Run `python -m pytest -q` from the folder that holds the code and the tests.
2. If pytest is missing, install it once with `pip install pytest`, then run again.
3. While fixing one failure, `python -m pytest -q -x` stops at the first failure and `-k <name>` runs only matching tests.
4. Finish with one full run of all tests without `-x` or `-k`. That run is the one you report.

## When a test fails

1. Read the first failure only. Later failures are often caused by the first one.
2. Read the assertion line pytest prints. It shows the expected value and the actual value side by side.
3. Decide whether the code or the test is wrong. A test that expects the wrong thing is a bug in the test. Fix the test then and say so.
4. Fix that one problem and run again. Do not change several things at once, or you will not know which change helped.
5. Never delete or skip a failing test to get a green run. Never loosen an assertion until it passes. If a test cannot pass yet, leave it failing and list it as an open point.
6. After three attempts on the same failure, stop and explain what you tried instead of guessing further.

## How to report

- Report the pass and fail counts of the last full run, copied from the pytest output, for example `5 passed in 0.02s`.
- Never report counts from memory or from an earlier run.
- If any test fails or was not run, say which one and why.
