# Test your code

On the twin a test knows the right answer: the chip's own value. Write the code under test against a
`qblox_instruments.Cluster`, and give it the twin's cluster in the test.

```{literalinclude} ../../examples/pytest_suite/test_t1.py
:pyobject: test_t1_is_the_chips
:lines: 2-
```

Test the mistakes too. Here the drive is cabled to another output than the compiler was told:

```{literalinclude} ../../examples/pytest_suite/test_t1.py
:pyobject: test_a_drive_cabled_to_the_wrong_output_is_reported
```

## Keep tests steady and fast

- **Seed the twin**, and allow for the noise of a finite number of shots in what you assert.
- **Close the instruments** after each test, as qcodes refuses a second one of the same name:

  ```{literalinclude} ../../examples/pytest_suite/test_t1.py
  :pyobject: close_instruments
  ```

- **Sweep fewer points.** Time grows with the pulses and readings that differ, not with how long the schedule would last
  on hardware.
- **Wait long enough between shots.** Transmons relax by themselves, so a reset of less than about five T1 leaves them
  partly excited.

The {source}`whole suite <examples/pytest_suite>` takes a few seconds.
