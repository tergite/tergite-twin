# A test suite on the twin

`t1.py` is the code under test: a T1 measurement that would run on a real cluster as it is. `test_t1.py` runs it on
twins, so it can check what no test on hardware can: that the T1 it finds is the chip's true one, and that a drive
cabled to the wrong output is reported, not fitted.

```shell
uv run pytest examples/pytest_suite
```
