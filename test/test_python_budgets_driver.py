"""The normal gate must fail closed when Rust budgets disappear or are ignored."""
import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))  # the driver imports the environment owner beside it
SPEC = importlib.util.spec_from_file_location('python_budgets', SCRIPTS / 'test_python_budgets.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)
NAMES = ('entry_budget::explicit_export_queries_missing_only_when_needed',
         'entry_budget::fill_into_allocates_only_the_numpy_borrow',
         'entry_budget::no_override_constructor_takes_one_snapshot')


def test_driver_accepts_all_required_tests():
    DRIVER.check_discovered('\n'.join(f'{name}: test' for name in NAMES))
    DRIVER.check_executed('\n'.join(f'test {name} ... ok' for name in NAMES), set(NAMES))


@pytest.mark.parametrize('listing', ['', f'{NAMES[0]}: test',
                                     '\n'.join(f'{n}: benchmark' for n in NAMES)])
def test_driver_rejects_missing_tests(listing):
    with pytest.raises(RuntimeError, match='required'):
        DRIVER.check_discovered(listing)


@pytest.mark.parametrize('status', ['ignored', 'FAILED', ''])
def test_driver_rejects_ignored_failed_and_zero_execution(status):
    output = '\n'.join(f'test {name} ... {status}' for name in NAMES)
    with pytest.raises(RuntimeError, match='required'):
        DRIVER.check_executed(output, set(NAMES))


@pytest.mark.parametrize('execution', [
    'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored',
    '\n'.join(f'test {name} ... ignored' for name in NAMES),
])
def test_driver_main_rejects_silent_success(monkeypatch, tmp_path, execution):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DRIVER, 'interpreter_environment', lambda: {})
    monkeypatch.setattr(DRIVER, 'build', lambda *_: 'cargo-test-executable')
    outputs = iter(['\n'.join(f'{name}: test' for name in NAMES), execution])
    monkeypatch.setattr(DRIVER, 'run', lambda *a, **k: next(outputs))
    with pytest.raises(RuntimeError, match='required'):
        DRIVER.main()


def test_embed_link_arguments_apply_only_to_final_test(monkeypatch, tmp_path):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    calls = []
    monkeypatch.setattr(DRIVER, 'run_child', lambda *a, **k: None)
    def capture(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == 'cargo':
            return '{"reason":"compiler-artifact","executable":"test-binary"}'
        return '-I/include' if '--includes' in command else '-lpython-test'
    monkeypatch.setattr(DRIVER, 'run', capture)
    env = {'RUSTFLAGS': '-C debuginfo=1', 'CARGO_ENCODED_RUSTFLAGS': '-C\x1fopt-level=1'}
    inherited = env.copy()
    assert DRIVER.build(env, tmp_path) == 'test-binary'
    command, options = calls[-1]
    assert {key: env[key] for key in inherited} == inherited
    assert command[:2] == ['cargo', 'rustc']
    assert '--profile' in command and command[command.index('--profile') + 1] == 'test'
    assert '--lib' in command
    final = command[command.index('--') + 1:]
    assert any(arg.endswith('.o') for arg in final)
    assert 'link-arg=-lpython-test' in final
    assert options['owned'] is env


def test_driver_runs_every_discovered_binding_unit_test(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CARGO_TARGET_DIR', 'custom-target')
    monkeypatch.setattr(DRIVER, 'interpreter_environment', lambda: {})
    names = (*NAMES, 'numpy_export::tests::a_shape_is_admitted_while_its_bytes_fit_numpy')

    def build(_, target):
        assert target == tmp_path.resolve() / 'custom-target'
        assert target.is_dir()
        return 'cargo-test-executable'

    monkeypatch.setattr(DRIVER, 'build', build)

    def run(command, **_):
        assert 'entry_budget::' not in command
        if '--list' in command:
            return '\n'.join(f'{name}: test' for name in names)
        return '\n'.join(f'test {name} ... ok' for name in names)

    monkeypatch.setattr(DRIVER, 'run', run)
    DRIVER.main()
