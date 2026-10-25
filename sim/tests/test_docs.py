"""The generated READMEs and the schema file are what `cdogsim docs` would write now."""
from cdogsim import config, docs, registry


def test_generated_files_are_up_to_date():
    assert not docs.stale(), "run `cdogsim docs`"


def test_every_parameter_has_a_description():
    for model in (config.Simulation, config.AttackSpec, config.Sweep, config.Profile, config.Llamacpp, config.Model,
                  config.HFSource, config.URLSource, config.Dataset):
        missing = [n for n, f in model.model_fields.items() if not f.description]
        assert not missing, f"{model.__name__}: {missing}"


def test_one_reference_per_block_folder():
    refs = docs.references()
    for kind in registry.KINDS:
        assert docs.PACKAGE / registry.PACKAGES[kind] / "README.md" in refs


def test_references_list_fields_and_blocks():
    assert "| `attack.exercised_only` | `true` |" in docs.simulation_reference()
    assert "### `llamacpp`" in docs.block_reference("backend")
    assert "### `random_bits`" in docs.block_reference("attack")
