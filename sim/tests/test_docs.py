"""The README's parameter reference and the schema file are what `cdogsim docs` would write now."""
from cdogsim import config, docs


def test_readme_reference_is_up_to_date():
    readme = docs.README.read_text(encoding="utf-8")
    assert docs.readme_with(readme, docs.render()) == readme, "run `cdogsim docs`"


def test_schema_is_up_to_date():
    assert docs.SCHEMA.read_text(encoding="utf-8") == docs.schema(), "run `cdogsim docs`"


def test_every_parameter_has_a_description():
    for model in (config.Simulation, config.AttackSpec, config.Sweep, config.Profile, config.Llamacpp, config.Model,
                  config.HFSource, config.URLSource, config.Dataset):
        missing = [n for n, f in model.model_fields.items() if not f.description]
        assert not missing, f"{model.__name__}: {missing}"


def test_reference_lists_fields_and_blocks():
    text = docs.render()
    assert "| `attack.exercised_only` | `true` |" in text
    assert "**backend**: `llamacpp`" in text
