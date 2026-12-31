"""New models are dense/FlexOlmo presets; existing legacy specs stay intact."""
import json
import pytest
import config
import architecture

def test_operator_defaults_and_preset_catalog(tmp_path,monkeypatch):
    state=tmp_path/"state";state.mkdir()
    for name,value in {"STATE":state,"CONFIG":state/"config.json","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,name,value)
    assert config.load()["training"]==config.operator_default_training()
    assert all(not config.resolve_training(preset=name)["experts"] for name in config.PRESETS)
    assert all(row["topology"]=="dense" or row["id"]=="flexolmo-coordinated" or not row["trainable"]
               for ident,(_,spec) in architecture.profiles().items() for row in [{**architecture.plan(spec),"id":ident,"topology":spec["topology"]}])
    legacy=config.default_training()
    historical_hash=config.arch_hash(legacy)
    assert historical_hash=="8723b32e483f8449ee44397d3e3748bc4bba5e81118c3c5501a4ab5772506ab7"
    cfg=config.defaults();cfg["training"]=legacy
    config.save(cfg)
    assert config.load()["training"]==config.validate_training(legacy)
    assert config.arch_hash(config.load()["training"])==historical_hash
    # Old schema-2 partial training config must not inherit new dense defaults.
    partial={"schema_version":2,"training":{"preset":"default","model":{"d_model":256}}}
    config.CONFIG.write_text(json.dumps(partial))
    assert config.arch_hash(config.load()["training"])==historical_hash

    config.PRESETS_DIR.mkdir()
    old=config.PRESETS_DIR/"old-native.json"
    old.write_text(json.dumps({"training":legacy}))
    assert "old-native" not in config.list_presets()
    with pytest.raises(ValueError,match="retired"):
        config.resolve_training(preset="old-native")
    assert old.is_file()

    # FlexOlmo is a different layer-MoE architecture, not a retired native
    # T/E preset. Existing specialist recipes remain selectable.
    _,flex=architecture.profiles()["flexolmo-coordinated"]
    (config.PRESETS_DIR/"flex-custom.json").write_text(json.dumps({"training":{"model":flex["model"],"tokenizer":flex["tokenizer"],"experts":flex["experts"]}}))
    assert "flex-custom" in config.list_presets()
    assert config.resolve_training(preset="flex-custom")["model"]["arch_type"]=="flexolmo"
