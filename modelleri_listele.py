from foundry_local_sdk import Configuration, FoundryLocalManager

config = Configuration(app_name="KozWood_AI")
FoundryLocalManager.initialize(config)
manager = FoundryLocalManager.instance

print("\n--- SİSTEMDEKİ TÜM MODELLER ---")
for model in manager.catalog.list_models():
    print(getattr(model, 'id', str(model)))