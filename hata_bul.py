from foundry_local_sdk import Configuration, FoundryLocalManager

config = Configuration(app_name="KozWood_AI")
FoundryLocalManager.initialize(config)
catalog = FoundryLocalManager.instance.catalog

print("\n--- KATALOG NESNESİ İÇİNDEKİ KOMUTLAR ---")
print([attr for attr in dir(catalog) if not attr.startswith('_')])