# Error analysis -- baseline (test split)

- Test images: 450; errors: 336; accuracy: 0.2533
- Top-3 accuracy: 0.5067

## Most confident errors

- `42925721.jpg`: true **tomato** -> predicted **sunflower** (p=0.969)
- `351463846.jpg`: true **rapeseed** -> predicted **sunflower** (p=0.921)
- `30933606.jpg`: true **cabbage** -> predicted **sunflower** (p=0.892)
- `59782494.jpg`: true **sorghum** -> predicted **sunflower** (p=0.760)
- `261140550.jpg`: true **potato** -> predicted **pea** (p=0.652)
- `383542185.jpg`: true **cucumber** -> predicted **sunflower** (p=0.622)
