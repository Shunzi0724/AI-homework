# Error analysis -- mobilenet_v2 (test split)

- Test images: 450; errors: 100; accuracy: 0.7778
- Top-3 accuracy: 0.9311

## Most confident errors

- `74738379.jpg`: true **rapeseed** -> predicted **cabbage** (p=0.998)
- `188146166.jpg`: true **peanut** -> predicted **rice** (p=0.962)
- `155367339.jpg`: true **cabbage** -> predicted **rapeseed** (p=0.959)
- `195867593.jpg`: true **sorghum** -> predicted **sunflower** (p=0.931)
- `265522561.jpg`: true **cucumber** -> predicted **corn** (p=0.897)
- `27810189.jpg`: true **tomato** -> predicted **sunflower** (p=0.868)
