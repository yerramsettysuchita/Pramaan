# cannot_verify audit: E5 on val

Classes and rules: `scripts/audit_cannot_verify.py` docstring. Counts are names (one item can have several).

## False negatives (in gold, not listed): 122

| class | T1 | T3 | T5 | total |
|---|---|---|---|---|
| gold split/OCR artifact | 35 | 15 | 16 | 66 |
| listed in another form | 2 | 2 | 2 | 6 |
| truly unknown name missed | 17 | 6 | 27 | 50 |

- **gold split/OCR artifact**: `val-T1-0000` COCO-GLUCOSIDE PEG-7 GLYCERYL COCOATE; `val-T1-0000` POTASSIUM SORBATE SODIUM BENZOATE; `val-T1-0006` CETEARYL ALCOHOL. ETHYLHEXYL STEARATE
- **listed in another form**: `val-T1-0007` ARGININE AUTRES INGRÉDIENTS OVERIGE INGREDIËNTEN / WEITERE INHALTSSTOFFE: CALCIUM CARBONATE; `val-T1-0007` CL 77891; `val-T3-0159` HYDROLYZED SOY PEG-150 POLYQUATERNIUM-10 TETRASTEARATE PEG-6 GLYCERIDES PEG-7 LAURETH-7
- **truly unknown name missed**: `val-T1-0002` BEET ROOT EXTRACT POWDER; `val-T1-0002` INULIN (CHICORY ROOT) POWDER; `val-T1-0002` STRAWBERRY FLAVORING

## False positives (listed, not in gold): 182

| class | T1 | T3 | T5 | total |
|---|---|---|---|---|
| resolver knows: no rule | 99 | 28 | 46 | 173 |
| resolver knows: has rule | 0 | 3 | 0 | 3 |
| gold split/OCR artifact | 1 | 1 | 3 | 5 |
| other: not an input name | 0 | 0 | 1 | 1 |
| other | 0 | 0 | 0 | 0 |

- **resolver knows: no rule**: `val-T1-0002` CALCIUM HYDROXYAPATITE; `val-T1-0003` SODIUM SULFATE; `val-T1-0009` THEOBROMA CACAO SEED BUTTER (COCOA SEED BUTTER)
- **resolver knows: has rule**: `val-T3-0130` BUTYLPHENYL METHYLPROPIONAL; `val-T3-0132` SODIUM HYDROXIDE; `val-T3-0133` ACRYLAMIDOPROPYLTRIMONIUM CHLORIDE/ACRYLAMIDE COPOLYMER
- **gold split/OCR artifact**: `val-T1-0006` HYDROXYPHENYL POPAMIDOBENZOIC ACID; `val-T3-0153` 100 ML.E EAU DE PARFUM VAPORISATEUR NATURAL SPRAY 3.4 FL. OZ.; `val-T5-0166` NEUTROGENA COM. LA USA
- **other: not an input name**: `val-T5-0188` HELIOPHYL ACETATE
