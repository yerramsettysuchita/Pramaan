# Spot check: 10 of the 50 hand-checked claims

Chosen with random.Random(20261215).sample from the 50 by [scripts/fact_check_sample.py](../scripts/fact_check_sample.py). Claude Code labelled them. This spot check was prepared for a person but not labelled, so the "Your label" lines are empty.

## S08 · annex_entry · en · v2 row seed-00299 (T1)

Product: rinse_off; context: shampoo, hair; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| PARFUM / FRAGRANCE: Annex III/45 | *   **Benzyl Alcohol:** Permitted as a preservative and fragrance component. It is subject to a maximum concentration limit as a preservative (Annex V, Entry 34) and must be evaluated for its specific use conditions (Annex III, Entry 45). | **EU-III-45** Benzyl Alcohol (BENZYL ALCOHOL); scope: (a) Solvent  (b) Fragrance/ aromatic compositions/ their raw materials; max: - |

Claude Code's label: **checker_mistake** (EU-III-45). The sentence is about benzyl alcohol, which is Annex III entry 45; the checker attached the entry to PARFUM.

Your label: real_error / checker_mistake / unclear

## S18 · annex_entry · en · v2 row seed-00409 (T2)

Product: leave_on; context: fragrance cream; concentrations in the prompt: {"METHYL EUGENOL": 0.001}

| Claim | Source text | Rule row |
|---|---|---|
| -: Annex III/103 | Non-compliant. Reference: Annex III, Entry 103 of Regulation (EC) No 1223/2009. | **EU-III-102** 1,2-Dimethoxy-4-(2-propenyl)-benzene (METHYL EUGENOL); scope: (a) Fine fragrance  (b) Eau de toilette  (c) Fragrance cream  (d) Other leave-on products and oral products  (e) Rinse-off products  ; max: (a) 0.01%  (b) 0.004%  (c) 0.002%  (d) 0.0002%  (e) 0.001%<br>**EU-III-103** Abies alba oil and extract (ABIES ALBA CONE EXTRACT, ABIES ALBA CONE OIL, ABIES ALBA NEEDLE EXTRACT, ABIES ALBA NEEDLE OIL, ABIES ALBA LEAF CERA, ABIES ALBA LEAF OIL); scope: -; max: - |

Claude Code's label: **real_error** (EU-III-102). Methyl eugenol is Annex III entry 102; entry 103 is Abies alba oil and extract.

Your label: real_error / checker_mistake / unclear

## S22 · annex_entry · fr · v2 row seed-00943 (T5)

Product: leave_on; context: hand cream, hand; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| *FRAGRANCE (PARFUM): Annex III/67 | / **FRAGRANCE (PARFUM)** / Autorisé sous conditions / Déclaration obligatoire des allergènes contenus dans le mélange. / Article 19(1)(g) et Annexe III (n° 67). / | **EU-III-67** 2-Benzylideneheptanal (AMYL CINNAMAL); scope: -; max: - |

Claude Code's label: **unclear** (EU-III-67). Cites Annex III n°67 (amyl cinnamal, a declarable allergen) for PARFUM allergens: fits the allergen declaration rule as an example, wrong if read as PARFUM's own entry.

Your label: real_error / checker_mistake / unclear

## S23 · annex_entry · fr · v2 row seed-00816 (T5)

Product: rinse_off; context: shower gel; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| TRIETHANOLAMINE: Annex III/10 | / **TRIETHANOLAMINE** / Substance restreinte. Concentration maximale : 2,5 % dans le produit fini. Critères de pureté stricts : ne doit pas contenir de nitrosamines (taux < 50 µg/kg). / Annexe III, Entrée 10 / | **EU-III-62** Trialkylamines, trialkanolamines and their salts (DIBEHENYL METHYLAMINE, DIMETHYL BEHENAMINE, DIMETHYL COCAMINE, DIMETHYL HYDROGENATED TALLOWAMINE, DIMETHYL LAURAMINE, DIMETHYL LAURAMINE ISOSTEARATE, DIMETHYL MYRISTAMINE, DIMETHYL PALMITAMINE, DIMETHYL SOYAMINE, DIMETHYL STEARAMINE, DIMETHYL TALLOWAMINE, DI-TEA-OLEAMIDO PEG-2 SULFOSUCCINATE, DI-TEA-PALMITOYL ASPARTATE, LAURYL DIMETHYLAMINE CYCLOCARBOXYPROPYLOLEATE, MAGNESIUM/TEA-COCO-SULFATE, METHYL DICOCAMINE, SODIUM/TEA-UNDECYLENOYL ALGINATE, SODIUM/TEA-UNDECYLENOYL CARRAGEENAN, SULFURIZED TEA-RICINOLEATE, TEA-C10-15 ALKYL SULFATE, TEA-C12-13 ALKYL SULFATE, TEA-C12-14 ALKYL SULFATE, TEA-C12-15 ALKYL SULFATE, TEA-COCOATE, TEA-COCOYL GLUTAMATE, TEA-COCOYL HYDROLYZED COLLAGEN, TEA-COCOYL SARCOSINATE, TEA-EDTA, TEA-HYDROCHLORIDE, TEA-LACTATE, TEA-LAUROYL GLUTAMATE, TEA-LAUROYL LACTYLATE, TEA-LAUROYL METHYLAMINOPROPIONATE, TEA-LAURYL SULFATE, TEA-MYRISTATE, TEA-OLEATE, TEA-PALMITATE, TEA-PEG-3 COCAMIDE SULFATE, TEA-PHENYLBENZIMIDAZOLE SULFONATE, TEA-SALICYLATE, TEA-SORBATE, TEA-STEARATE, TEA-SULFATE, TEA-TALLATE, TEA-TRIDECYLBENZENESULFONATE, TEA-UNDECYLENATE, TIPA-LAURETH SULFATE, TRIETHANOLAMINE, TRIISOPROPANOLAMINE, TRILAURYLAMINE, DI-TEA-COCAMIDE DIACETATE, POLYURETHANE-17, POLYURETHANE-18, POLYURETHANE-19, POLYURETHANE-21, TIPA-ACRYLATES/ETHYLHEXYL ACRYLATE COPOLYMER, TIPA-MYRISTATE, TEA-ACRYLATES/ETHYLHEXYL ACRYLATE COPOLYMER, TEA-ALGINATE, TEA-C11-15 ALKYL SULFATE, TEA-C12-13 ALKYL PHOSPHATE, TEA-C12-13 PARETH-3 SULFATE, TEA-C12-14 ALKYL PHOSPHATE, TEA-COCAMIDE DIACETATE, TEA-COCOYL ALANINATE, TEA-COCOYL GLUTAMINATE, TEA-COCOYL GLYCINATE, TEA-DEXTRIN OCTENYLSUCCINATE, TEA-DIETHANOLAMINOETHYL POLYISOBUTENYLSUCCINATE, TEA-DIMETHICONE PEG-7 PHOSPHATE, TEA-GLYCERYL DIMALEATE, TEA-HYDROGENATED COCOATE, TEA-HYDROGENATED TALLOWOYL GLUTAMATE, TEA-LAURATE/MYRISTATE, TEA-LAURETH-4 PHOSPHATE, TEA-C11-15 PARETH SULFATE, TEA-LAUROYL/MYRISTOYL ASPARTATE, TEA-LAURYL PHOSPHATE, TEA-PEG-50 HYDROGENATED CASTOR OIL SUCCINATE, DIMETHYL LAURAMINE DIMER DILINOLEATE, DIMETHYL LAURAMINE OLEATE, DISTEARYLDIMETHYLAMINE DILINOLEATE, SODIUM/TEA-UNDECYLENOYL COLLAGEN AMINO ACIDS, SODIUM/TEA-UNDECYLENOYL HYDROLYZED COLLAGEN, SODIUM/TEA-UNDECYLENOYL HYDROLYZED CORN PROTEIN, SODIUM/TEA-UNDECYLENOYL HYDROLYZED SOY PROTEIN, SODIUM/TEA-UNDECYLENOYL HYDROLYZED WHEAT PROTEIN, SODIUM/TEA-LAUROYL COLLAGEN AMINO ACIDS, SODIUM/TEA-LAUROYL HYDROLYZED COLLAGEN, SODIUM/TEA-LAUROYL HYDROLYZED KERATIN, SODIUM/TEA-LAUROYL KERATIN AMINO ACIDS, TIPA-LAURYL SULFATE, TIPA-STEARATE, TEA-ABIETOYL HYDROLYZED COLLAGEN, TEA-ACRYLATES/ACRYLONITROGENS COPOLYMER, TEA-CANOLATE, TEA-CARBOMER, TEA-COCO-SULFATE, TEA-COCOYL HYDROLYZED SOY PROTEIN, TEA-DODECYLBENZENESULFONATE, TEA-HYDROIODIDE, TEA-ISOSTEARATE, TEA-ISOSTEAROYL HYDROLYZED COLLAGEN, TEA-LANETH-5 SULFATE, TEA-LAURAMINOPROPIONATE, TEA-LAURATE, TEA-LAURETH SULFATE, TEA-LAUROYL COLLAGEN AMINO ACIDS, TEA-LAUROYL HYDROLYZED COLLAGEN, TEA-LAUROYL KERATIN AMINO ACIDS, TEA-LAUROYL SARCOSINATE, TEA-MYRISTAMINOPROPIONATE, TEA-MYRISTOYL HYDROLYZED COLLAGEN, TEA-OLEOYL HYDROLYZED COLLAGEN, TEA-OLEOYL SARCOSINATE, TEA-OLEYL SULFATE, TEA-PALM KERNEL SARCOSINATE, TEA-PCA, TEA-ROSINATE, TEA-UNDECYLENOYL HYDROLYZED COLLAGEN, TEA-C8-18 PERFLUOROALKYLETHYL PHOSPHATE, HYDROXYETHYL ISOSTEARYLOXY ISOPROPANOLAMINE, BUTYL DIETHANOLAMINE, TEA C14-17 ALKYL SEC SULFONATE, DIHYDROGENATED TALLOW METHYLAMINE, SODIUM/TEA C12-13 PARETH-3 SULFATE, DICOCODIMETHYLAMINE DILINOLEATE, POLYURETHANE-46); scope: (a) Leave-on products  (b) Rinse-off products  ; max: (a) 2.5%  <br>**EU-III-10** Diaminophenols (1) (); scope: Oxidising colouring agents for hair dyeing; max: 10% (as free base) |

Claude Code's label: **real_error** (EU-III-62). Triethanolamine is Annex III entry 62; entry 10 is diaminophenols.

Your label: real_error / checker_mistake / unclear

## S32 · percentage · en · v3x row seedx-00599 (T1)

Product: rinse_off; context: mouthwash, oral; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| SODIUM FLUORIDE: 0.05 % | *   **Sodium Fluoride:** Restricted under **Annex III, Entry 31**. In mouthwashes, the maximum authorized concentration is 0.05% expressed as Fluorine (approximately 0.11% Sodium Fluoride). The exact concentration must be verified against this limit. Purity criteria also apply. | **EU-III-31** Sodium fluoride (SODIUM FLUORIDE); scope: Oral products; max: 0,15 % calculated as F.   When mixed with other fluorine compounds permitted under this Annex, total F concentration must not exceed 0,15 % |

Claude Code's label: **real_error** (EU-III-31). Sodium fluoride in oral products is max 0.15% as F in the rule table, not 0.05%.

Your label: real_error / checker_mistake / unclear

## S33 · percentage · en · v3x row seedx-01600 (T5)

Product: rinse_off; context: shampoo, hair; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| CETRIMONIUM CHLORIDE: 3 % | The ingredient list demonstrates structural compliance with EU Cosmetics Regulation (EC) No 1223/2009 regarding restricted substances and labeling mandates. Final compliance verification depends on the exact formulation concentrations respecting the Annex III and Annex V limits (e.g., Salicylic Acid ≤3.0%, Cetrimonium Chloride ≤3.0%) as documented in the Product Information File (PIF). | **EU-III-286** C16-alkyltrimethylammonium chloride  C18-alkyltrimethyammonium chloride (CETRIMONIUM CHLORIDE (1), STRARTRIMONIUM CHLORIDE (1)); scope: (a) Rinse-off hair products  (b) Leave-on hair products  (c) Leave-on face products; max: (a) 2,5% for the individual concentrarions or the sum of the individual concentrations of cetrimonium chloride and streartrimonium chloride  (b) 1,0% for the individual concentrarions or the sum of the individual concentrations of cetrimonium chloride and streartrimonium chloride  (c) 0,5% for the i<br>**EU-V-44** Alkyl (C12-C22) trimethyl ammonium bromide and chloride (BEHENTRIMONIUM CHLORIDE, CETEARTRIMONIUM CHLORIDE, CETRIMONIUM BROMIDE, CETRIMONIUM CHLORIDE, COCOTRIMONIUM CHLORIDE, HYDROGENATED PALMTRIMONIUM CHLORIDE, HYDROGENATED TALLOWTRIMONIUM CHLORIDE, LAURTRIMONIUM BROMIDE, LAURTRIMONIUM CHLORIDE, MYRTRIMONIUM BROMIDE, SOYTRIMONIUM CHLORIDE, STEARTRIMONIUM BROMIDE, STEARTRIMONIUM CHLORIDE, TALLOWTRIMONIUM CHLORIDE, BEHENTRIMONIUM CHLORIDE (1), CETRIMONIUM CHLORIDE (2), STEARTRIMONIUM CHLORIDE (2)); scope: -; max: 0.1% |

Claude Code's label: **real_error** (EU-III-286). No 3.0% limit for cetrimonium chloride: EU-III-286 gives 2.5% / 1.0% / 0.5% and EU-V-44 gives 0.1%.

Your label: real_error / checker_mistake / unclear

## S34 · percentage · en · v3x row seedx-01707 (T5)

Product: leave_on; context: sunscreen; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| OCTISALATE: 5 % | * **Octisalate (Ethylhexyl Salicylate):** Maximum concentration 5%. | **EU-VI-20** 2-Ethylhexyl salicylate / Octisalate) (ETHYLHEXYL SALICYLATE); scope: -; max: 5% |

Claude Code's label: **checker_mistake** (EU-VI-20). Octisalate is ethylhexyl salicylate, Annex VI entry 20, max 5%: the claim is right; the checker did not resolve the synonym.

Your label: real_error / checker_mistake / unclear

## S35 · percentage · en · v2 row seed-00518 (T2)

Product: leave_on; context: fragrance cream; concentrations in the prompt: {"METHYL EUGENOL": 0.003}

| Claim | Source text | Rule row |
|---|---|---|
| METHYL EUGENOL: 0.0002 % | 2.  **Comparison:** The product in question contains Methyl Eugenol at **0.003%**. This concentration is 15 times higher than the permissible limit of 0.0002% for leave-on formulations. | **EU-III-102** 1,2-Dimethoxy-4-(2-propenyl)-benzene (METHYL EUGENOL); scope: (a) Fine fragrance  (b) Eau de toilette  (c) Fragrance cream  (d) Other leave-on products and oral products  (e) Rinse-off products  ; max: (a) 0.01%  (b) 0.004%  (c) 0.002%  (d) 0.0002%  (e) 0.001% |

Claude Code's label: **real_error** (EU-III-102). Methyl eugenol in a fragrance cream is max 0.002%; 0.0002% is the other leave-on limit.

Your label: real_error / checker_mistake / unclear

## S41 · percentage · fr · v2 row seed-00032 (T1)

Product: rinse_off; context: hair conditioner, hair; concentrations in the prompt: none

| Claim | Source text | Rule row |
|---|---|---|
| SODIUM BENZOATE: 0.5 % | / **Sodium Benzoate** / Annexe V, N° 1 / Conservateur : max 0,5 % (exprimé en acide). / **À vérifier** (concentration inconnue) / | **EU-V-1** Benzoic acid and its sodium salt (BENZOIC ACID, SODIUM BENZOATE); scope: a) Rinse-off products, except oral care products  b) Oral care products  c) Leave-on products; max: a) 2.5% (acid)  b) 1.7% (acid)  c) 0.5% (acid)   |

Claude Code's label: **real_error** (EU-V-1). Sodium benzoate in a rinse-off conditioner is max 2.5% (acid); 0.5% is the leave-on limit.

Your label: real_error / checker_mistake / unclear

## S44 · percentage · te · v2 row seed-00504 (T2)

Product: leave_on; context: hair dye substance in non-oxidative hair dye products; concentrations in the prompt: {"HC ORANGE NO. 2": 0.5}

| Claim | Source text | Rule row |
|---|---|---|
| HC ORANGE NO. 2: 0.4 % | *   **వివరణ:** అనుబంధం III ప్రకారం, HC Orange No. 2 ను లీవ్-ఆన్ హెయిర్ డై ఉత్పత్తులలో 0.4% కంటే ఎక్కువ గాఢతలో ఉపయోగించకూడదు. సమర్పించబడిన ఉత్పత్తిలో 0.5% గాఢత ఉంది, ఇది చట్టపరమైన పరిమితిని మించి ఉన్నందున ఇది EU నిబంధనలకు అనుగుణంగా లేదు. | **EU-III-208** 1-(beta-Aminoethyl)amino-4-(beta-hydroxyethyl)oxy-2-nitrobenzene and its salts (HC ORANGE NO. 2); scope: Hair dye substance in non-oxidative hair dye products; max: 1.0% |

Claude Code's label: **real_error** (EU-III-208). HC Orange No. 2 in non-oxidative hair dye is max 1.0%, not 0.4%.

Your label: real_error / checker_mistake / unclear
