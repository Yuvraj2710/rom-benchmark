# How many training runs are needed

All other results use 256 training runs. This study measures how the error of POD-Galerkin and the FNO changes with 32, 64 and 128. The rules below were written before the first training.

## Rules

- **Settings.** Both methods keep the settings chosen with 256 runs ([tuning.md](tuning.md)). Nothing is tuned again and the study chooses nothing, so it uses none of the tuning budget.
- **Subsets.** The training runs are sorted by viscosity and divided into as many equal groups as runs are wanted. One run is drawn at random from each group. Every subset therefore covers the whole range of viscosity.
- **Draws.** Each size has three draws. A draw has its own subset and, for the FNO, its own training seed. The spread over draws contains both effects and does not separate them. With all 256 runs there is only one subset, so POD-Galerkin has one result and the spread of the FNO comes from the seed alone.
- **Equal training length.** With fewer runs the FNO trains for more epochs, so that every training takes 40,000 optimizer steps. With equal epochs, less data would also mean less training.
- **Reference.** The FNOs with 256 runs are the ones trained for version 1.0.0, with the same first three seeds. They are not trained again.
- **Score.** The relative L2 error averaged over (0, T], on the 32 validation runs. This is the tuning score. No test split is used.

## What this cannot show

- The settings were tuned with 256 runs. Smaller sets might do better with their own tuning, for example with a smaller or shorter trained FNO, so this study may show them as worse than they need to be.
- The 256-run FNO was itself chosen by its score on these validation runs, although with another seed. This may favour the largest size slightly.
- The validation viscosities lie inside the training range. The study says nothing about lower viscosities.
