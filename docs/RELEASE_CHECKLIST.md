# Release checklist (tick before you submit the paper)

- [ ] `python make_manifests.py --data_dir tomato_dataset --seed 42` run; counts printed: train 12712, val 2724, test 2724; file `splits/split_manifest_seed42.csv` committed
- [ ] `results/test_predictions_seed42.csv` matches paper: VGG16 2,625 and ResNet50 2,550 correct
- [ ] near-duplicate lists committed (`results/near_duplicates_hash.csv`, and `near_duplicates_v2.csv` after step 7 of the README)
- [ ] PlantDoc file list committed (`field_files_whole.csv` after step 8 of the README)
- [ ] `requirements.txt` checked in a clean virtual environment; `requirements-lock.txt` added from the training session
- [ ] README numbers = paper numbers
- [ ] LICENSE, CITATION.cff filled (date, repository URL)
- [ ] fresh `git clone` into an empty folder runs `python analysis.py --help` without error
- [ ] release tag v1.0.0 created on GitHub; Zenodo DOI minted; DOI and URL pasted into the paper's Data and Code Availability section and into CITATION.cff
- [ ] trained `.keras` models uploaded to Zenodo (or a GitHub release asset), not committed to git
