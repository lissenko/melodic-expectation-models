# Evaluating Computational Models of Human Melodic Expectation: Gestalt-Like Principles, Markov Models, and Neural Networks

## Installation

```bash
pip install -r requirements.txt
```

## Pretrained networks

The 30 LSTMs and 30 Transformers of the paper are attached to the [latest release](../../releases/latest):

```bash
gh release download --pattern "lstm_*" --dir checkpoints/lstm/
gh release download --pattern "transformer_*" --dir checkpoints/transformer/
```

## Predicting a melody

```bash
python inference.py my_melody.mid transformer checkpoints/transformer/
```

```python
from inference import load_ensemble, predict_ensemble

ensemble = load_ensemble("transformer", "checkpoints/transformer/")
result = predict_ensemble(ensemble, "my_melody.mid")
result["ics"]            # information content of each note (bits)
result["probabilities"]  # distribution over the 128 pitches before each note
```

The key, needed for the interval from the tonic, is estimated with music21.

## Training a network

```bash
python training/train_transformer.py --data my_midi_folder/ --out checkpoints/my_transformer/transformer_01.pth --seed 1
python training/train_lstm.py --data my_midi_folder/ --out checkpoints/my_lstm/lstm_01.pth --seed 1
```

The defaults are those of the paper. By default, 400 melodies are held out for validation and 1,000 for
testing (`--no_holdout` trains on every melody). The paper's partition of the Tegridy MIDI Dataset (Clean
Melodies) is in `data/partition.json`. `--features` selects the input features:

| Feature | IDyOM viewpoint | |
|---|---|---|
| `pitch` | `cpitch` | MIDI pitch |
| `pitch_class` | `cpitch-class` | pitch class |
| `tessitura` | `tessitura` | low, middle, or high register |
| `interval` | `cpint` | interval from the previous note |
| `contour` | `contour` | down, same, or up |
| `cpintfip` | `cpintfip` | interval from the first note |
| `cpintfref` | `cpintfref` | interval from the tonic |
| `dur` | `dur` | duration |
| `bioi` | `bioi` | inter-onset interval |
| `bioi_ratio` | `bioi-ratio-q` | ratio to the previous inter-onset interval, rounded |
| `bioi_contour` | `bioi-contour-q` | shorter, same, or longer inter-onset interval |


## License

MIT.
